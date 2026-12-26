import http from 'node:http'
import { loadAllowlist, assertFilterValue } from './allowlist.js'
import { loadConfig } from './config.js'
import { createRateLimiter, clampMaxTokens, withTimeout } from './caps.js'
import { filterGraph } from './exportFilter.js'
import { loadSyntheticGraph, searchSynthetic, expandSynthetic } from './syntheticGraph.js'
import { createNeo4jClient, searchGraph, expandGraph } from './graphQueries.js'
import { defaultProviderId, publicProviderStatus, resolveProviderKeys } from './secrets.js'
import { selectProvider } from './providers.js'
import { compareRuns, loadEvalCatalog, sanitizeReportForClient } from './evalReports.js'
import { runGraphRagTrace } from './graphrag.js'
import { assertReadOnlyCypher, assertAllowlisted } from './cypherGuard.js'
import { loadLiveGlossaryTerm } from './openmetadata.js'
import { adaptEvalReport } from './evalCard.js'
import { loadEvalDashboard } from './evalDashboard.js'
import fs from 'node:fs'
import path from 'node:path'

const config = loadConfig()
if (config.host !== '127.0.0.1' && config.host !== 'localhost') {
  throw new Error('kg-api binds to 127.0.0.1 only')
}

const allowlist = loadAllowlist()
const synthetic = loadSyntheticGraph(config.fixturesDir)
const limiter = createRateLimiter({
  perIp: config.rateLimitPerIp,
  globalLimit: config.rateLimitGlobal,
})

let driver = null
try {
  driver = createNeo4jClient(config)
} catch {
  driver = null
}

function corsOrigin(req) {
  const origin = req?.headers?.origin || ''
  if (/^(http:\/\/(127\.0\.0\.1|localhost):(5173|5180)|https:\/\/kg-review\.fawehinmi\.io)$/.test(origin)) {
    return origin
  }
  return 'http://127.0.0.1:5180'
}

function send(req, res, status, body) {
  const json = JSON.stringify(body)
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Access-Control-Allow-Origin': corsOrigin(req),
    'Access-Control-Allow-Headers': 'Content-Type',
    'Access-Control-Allow-Methods': 'GET,POST,OPTIONS',
  })
  res.end(json)
}

function readBody(req, cap) {
  return new Promise((resolve, reject) => {
    const chunks = []
    let size = 0
    req.on('data', (chunk) => {
      size += chunk.length
      if (size > cap) {
        const err = new Error('Request body exceeds the prompt size cap')
        err.status = 413
        req.removeAllListeners('data')
        req.resume()
        reject(err)
        return
      }
      chunks.push(chunk)
    })
    req.on('end', () => {
      if (!chunks.length) {
        resolve({})
        return
      }
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString('utf8')))
      } catch {
        const err = new Error('Invalid JSON body')
        err.status = 400
        reject(err)
      }
    })
    req.on('error', reject)
  })
}

function clientIp(req) {
  return req.socket.remoteAddress || 'unknown'
}

function isLoopback(req) {
  const ip = clientIp(req)
  return ip === '127.0.0.1' || ip === '::1' || ip === '::ffff:127.0.0.1'
}

function requestMode(req, url, body) {
  const requested = body?.mode || url.searchParams.get('mode') || 'public'
  if (requested === 'internal' && isLoopback(req) && config.mode === 'internal') return 'internal'
  return 'public'
}

async function neo4jReady() {
  if (!driver) return false
  try {
    await withTimeout(driver.verifyConnectivity(), 2000, 'neo4j')
    return true
  } catch {
    return false
  }
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') {
      send(req, res, 204, {})
      return
    }
    limiter.check(clientIp(req))
    const url = new URL(req.url, 'http://127.0.0.1')
    const live = await neo4jReady()

    if (req.method === 'GET' && url.pathname === '/health') {
      send(req, res, 200, {
        ok: true,
        bind: '127.0.0.1',
        neo4j: live,
        mode: config.mode,
      })
      return
    }

    if (req.method === 'GET' && url.pathname === '/glossary') {
      const label = url.searchParams.get('label') || ''
      const mode = requestMode(req, url, {})
      const glossary = {
        ExampleStudio: 'A synthetic studio that publishes example shows for the public demo.',
        ExampleShow: 'A synthetic show hosted by the example studio and tagged with example topics.',
        ExampleTopic: 'A synthetic topic tag attached to an example show.',
        OntologyNode: 'Base label for catalog entities in the local graph.',
      }
      if (mode === 'internal') {
        const live = await loadLiveGlossaryTerm(label)
        if (live.ok && live.definition) {
          send(req, res, 200, live)
          return
        }
      }
      send(req, res, 200, {
        glossary: 'Business glossary',
        term: label,
        definition: glossary[label] || '',
        domains: mode === 'internal' ? [] : ['Synthetic catalog'],
        relatedTerms: [],
        source: glossary[label] ? 'synthetic' : 'unlinked',
      })
      return
    }

    if (req.method === 'GET' && url.pathname === '/allowlist') {
      send(req, res, 200, allowlist)
      return
    }

    if (req.method === 'GET' && url.pathname === '/providers') {
      const keys = await resolveProviderKeys(config)
      const providers = publicProviderStatus(keys)
      send(req, res, 200, { providers, defaultProvider: defaultProviderId(providers) })
      return
    }

    if (req.method === 'GET' && url.pathname === '/graph/search') {
      const mode = requestMode(req, url, {})
      const q = url.searchParams.get('q') || ''
      const label = assertFilterValue(url.searchParams.get('label') || '', allowlist.labels, 'Label')
      const predicate = assertFilterValue(
        url.searchParams.get('predicate') || '',
        allowlist.predicates,
        'Predicate',
      )
      const sourceDb = assertFilterValue(
        url.searchParams.get('sourceDb') || '',
        allowlist.source_databases,
        'Source database',
      )
      const demo = url.searchParams.get('demo') === '1' || mode !== 'internal' || !live
      const graph = demo
        ? searchSynthetic(synthetic, { q, label, predicate, sourceDb, mode })
        : await searchGraph(driver, allowlist, { q, label, predicate, sourceDb, mode, limit: 40 })
      send(req, res, 200, {
        ...filterGraph(graph, mode),
        demo,
        notice: demo
          ? 'Synthetic example graph. Live public export currently has no eligible nodes.'
          : null,
      })
      return
    }

    if (req.method === 'GET' && url.pathname === '/graph/expand') {
      const mode = requestMode(req, url, {})
      const nodeId = url.searchParams.get('nodeId') || ''
      const hops = Number(url.searchParams.get('hops') || 1)
      const predicate = assertFilterValue(
        url.searchParams.get('predicate') || '',
        allowlist.predicates,
        'Predicate',
      )
      const demo = url.searchParams.get('demo') === '1' || mode !== 'internal' || !live
      const graph = demo
        ? expandSynthetic(synthetic, { nodeId, hops, predicate, mode })
        : await expandGraph(driver, allowlist, { nodeId, hops, predicate, mode, limit: 80 })
      send(req, res, 200, { ...filterGraph(graph, mode), demo })
      return
    }

    if (req.method === 'POST' && url.pathname === '/cypher/validate') {
      const body = await readBody(req, config.promptCharCap)
      const query = assertReadOnlyCypher(body.query)
      assertAllowlisted(query, allowlist)
      send(req, res, 200, { ok: true })
      return
    }

    if (req.method === 'GET' && url.pathname === '/eval') {
      const mode = requestMode(req, url, {})
      const catalog = loadEvalCatalog({
        directory: config.evalDir,
        manifestPath: config.evalManifest,
        fixturesDir: config.fixturesDir,
        allowRuntime: mode === 'internal',
      })
      if (mode !== 'internal' && url.searchParams.get('layout') === 'multi') {
        const laterPath = path.join(config.fixturesDir, 'eval-card.example-v2.json')
        if (fs.existsSync(laterPath)) {
          const later = JSON.parse(fs.readFileSync(laterPath, 'utf8'))
          catalog.runs.push({
            run_id: later.run_id,
            run_date: later.run_date,
            model_label: 'Synthetic multi-task layout',
            slice: later.slice,
            pinned_baseline: false,
            report: later,
          })
        }
      }
      const selected = url.searchParams.get('run') || (url.searchParams.get('layout') === 'multi' ? 'slice-1c1-layout-synthetic' : '')
      const compared = compareRuns(catalog, selected)
      const baseline = sanitizeReportForClient(compared.baseline, mode)
      const latest = sanitizeReportForClient(compared.latest, mode)
      const dashboard = loadEvalDashboard({
        fixturesDir: config.fixturesDir,
        allowRuntime: false,
      })
      send(req, res, 200, {
        source: catalog.source,
        notice: catalog.notice || null,
        baseline_run_id: catalog.baseline_run_id,
        runs: catalog.runs.map((run) => ({
          run_id: run.run_id,
          run_date: run.run_date,
          model_label: run.model_label,
          slice: run.slice,
          pinned_baseline: run.pinned_baseline,
        })),
        baseline,
        latest,
        baseline_card: adaptEvalReport(baseline.report),
        latest_card: adaptEvalReport(latest.report),
        same: compared.same,
        dashboard: dashboard.dashboard,
        dashboard_source: dashboard.source,
      })
      return
    }

    if (req.method === 'POST' && url.pathname === '/graphrag') {
      const body = await readBody(req, config.promptCharCap + 500)
      const mode = requestMode(req, url, body)
      const keys = await resolveProviderKeys(config)
      const status = publicProviderStatus(keys)
      selectProvider(body.provider || defaultProviderId(status), status)
      const demo = body.demo === true || mode !== 'internal' || !live
      const trace = await runGraphRagTrace({
        question: String(body.question || ''),
        provider: body.provider || 'qwen',
        mode,
        driver,
        allowlist,
        synthetic,
        keys,
        status,
        config,
        maxTokens: clampMaxTokens(body.maxTokens, config.maxOutputTokens),
        useSynthetic: demo,
      })
      send(req, res, 200, trace)
      return
    }

    send(req, res, 404, { error: 'Not found' })
  } catch (err) {
    send(req, res, err.status || 500, {
      error: err.message || 'Request failed',
      failClosed: Boolean(err.failClosed),
    })
  }
})

server.listen(config.port, '127.0.0.1', () => {
  process.stdout.write(`kg-api listening on 127.0.0.1:${config.port}\n`)
})
