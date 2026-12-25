import http from 'node:http'
import { randomUUID } from 'node:crypto'
import { loadAllowlist, assertFilterValue } from './allowlist.js'
import { loadConfig } from './config.js'
import { createRateLimiter, createTokenLimiter, clampMaxTokens, withTimeout, estimateTokens } from './caps.js'
import { filterGraph } from './exportFilter.js'
import { loadSyntheticGraph } from './syntheticGraph.js'
import { createNeo4jClient } from './graphQueries.js'
import { defaultProviderId, publicProviderStatus, resolveProviderKeys } from './secrets.js'
import { selectProvider } from './providers.js'
import { compareRuns, loadEvalCatalog, sanitizeReportForClient } from './evalReports.js'
import { runGraphRagTrace } from './graphrag.js'
import { assertReadOnlyCypher, assertAllowlisted } from './cypherGuard.js'
import { loadLiveGlossaryTerm } from './openmetadata.js'
import { adaptEvalReport } from './evalCard.js'
import {
  expandBackendGraph,
  graphOfflineError,
  probeGraphBackend,
  searchBackendGraph,
} from './graphBackend.js'
import { assertIndexFitsFreeTier, buildLocalIndex, runSearch } from './aiSearch.js'
import { assertRequestJwt } from './entraJwt.js'
import { hybridRetrieve } from './hybridRetrieve.js'
import { probeSidecar } from './sidecarClient.js'
import { loadShowcaseAllowlist } from './showcaseAllowlist.js'
import fs from 'node:fs'
import path from 'node:path'

const config = loadConfig()
const bindHost = config.runtime === 'container' ? '0.0.0.0' : '127.0.0.1'
if (config.runtime !== 'container' && config.host !== '127.0.0.1' && config.host !== 'localhost') {
  throw new Error('kg-api binds to 127.0.0.1 only')
}

const allowlist = loadAllowlist()
const synthetic = loadSyntheticGraph(config.fixturesDir)
const limiter = createRateLimiter({
  perIp: config.rateLimitPerIp,
  globalLimit: config.rateLimitGlobal,
})
const tokenLimiter = createTokenLimiter({ tokensPerMinute: config.tokensPerMinute })
const jobs = new Map()

let driver = null
if (
  config.graphBackend === 'azure-neo4j' ||
  (config.graphBackend === 'local-neo4j' && config.runtime !== 'container')
) {
  try {
    driver = createNeo4jClient(config)
  } catch {
    driver = null
  }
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
    'Access-Control-Allow-Headers': 'Content-Type, Authorization',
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
  // Azure showcase is Entra-only and returns real household/platform graph rows.
  // HOUSEHOLD_HEALTH stays synthetic and is stripped on this path.
  if (config.runtime === 'container') {
    return 'internal'
  }
  const requested = body?.mode || url.searchParams.get('mode') || 'public'
  if (requested === 'internal' && isLoopback(req) && config.mode === 'internal') {
    return 'internal'
  }
  return 'public'
}

async function graphStatus() {
  return probeGraphBackend({ config, driver, synthetic })
}

async function requireGraphOnline() {
  const status = await graphStatus()
  if (!status.online && config.graphBackend !== 'synthetic') {
    throw graphOfflineError(`${config.graphBackend} is offline`)
  }
  return status
}

async function executeGraphRag(req, url, body) {
  const mode = requestMode(req, url, body)
  const keys = await resolveProviderKeys(config)
  const status = publicProviderStatus(keys)
  const provider = body.provider || defaultProviderId(status, config)
  selectProvider(provider, status)
  tokenLimiter.check(estimateTokens(body.question || '') + clampMaxTokens(body.maxTokens, config.maxOutputTokens))
  await requireGraphOnline()
  const live = (await graphStatus()).neo4j
  const demo = body.demo === true || mode !== 'internal' || config.graphBackend === 'synthetic' || !live
  return runGraphRagTrace({
    question: String(body.question || ''),
    provider,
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
}

const server = http.createServer(async (req, res) => {
  try {
    if (req.method === 'OPTIONS') {
      send(req, res, 204, {})
      return
    }
    limiter.check(clientIp(req))
    const url = new URL(req.url, 'http://127.0.0.1')
    if (url.pathname !== '/health') {
      await assertRequestJwt(req, config)
    }
    const liveStatus = await graphStatus()
    const live = liveStatus.neo4j

    if (req.method === 'GET' && url.pathname === '/health') {
      const sidecar = await probeSidecar(config)
      send(req, res, 200, {
        ok: true,
        bind: bindHost,
        neo4j: live,
        mode: config.mode,
        runtime: config.runtime,
        graphBackend: config.graphBackend,
        graphOnline: liveStatus.online,
        sidecarOnline: Boolean(sidecar.online),
        embedModel: config.embedModel,
        rerankModel: config.rerankModel,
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
        const liveTerm = await loadLiveGlossaryTerm(label)
        if (liveTerm.ok && liveTerm.definition) {
          send(req, res, 200, liveTerm)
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

    if (req.method === 'GET' && url.pathname === '/retrieve') {
      await requireGraphOnline()
      const mode = requestMode(req, url, {})
      const retrieved = await hybridRetrieve({
        driver,
        allowlist,
        config,
        question: url.searchParams.get('q') || '',
        hops: url.searchParams.get('hops') || config.retrieveHops,
        k: url.searchParams.get('k') || 12,
        mode,
      })
      send(req, res, 200, retrieved)
      return
    }

    if (req.method === 'GET' && url.pathname === '/showcase/allowlist') {
      send(req, res, 200, loadShowcaseAllowlist())
      return
    }

    if (req.method === 'GET' && url.pathname === '/search') {
      await requireGraphOnline()
      const mode = requestMode(req, url, {})
      const q = url.searchParams.get('q') || ''
      const graph =
        config.graphBackend === 'synthetic'
          ? synthetic
          : await searchBackendGraph({
              config,
              driver,
              synthetic,
              allowlist,
              query: { q, mode, demo: false, limit: 40 },
            })
      const result = await runSearch({
        config,
        graph,
        q,
        mode,
      })
      send(req, res, 200, result)
      return
    }

    if (req.method === 'GET' && url.pathname === '/search/index') {
      await requireGraphOnline()
      const mode = requestMode(req, url, {})
      const graph =
        config.graphBackend === 'synthetic'
          ? synthetic
          : await searchBackendGraph({
              config,
              driver,
              synthetic,
              allowlist,
              query: { q: '', mode, demo: false, limit: 40 },
            })
      const index = assertIndexFitsFreeTier(buildLocalIndex(graph, mode), config.searchIndexMaxBytes)
      send(req, res, 200, {
        bytes: index.bytes,
        maxBytes: index.maxBytes,
        withinFreeTier: index.withinFreeTier,
        documents: index.documents.length,
        sku: 'Azure AI Search Free',
      })
      return
    }

    if (req.method === 'GET' && url.pathname === '/graph/search') {
      await requireGraphOnline()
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
      const demo =
        url.searchParams.get('demo') === '1' ||
        mode !== 'internal' ||
        config.graphBackend === 'synthetic' ||
        !live
      const graph = demo && config.graphBackend !== 'pc-kg-api'
        ? await searchBackendGraph({
            config: { ...config, graphBackend: 'synthetic' },
            driver,
            synthetic,
            allowlist,
            query: { q, label, predicate, sourceDb, mode, demo: true },
          })
        : await searchBackendGraph({
            config,
            driver,
            synthetic,
            allowlist,
            query: { q, label, predicate, sourceDb, mode, demo, limit: 40 },
          })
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
      await requireGraphOnline()
      const mode = requestMode(req, url, {})
      const nodeId = url.searchParams.get('nodeId') || ''
      const hops = Number(url.searchParams.get('hops') || 1)
      const predicate = assertFilterValue(
        url.searchParams.get('predicate') || '',
        allowlist.predicates,
        'Predicate',
      )
      const demo =
        url.searchParams.get('demo') === '1' ||
        mode !== 'internal' ||
        config.graphBackend === 'synthetic' ||
        !live
      const graph = demo && config.graphBackend !== 'pc-kg-api'
        ? await expandBackendGraph({
            config: { ...config, graphBackend: 'synthetic' },
            driver,
            synthetic,
            allowlist,
            query: { nodeId, hops, predicate, mode, demo: true },
          })
        : await expandBackendGraph({
            config,
            driver,
            synthetic,
            allowlist,
            query: { nodeId, hops, predicate, mode, demo, limit: 80 },
          })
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
      })
      return
    }

    if (req.method === 'POST' && url.pathname === '/graphrag') {
      const body = await readBody(req, config.promptCharCap + 500)
      const trace = await withTimeout(executeGraphRag(req, url, body), config.requestTimeoutMs, 'graphrag')
      send(req, res, 200, trace)
      return
    }

    if (req.method === 'POST' && url.pathname === '/graphrag/jobs') {
      const body = await readBody(req, config.promptCharCap + 500)
      const id = randomUUID()
      jobs.set(id, { id, status: 'running', createdAt: Date.now() })
      executeGraphRag(req, url, body)
        .then((trace) => {
          jobs.set(id, { id, status: 'done', trace, createdAt: Date.now() })
        })
        .catch((err) => {
          jobs.set(id, {
            id,
            status: 'error',
            error: err.message,
            failClosed: Boolean(err.failClosed),
            createdAt: Date.now(),
          })
        })
      send(req, res, 202, { id, status: 'running', poll: `/graphrag/jobs/${id}` })
      return
    }

    if (req.method === 'GET' && url.pathname.startsWith('/graphrag/jobs/')) {
      const id = url.pathname.slice('/graphrag/jobs/'.length)
      const job = jobs.get(id)
      if (!job) {
        send(req, res, 404, { error: 'Not found' })
        return
      }
      send(req, res, job.status === 'error' ? 503 : 200, job)
      return
    }

    if (req.method === 'POST' && url.pathname === '/graphrag/stream') {
      const body = await readBody(req, config.promptCharCap + 500)
      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-store',
        Connection: 'keep-alive',
      })
      res.write(`event: start\ndata: ${JSON.stringify({ ok: true })}\n\n`)
      try {
        const trace = await executeGraphRag(req, url, body)
        res.write(`event: trace\ndata: ${JSON.stringify(trace)}\n\n`)
      } catch (err) {
        res.write(
          `event: error\ndata: ${JSON.stringify({ error: err.message, failClosed: Boolean(err.failClosed) })}\n\n`,
        )
      }
      res.end()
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

server.listen(config.port, bindHost, () => {
  process.stdout.write(`kg-api listening on ${bindHost}:${config.port}\n`)
})
