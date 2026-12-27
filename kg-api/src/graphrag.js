import { assertPromptSize, assertInputTokens } from './caps.js'
import { searchSynthetic, expandSynthetic } from './syntheticGraph.js'
import { completeChat, selectProvider } from './providers.js'
import { filterGraph } from './exportFilter.js'
import { expandBackendGraph, graphOfflineError, searchBackendGraph } from './graphBackend.js'
import { runSearch } from './aiSearch.js'
import { hybridRetrieve } from './hybridRetrieve.js'
import { fetchCortexPassages } from './cortexPassages.js'
import { withoutSensitiveShowcase } from './showcaseAllowlist.js'

function now() {
  return Date.now()
}

export function templatedCypher(question) {
  return {
    kind: 'templated',
    cypher:
      'MATCH (n:OntologyNode) WHERE toLower(coalesce(n.display_name, \'\')) CONTAINS toLower($q) RETURN n LIMIT $limit',
    params: { q: question.slice(0, 80), limit: 12 },
  }
}

async function retrieveSubgraph({
  question,
  mode,
  driver,
  allowlist,
  synthetic,
  config,
  useSynthetic,
}) {
  if (config.graphBackend === 'pc-kg-api') {
    let found = await searchBackendGraph({
      config,
      driver,
      synthetic,
      allowlist,
      query: { q: question, mode, demo: useSynthetic },
    })
    if (!found.nodes?.length) {
      const terms = question.split(/\W+/).filter((word) => word.length > 3)
      for (const term of terms) {
        found = await searchBackendGraph({
          config,
          driver,
          synthetic,
          allowlist,
          query: { q: term, mode, demo: useSynthetic },
        })
        if (found.nodes?.length) break
      }
    }
    if (found.nodes?.[0]) {
      return expandBackendGraph({
        config,
        driver,
        synthetic,
        allowlist,
        query: { nodeId: found.nodes[0].node_id, hops: 1, mode, demo: useSynthetic },
      })
    }
    return found
  }

  if (useSynthetic || !driver || config.graphBackend === 'synthetic') {
    let subgraph = searchSynthetic(synthetic, { q: question, mode })
    if (!subgraph.nodes.length) {
      const terms = question.split(/\W+/).filter((word) => word.length > 3)
      for (const term of terms) {
        subgraph = searchSynthetic(synthetic, { q: term, mode })
        if (subgraph.nodes.length) break
      }
    }
    if (!subgraph.nodes.length) {
      subgraph = searchSynthetic(synthetic, { q: '', mode })
    }
    if (subgraph.nodes[0]) {
      const expanded = expandSynthetic(synthetic, {
        nodeId: subgraph.nodes[0].node_id,
        hops: 1,
        mode,
      })
      subgraph = {
        nodes: expanded.nodes,
        edges: expanded.edges,
        synthetic: true,
      }
    }
    return subgraph
  }

  if ((config.graphBackend === 'local-neo4j' || config.graphBackend === 'azure-neo4j') && !driver) {
    throw graphOfflineError('Neo4j is offline')
  }

  if (config.graphBackend === 'azure-neo4j') {
    const retrieved = await hybridRetrieve({
      driver,
      allowlist,
      config,
      question,
      hops: config.retrieveHops || 1,
      mode,
    })
    return withoutSensitiveShowcase({
      nodes: retrieved.nodes,
      edges: retrieved.edges,
      retrieval: retrieved,
    })
  }

  let found = await searchBackendGraph({
    config: { ...config, graphBackend: config.graphBackend === 'azure-neo4j' ? 'azure-neo4j' : 'local-neo4j' },
    driver,
    synthetic,
    allowlist,
    query: { q: question, mode, limit: 12 },
  })
  if (!found.nodes.length) {
    const terms = question.split(/\W+/).filter((word) => word.length > 3)
    for (const term of terms) {
      found = await searchBackendGraph({
        config: { ...config, graphBackend: 'local-neo4j' },
        driver,
        synthetic,
        allowlist,
        query: { q: term, mode, limit: 12 },
      })
      if (found.nodes.length) break
    }
  }
  if (found.nodes[0]) {
    return expandBackendGraph({
      config: { ...config, graphBackend: 'local-neo4j' },
      driver,
      synthetic,
      allowlist,
      query: {
        nodeId: found.nodes[0].node_id,
        hops: 1,
        mode,
        limit: 40,
      },
    })
  }
  return found
}

export async function runGraphRagTrace({
  question,
  provider,
  mode,
  driver,
  allowlist,
  synthetic,
  keys,
  status,
  config,
  maxTokens,
  useSynthetic,
}) {
  assertPromptSize(question, config.promptCharCap)
  assertInputTokens(question, config.maxInputTokens)
  const selected = selectProvider(provider, status)
  const steps = []
  const t0 = now()

  const retrieveStart = now()
  let subgraph = await retrieveSubgraph({
    question,
    mode,
    driver,
    allowlist,
    synthetic,
    config,
    useSynthetic,
  })
  subgraph = withoutSensitiveShowcase(filterGraph(subgraph, mode))
  steps.push({
    step: 'retrieved_subgraph',
    ms: now() - retrieveStart,
    nodes: subgraph.nodes,
    edges: subgraph.edges,
    hops: subgraph.retrieval?.hops || 1,
    vectorHits: subgraph.retrieval?.vectorHits ?? null,
    fulltextHits: subgraph.retrieval?.fulltextHits ?? null,
  })

  const searchStart = now()
  const search = subgraph.retrieval
    ? {
        backend: 'neo4j-hybrid-rrf',
        hits: (subgraph.retrieval.ranked || subgraph.retrieval.fused || []).map((hit) => ({
          node_id: hit.node_id,
          score: hit.rerank_score || hit.rrf_score || hit.score || null,
        })),
      }
    : await runSearch({ config, graph: subgraph, q: question, mode })
  const cortex = await fetchCortexPassages({
    config,
    question,
    nodeIds: subgraph.nodes.map((node) => node.node_id),
  })
  steps.push({
    step: 'search_hits',
    ms: now() - searchStart,
    backend: search.backend,
    hits: search.hits,
    cortexHits: cortex.hits,
    bytes: search.bytes || null,
    withinFreeTier: search.withinFreeTier ?? null,
  })

  const cypherStart = now()
  const generated = templatedCypher(question)
  steps.push({
    step: 'generated_cypher',
    ms: now() - cypherStart,
    cypher: generated.cypher,
    params: generated.params,
    kind: generated.kind,
  })

  const rowsStart = now()
  const rows = subgraph.nodes.map((node) => ({
    node_id: node.node_id,
    label: node.label,
    display_name: node.display_name,
    source_database: node.source_database,
    public_export_eligible: node.public_export_eligible,
  }))
  steps.push({
    step: 'result_rows',
    ms: now() - rowsStart,
    rows,
  })

  const llmStart = now()
  const prompt = [
    `Question: ${question}`,
    'Graph rows:',
    JSON.stringify(rows, null, 2),
    subgraph.synthetic ? 'These rows are synthetic example data.' : 'These rows come from the local graph.',
  ].join('\n')
  assertPromptSize(prompt, config.promptCharCap)
  const inputTokens = assertInputTokens(prompt, config.maxInputTokens)
  let answer
  try {
    answer = await completeChat({
      provider: selected,
      prompt,
      keys,
      config,
      maxTokens,
    })
  } catch (err) {
    if (err.failClosed) throw err
    answer = {
      provider: selected,
      text: '',
      error: err.message,
    }
  }
  steps.push({
    step: 'llm_answer',
    ms: now() - llmStart,
    provider: selected,
    answer: answer.text || '',
    error: answer.error || null,
    model: answer.model || null,
    deployment: answer.deployment || null,
    maxTokens: answer.maxTokens || config.maxOutputTokens,
    inputTokens,
  })

  const total = now() - t0
  return {
    question,
    provider: selected,
    mode,
    graphBackend: config.graphBackend,
    total_ms: total,
    withinApimTimeout: total < (config.apimTimeoutMs || 30000),
    asyncFallback: '/graphrag/jobs',
    streamFallback: '/graphrag/stream',
    steps,
  }
}
