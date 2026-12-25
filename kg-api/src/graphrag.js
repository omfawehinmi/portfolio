import { assertPromptSize } from './caps.js'
import { searchSynthetic, expandSynthetic } from './syntheticGraph.js'
import { searchGraph, expandGraph } from './graphQueries.js'
import { completeChat, selectProvider } from './providers.js'
import { filterGraph } from './exportFilter.js'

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
  const selected = selectProvider(provider, status)
  const steps = []
  const t0 = now()

  const retrieveStart = now()
  let subgraph
  if (useSynthetic || !driver) {
    subgraph = searchSynthetic(synthetic, { q: question, mode })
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
  } else {
    let found = await searchGraph(driver, allowlist, {
      q: question,
      mode,
      limit: 12,
    })
    if (!found.nodes.length) {
      const terms = question.split(/\W+/).filter((word) => word.length > 3)
      for (const term of terms) {
        found = await searchGraph(driver, allowlist, { q: term, mode, limit: 12 })
        if (found.nodes.length) break
      }
    }
    if (found.nodes[0]) {
      subgraph = await expandGraph(driver, allowlist, {
        nodeId: found.nodes[0].node_id,
        hops: 1,
        mode,
        limit: 40,
      })
    } else {
      subgraph = found
    }
  }
  subgraph = filterGraph(subgraph, mode)
  steps.push({
    step: 'retrieved_subgraph',
    ms: now() - retrieveStart,
    nodes: subgraph.nodes,
    edges: subgraph.edges,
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
    maxTokens: answer.maxTokens || config.maxOutputTokens,
  })

  return {
    question,
    provider: selected,
    mode,
    total_ms: now() - t0,
    steps,
  }
}
