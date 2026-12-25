export async function fetchCortexPassages({ config, question, nodeIds }) {
  if (!config.cortexSearchUrl) {
    return { backend: 'unconfigured', hits: [] }
  }
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), config.cortexTimeoutMs || 4000)
  try {
    const response = await fetch(config.cortexSearchUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        ...(config.cortexSearchToken ? { Authorization: `Bearer ${config.cortexSearchToken}` } : {}),
      },
      body: JSON.stringify({ query: question, limit: 8 }),
      signal: controller.signal,
    })
    if (!response.ok) {
      return { backend: 'cortex', hits: [], error: `HTTP ${response.status}` }
    }
    const json = await response.json()
    const wanted = new Set(nodeIds || [])
    const hits = (json.hits || json.results || [])
      .map((hit) => ({
        node_id: hit.node_id || hit.NODE_ID,
        text: hit.text || hit.passage || '',
        score: hit.score || hit.reranker_score || null,
      }))
      .filter((hit) => hit.node_id && (!wanted.size || wanted.has(hit.node_id)))
    return { backend: 'cortex', hits }
  } catch (err) {
    return { backend: 'cortex', hits: [], error: err.name === 'AbortError' ? 'timeout' : 'unreachable' }
  } finally {
    clearTimeout(timer)
  }
}
