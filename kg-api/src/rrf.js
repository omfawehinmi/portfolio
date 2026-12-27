export function reciprocalRankFusion(rankLists, { k = 60, idKey = 'node_id' } = {}) {
  const scores = new Map()
  const rows = new Map()
  for (const list of rankLists) {
    list.forEach((item, index) => {
      const id = item?.[idKey]
      if (!id) return
      const rank = index + 1
      scores.set(id, (scores.get(id) || 0) + 1 / (k + rank))
      if (!rows.has(id)) rows.set(id, { ...item })
      else rows.set(id, { ...rows.get(id), ...item })
    })
  }
  return [...scores.entries()]
    .sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0])))
    .map(([id, score]) => ({ ...rows.get(id), rrf_score: score }))
}
