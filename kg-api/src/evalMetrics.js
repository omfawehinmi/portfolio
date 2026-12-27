export function recallAtK(retrievedIds, expectedIds, k) {
  const expected = new Set((expectedIds || []).filter(Boolean))
  if (!expected.size) return 0
  const top = (retrievedIds || []).slice(0, k)
  let hits = 0
  for (const id of expected) {
    if (top.includes(id)) hits += 1
  }
  return hits / expected.size
}

export function meanReciprocalRank(retrievedIds, expectedIds) {
  const expected = new Set((expectedIds || []).filter(Boolean))
  if (!expected.size) return 0
  const index = (retrievedIds || []).findIndex((id) => expected.has(id))
  return index === -1 ? 0 : 1 / (index + 1)
}

export function answerCheck(answer, rules = {}) {
  const text = String(answer || '')
  const failures = []
  for (const needle of rules.must_include || []) {
    if (!text.toLowerCase().includes(String(needle).toLowerCase())) {
      failures.push(`missing:${needle}`)
    }
  }
  for (const needle of rules.must_exclude || []) {
    if (text.toLowerCase().includes(String(needle).toLowerCase())) {
      failures.push(`forbidden:${needle}`)
    }
  }
  if (rules.min_chars && text.length < rules.min_chars) failures.push('too_short')
  return { ok: failures.length === 0, failures }
}

export function summarizeEval(rows) {
  const n = rows.length || 1
  const sum = (key) => rows.reduce((acc, row) => acc + (row[key] || 0), 0)
  return {
    questions: rows.length,
    recall_at_5: sum('recall_at_5') / n,
    recall_at_10: sum('recall_at_10') / n,
    mrr: sum('mrr') / n,
    answer_pass_rate: rows.filter((row) => row.answer_ok).length / n,
  }
}
