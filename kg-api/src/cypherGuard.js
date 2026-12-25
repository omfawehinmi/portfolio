const FORBIDDEN = [
  'CREATE',
  'MERGE',
  'DELETE',
  'DETACH',
  'SET',
  'REMOVE',
  'DROP',
  'FOREACH',
  'LOAD',
  'PERIODIC',
  'GRANT',
  'DENY',
  'REVOKE',
  'ALTER',
  'RENAME',
  'START',
  'INSERT',
  'UPDATE',
  'UPSERT',
]

const ALLOWED_START = /^(OPTIONAL\s+MATCH|MATCH|WITH|UNWIND|RETURN|CALL)\b/i
const ALLOWED_CALL =
  /^CALL\s+db\.index\.(vector\.queryNodes|fulltext\.queryNodes)\s*\(/i

export function stripCypherComments(query) {
  return String(query || '')
    .replace(/\/\*[\s\S]*?\*\//g, ' ')
    .replace(/\/\/.*$/gm, ' ')
}

export function assertReadOnlyCypher(query) {
  const raw = String(query || '').trim()
  if (!raw) {
    const err = new Error('Cypher query is empty')
    err.status = 400
    throw err
  }
  const stripped = stripCypherComments(raw)
  if (stripped.includes(';') && stripped.replace(/;+\s*$/, '').includes(';')) {
    const err = new Error('Multiple Cypher statements are not allowed')
    err.status = 400
    throw err
  }
  const upper = stripped.toUpperCase()
  for (const word of FORBIDDEN) {
    const re = new RegExp(`\\b${word}\\b`)
    if (re.test(upper)) {
      const err = new Error(`Write or unsafe Cypher is rejected: ${word}`)
      err.status = 400
      throw err
    }
  }
  const trimmed = stripped.trim()
  if (/^CALL\b/i.test(trimmed) && !ALLOWED_CALL.test(trimmed)) {
    const err = new Error('Only Neo4j vector and full-text index reads are allowed')
    err.status = 400
    throw err
  }
  if (/\bCALL\b/i.test(trimmed) && !/^CALL\b/i.test(trimmed)) {
    const err = new Error('Write or unsafe Cypher is rejected: CALL')
    err.status = 400
    throw err
  }
  if (!ALLOWED_START.test(trimmed)) {
    const err = new Error('Only read-only MATCH queries are allowed')
    err.status = 400
    throw err
  }
  return trimmed.replace(/;+\s*$/, '')
}

export function extractLabelsAndPredicates(query) {
  const stripped = stripCypherComments(query)
  const labels = new Set()
  const predicates = new Set()
  const labelRe = /\(\s*[A-Za-z_][\w]*\s*:([A-Za-z_][\w:]*)/g
  const bareLabelRe = /\(\s*:([A-Za-z_][\w:]*)/g
  const predRe = /\[\s*[A-Za-z_]?[\w]*\s*:([A-Za-z_][\w|]*)/g
  const barePredRe = /\[\s*:([A-Za-z_][\w|]*)/g
  for (const re of [labelRe, bareLabelRe]) {
    let match
    while ((match = re.exec(stripped))) {
      for (const part of match[1].split(':')) {
        if (part) labels.add(part)
      }
    }
  }
  for (const re of [predRe, barePredRe]) {
    let match
    while ((match = re.exec(stripped))) {
      for (const part of match[1].split('|')) {
        if (part) predicates.add(part)
      }
    }
  }
  return { labels: [...labels], predicates: [...predicates] }
}

export function assertAllowlisted(query, allowlist) {
  const { labels, predicates } = extractLabelsAndPredicates(query)
  const allowedLabels = new Set(allowlist.labels)
  const allowedPreds = new Set(allowlist.predicates)
  for (const label of labels) {
    if (!allowedLabels.has(label)) {
      const err = new Error(`Label is not on the ontology allowlist: ${label}`)
      err.status = 400
      throw err
    }
  }
  for (const pred of predicates) {
    if (!allowedPreds.has(pred)) {
      const err = new Error(`Predicate is not on the ontology allowlist: ${pred}`)
      err.status = 400
      throw err
    }
  }
  return { labels, predicates }
}
