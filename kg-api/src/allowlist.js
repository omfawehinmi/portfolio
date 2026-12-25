import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))

export function loadAllowlist(filePath = path.join(here, '..', 'fixtures', 'ontology-allowlist.json')) {
  const data = JSON.parse(fs.readFileSync(filePath, 'utf8'))
  return {
    labels: data.labels,
    predicates: data.predicates,
    source_databases: data.source_databases,
  }
}

export function assertFilterValue(value, allowed, kind) {
  if (value == null || value === '') return ''
  const text = String(value)
  if (!allowed.includes(text)) {
    const err = new Error(`${kind} is not on the ontology allowlist`)
    err.status = 400
    throw err
  }
  return text
}
