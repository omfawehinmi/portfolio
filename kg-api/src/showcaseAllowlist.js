import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const DEFAULT_PATH = path.join(here, '..', 'fixtures', 'showcase-allowlist.json')

export function loadShowcaseAllowlist(filePath = DEFAULT_PATH) {
  const data = JSON.parse(fs.readFileSync(filePath, 'utf8'))
  return {
    allowedIngestFolders: data.allowed_ingest_folders || [],
    excludedIngestFolders: data.excluded_ingest_folders || [],
    allowedSourceDatabases: data.allowed_source_databases || [],
    excludedSourceDatabases: data.excluded_source_databases || [],
    excludedLabels: data.excluded_labels || [],
  }
}

export function folderFromPath(value, allowlist = loadShowcaseAllowlist()) {
  const text = String(value || '').replace(/\\/g, '/').toLowerCase()
  const parts = text.split('/').filter(Boolean)
  const known = new Set(
    [...allowlist.allowedIngestFolders, ...allowlist.excludedIngestFolders].map((item) => item.toLowerCase()),
  )
  return parts.find((part) => known.has(part)) || parts[parts.length - 2] || parts[parts.length - 1] || ''
}

export function isAllowedIngestFolder(folder, allowlist = loadShowcaseAllowlist()) {
  const name = String(folder || '').trim().toLowerCase()
  if (!name) return false
  if (allowlist.excludedIngestFolders.map((item) => item.toLowerCase()).includes(name)) return false
  return allowlist.allowedIngestFolders.map((item) => item.toLowerCase()).includes(name)
}

export function assertAllowedIngestPath(filePath, allowlist = loadShowcaseAllowlist()) {
  const folder = folderFromPath(filePath)
  if (!isAllowedIngestFolder(folder, allowlist)) {
    const err = new Error(`Ingest path is not on the non-sensitive folder allowlist: ${folder || 'unknown'}`)
    err.status = 403
    err.failClosed = true
    throw err
  }
  return folder
}

export function nodeIsShowcaseAllowed(node, allowlist = loadShowcaseAllowlist()) {
  if (!node) return false
  const source = String(node.source_database || '')
  const label = String(node.label || '')
  if (allowlist.excludedSourceDatabases.includes(source)) return false
  if (allowlist.excludedLabels.includes(label)) return false
  if (allowlist.allowedSourceDatabases.length && !allowlist.allowedSourceDatabases.includes(source)) {
    return false
  }
  return true
}

export function withoutSensitiveShowcase(graph, allowlist = loadShowcaseAllowlist()) {
  const nodes = (graph?.nodes || []).filter((node) => nodeIsShowcaseAllowed(node, allowlist))
  const ids = new Set(nodes.map((node) => node.node_id))
  const edges = (graph?.edges || []).filter(
    (edge) =>
      ids.has(edge.start_node_id) &&
      ids.has(edge.end_node_id) &&
      !allowlist.excludedSourceDatabases.includes(edge.source_database),
  )
  return { ...graph, nodes, edges }
}

export function showcaseSourceClause(alias = 'n') {
  return `${alias}.source_database IN $allowedSources AND NOT ${alias}.label IN $excludedLabels`
}
