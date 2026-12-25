import test from 'node:test'
import assert from 'node:assert/strict'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { compareRuns, loadEvalCatalog } from '../src/evalReports.js'

const fixturesDir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'fixtures')

test('public catalog uses the synthetic eval card', () => {
  const catalog = loadEvalCatalog({
    directory: 'G:\\ontology-lora\\eval',
    fixturesDir,
    allowRuntime: false,
  })
  assert.equal(catalog.source, 'synthetic')
  assert.equal(catalog.runs[0].report.metrics.base.valid_cypher, 0)
  assert.equal(catalog.runs[0].report.metrics.lora.allowlist_ok, 0.4286)
})

test('compare uses the pinned baseline when only one run exists', () => {
  const catalog = loadEvalCatalog({ fixturesDir, allowRuntime: false })
  const compared = compareRuns(catalog, '')
  assert.equal(compared.same, true)
  assert.equal(compared.baseline.run_id, 'slice-1c-v1')
})
