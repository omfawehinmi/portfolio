import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { loadEvalDashboard, validateDashboard } from '../src/evalDashboard.js'

const fixturesDir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'fixtures')

test('public dashboard fixture is synthetic and complete', () => {
  const loaded = loadEvalDashboard({ fixturesDir, allowRuntime: false })
  assert.equal(loaded.source, 'synthetic')
  assert.deepEqual(validateDashboard(loaded.dashboard), [])
  assert.equal(loaded.dashboard.mode, 'synthetic-example')
  assert.equal(loaded.dashboard.review_status, 'pending-michael')
  const blob = fs.readFileSync(path.join(fixturesDir, 'eval-dashboard.example.json'), 'utf8')
  assert.equal(blob.includes('G:\\\\ontology-lora'), false)
  assert.equal(/moonshot/i.test(blob), false)
})
