import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { adaptEvalReport, validateMultiTaskCard } from '../src/evalCard.js'

const fixturesDir = path.join(path.dirname(fileURLToPath(import.meta.url)), '..', 'fixtures')

test('slice 1C v1 report adapts into the versioned eval card', () => {
  const report = JSON.parse(fs.readFileSync(path.join(fixturesDir, 'eval-report.example.json'), 'utf8'))
  const card = adaptEvalReport(report)
  assert.equal(card.schema_version, '1d-eval-card-v2')
  assert.equal(card.source_schema, 'slice-1c-v1')
  assert.deepEqual(card.models.map((model) => model.id), ['base_qwen', 'lora_qwen'])
  assert.equal(card.tasks.length, 1)
  assert.equal(card.scores.lora_qwen.nl_to_cypher.allowlist_ok, 0.4286)
  assert.equal(card.scores.base_qwen.nl_to_cypher.tokens_per_sec, null)
  assert.equal(card.examples.length, 0)
})

test('synthetic multi-task fixture covers four models, two tasks, and examples', () => {
  const report = JSON.parse(fs.readFileSync(path.join(fixturesDir, 'eval-card.example-v2.json'), 'utf8'))
  assert.deepEqual(validateMultiTaskCard(report), [])
  const card = adaptEvalReport(report)
  assert.equal(card.models.length, 4)
  assert.equal(card.tasks.length, 2)
  assert.equal(card.gold_set_version, 'synthetic-gold-v0')
  assert.ok(card.examples.length >= 5 && card.examples.length <= 10)
  assert.equal(card.scores.base_kimi.triple_extraction.f1, 0.41)
  assert.equal(card.scores.lora_kimi.nl_to_cypher.tokens_per_sec, 20.1)
})

test('optional LoRA Kimi can be omitted from a later card', () => {
  const report = JSON.parse(fs.readFileSync(path.join(fixturesDir, 'eval-card.example-v2.json'), 'utf8'))
  report.models = report.models.filter((model) => model.id !== 'lora_kimi')
  delete report.scores.lora_kimi
  assert.deepEqual(validateMultiTaskCard(report), [])
  assert.equal(adaptEvalReport(report).models.length, 3)
})
