import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import {
  assertPublicSafe,
  findPublicSafetyViolations,
  parseArgs,
  syncSources,
  validateSummary,
} from './sync-architecture.mjs'

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..')
const fixture = JSON.parse(
  fs.readFileSync(path.join(root, 'scripts/fixtures/architecture-summary.stage1.json'), 'utf8'),
)

const sampleArchitecture = `export const COPY = {
  lead: {
    oneLine:
      '5 prod databases · 3 MCP servers · 20 Airflow DAG files · 15 semantic views · 6 Cortex Search services.',
    stats: [
      { n: '5', label: 'prod databases' },
      { n: '3', label: 'MCP servers' },
      { n: '20', label: 'Airflow DAG files' },
      { n: '4', label: 'warehouses' },
      { n: '15', label: 'semantic views' },
      { n: '6', label: 'Cortex Search services' },
    ],
    intro: 'It has five production databases.',
  },
  tiles: [
    { body: 'Five production databases, each with a twin. Of 20 DAG files, 16 run in production. Eight warehouses run today. Agents answer from 15 semantic views and 6 Cortex Search services. The read server searches 4 Cortex Search services.' },
    { body: 'Secrets live in Snowflake, AWS Secrets Manager and encrypted Airflow connections, never in code. A daily check watches for a changed address.' },
  ],
}
const DIAG = { infra: { cards: [ { t: 'AWS Secrets Manager', s: 'sign-in, break-glass and tunnel keys' } ] } }
`

const sampleNotes = `export const NODE_NOTES = {
  lead: [
    [/^Semantic views/, 'Semantic views', '15 certified semantic views. Agents answer numeric questions from these, not from raw tables.'],
    [/^Cortex Search/, 'Cortex Search services', '6 Cortex Search services over documents, emails and transcripts for text retrieval.'],
  ],
  workflow: [
    [/^Required checks/, 'Required checks', 'Branch protection on household-platform requires ruff and pytest, gitleaks secret scanning, static checks and a Terraform plan before a merge.'],
  ],
  infra: [
    [/^AWS Secrets Manager/, 'AWS Secrets Manager', 'Holds script sign-in, the break-glass key and the tunnel keys. Nothing is written to disk.'],
  ],
}
`

test('parseArgs treats --check as a dry run', () => {
  const args = parseArgs(['--check', '--input', 'summary.json'])
  assert.equal(args.check, true)
  assert.equal(args.dryRun, true)
  assert.equal(args.input, 'summary.json')
})

test('validateSummary accepts the Stage 1 schema', () => {
  assert.equal(validateSummary(fixture).counts.prod_databases, 6)
})

test('sync updates structured counts without touching unrelated prose', () => {
  const result = syncSources({
    architectureSource: sampleArchitecture,
    nodeNotesSource: sampleNotes,
    summary: fixture,
  })
  assert.equal(result.changed, true)
  assert.match(result.architecture, /\{ n: '6', label: 'prod databases' \}/)
  assert.match(result.architecture, /\{ n: '22', label: 'Airflow DAG files' \}/)
  assert.match(result.architecture, /\{ n: '11', label: 'warehouses' \}/)
  assert.match(result.architecture, /6 prod databases · 3 MCP servers · 22 Airflow DAG files/)
  assert.match(result.architecture, /It has six production databases/)
  assert.match(result.architecture, /Six production databases/)
  assert.match(result.architecture, /Of 22 DAG files/)
  assert.match(result.architecture, /Eleven warehouses run today/)
  assert.match(result.architecture, /4 Cortex Search services/)
  assert.match(result.architecture, /90-day credential life/)
  assert.match(result.architecture, /runtime credentials · 90-day key rotation/)
  assert.match(result.nodeNotes, /Runtime credentials, including script sign-in/)
  assert.match(result.nodeNotes, /90-day credential life/)
  assert.match(result.nodeNotes, /gitleaks secret scanning/)
  assert.equal(result.architecture.includes('16 run in production'), true)
  assert.ok(result.diffs.some((diff) => diff.includes('src/data/architecture.js')))
})

test('sync is idempotent after the first pass', () => {
  const first = syncSources({
    architectureSource: sampleArchitecture,
    nodeNotesSource: sampleNotes,
    summary: fixture,
  })
  const second = syncSources({
    architectureSource: first.architecture,
    nodeNotesSource: first.nodeNotes,
    summary: fixture,
  })
  assert.equal(second.changed, false)
  assert.equal(second.architecture, first.architecture)
  assert.equal(second.nodeNotes, first.nodeNotes)
})

test('public-safety gate refuses dollar figures, ARNs, emails, Snowflake hostnames, and secret-like tokens', () => {
  const cases = [
    { counts: fixture.counts, security_posture: { ...fixture.security_posture, aws_secrets_manager: 'Budget is $20 a month.' } },
    { counts: fixture.counts, security_posture: { ...fixture.security_posture, aws_secrets_manager: 'Role arn:aws:iam::123456789012:role/demo' } },
    { counts: fixture.counts, security_posture: { ...fixture.security_posture, aws_secrets_manager: 'Contact owner@example.com' } },
    { counts: fixture.counts, security_posture: { ...fixture.security_posture, aws_secrets_manager: 'Host xy12345.us-east-1.snowflakecomputing.com' } },
    { counts: fixture.counts, security_posture: { ...fixture.security_posture, aws_secrets_manager: 'Token ghp_abcdefghijklmnopqrstuvwxyz1234' } },
  ]
  for (const partial of cases) {
    const summary = {
      schema_version: '1.0.0',
      source_repo: 'myorglab-repos/household-platform',
      ...partial,
    }
    assert.ok(findPublicSafetyViolations(summary).length > 0)
    assert.throws(() => assertPublicSafe(summary), /public-safety check/)
    assert.throws(
      () =>
        syncSources({
          architectureSource: sampleArchitecture,
          nodeNotesSource: sampleNotes,
          summary,
        }),
      /public-safety check/,
    )
  }
})

test('the Stage 1 fixture itself is public-safe', () => {
  assert.deepEqual(findPublicSafetyViolations(fixture), [])
})

test('the checked-in portfolio files already match the Stage 1 snapshot', () => {
  const architectureSource = fs.readFileSync(path.join(root, 'src/data/architecture.js'), 'utf8')
  const nodeNotesSource = fs.readFileSync(path.join(root, 'src/data/nodeNotes.js'), 'utf8')
  const result = syncSources({ architectureSource, nodeNotesSource, summary: fixture })
  assert.equal(result.changed, false)
  assert.match(architectureSource, /\{ n: '6', label: 'prod databases' \}/)
  assert.match(architectureSource, /\{ n: '22', label: 'Airflow DAG files' \}/)
  assert.match(architectureSource, /\{ n: '11', label: 'warehouses' \}/)
  assert.match(architectureSource, /90-day credential life/)
  assert.match(nodeNotesSource, /90-day credential life/)
  assert.match(nodeNotesSource, /AWS Secrets Manager/)
})

test('dry-run style sync does not require writing files', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'arch-sync-'))
  fs.mkdirSync(path.join(dir, 'src/data'), { recursive: true })
  fs.writeFileSync(path.join(dir, 'src/data/architecture.js'), sampleArchitecture)
  fs.writeFileSync(path.join(dir, 'src/data/nodeNotes.js'), sampleNotes)
  const before = fs.readFileSync(path.join(dir, 'src/data/architecture.js'), 'utf8')
  const result = syncSources({
    architectureSource: before,
    nodeNotesSource: sampleNotes,
    summary: fixture,
  })
  assert.equal(result.changed, true)
  assert.equal(fs.readFileSync(path.join(dir, 'src/data/architecture.js'), 'utf8'), before)
})
