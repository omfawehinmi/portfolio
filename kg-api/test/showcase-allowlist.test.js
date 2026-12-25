import test from 'node:test'
import assert from 'node:assert/strict'
import {
  assertAllowedIngestPath,
  isAllowedIngestFolder,
  withoutSensitiveShowcase,
} from '../src/showcaseAllowlist.js'

test('folder allowlist accepts only non-sensitive business docs', () => {
  assert.equal(isAllowedIngestFolder('business_docs'), true)
  for (const folder of [
    'bank_statements',
    'tax_returns',
    'taxes_tolls',
    'installment_loan_details',
    'insurance_policies',
    'mortgage_home_docs',
    'health_docs',
  ]) {
    assert.equal(isAllowedIngestFolder(folder), false)
  }
})

test('sensitive ingest paths fail the allowlist test', () => {
  assert.equal(assertAllowedIngestPath('snowflake_docs/business_docs/note.txt'), 'business_docs')
  assert.throws(() => assertAllowedIngestPath('snowflake_docs/bank_statements/x.pdf'), /allowlist/)
  assert.throws(() => assertAllowedIngestPath('snowflake_docs/tax_returns/x.pdf'), /allowlist/)
})

test('showcase graph drops health and ledger rows', () => {
  const filtered = withoutSensitiveShowcase({
    nodes: [
      { node_id: 'vid-1', label: 'MoonshotVideo', source_database: 'MOONSHOTS' },
      { node_id: 'pat-1', label: 'HealthPatient', source_database: 'HOUSEHOLD_HEALTH' },
      { node_id: 'acct-1', label: 'LedgerAccount', source_database: 'HOUSEHOLD_LEDGER' },
    ],
    edges: [
      { start_node_id: 'vid-1', end_node_id: 'pat-1', source_database: 'HOUSEHOLD_HEALTH' },
    ],
  })
  assert.deepEqual(
    filtered.nodes.map((node) => node.node_id),
    ['vid-1'],
  )
  assert.equal(filtered.edges.length, 0)
})
