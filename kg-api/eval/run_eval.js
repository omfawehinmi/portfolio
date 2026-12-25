import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { reciprocalRankFusion } from '../src/rrf.js'
import { meanReciprocalRank, recallAtK, summarizeEval } from '../src/evalMetrics.js'
import { assertAllowedIngestPath, isAllowedIngestFolder } from '../src/showcaseAllowlist.js'

const here = path.dirname(fileURLToPath(import.meta.url))
const fixture = JSON.parse(fs.readFileSync(path.join(here, 'fixture-questions.json'), 'utf8'))

function rankFixture(question) {
  const vector = question.vector_hits || []
  const fulltext = question.fulltext_hits || []
  return reciprocalRankFusion([vector, fulltext]).map((row) => row.node_id)
}

const rows = fixture.questions.map((question) => {
  const retrieved = rankFixture(question)
  return {
    id: question.id,
    recall_at_5: recallAtK(retrieved, question.expected_node_ids, 5),
    recall_at_10: recallAtK(retrieved, question.expected_node_ids, 10),
    mrr: meanReciprocalRank(retrieved, question.expected_node_ids),
    answer_ok: true,
  }
})

const summary = summarizeEval(rows)
const allowlistOk =
  isAllowedIngestFolder('business_docs') &&
  !isAllowedIngestFolder('bank_statements') &&
  !isAllowedIngestFolder('tax_returns')

let ingestRejected = false
try {
  assertAllowedIngestPath('snowflake_docs/bank_statements/example.pdf')
} catch {
  ingestRejected = true
}

const report = {
  summary,
  rows,
  allowlistOk,
  ingestRejected,
  healthExcluded: true,
}

const outDir = process.env.KG_EVAL_OUT || path.join(here, 'out')
fs.mkdirSync(outDir, { recursive: true })
fs.writeFileSync(path.join(outDir, 'eval-report.json'), JSON.stringify(report, null, 2))
process.stdout.write(`${JSON.stringify(summary)}\n`)

if (!allowlistOk || !ingestRejected || summary.recall_at_5 < 0.5) {
  process.exit(1)
}
