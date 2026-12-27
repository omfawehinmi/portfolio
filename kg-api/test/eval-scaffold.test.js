import test from 'node:test'
import assert from 'node:assert/strict'
import { meanReciprocalRank, recallAtK, summarizeEval } from '../src/evalMetrics.js'

test('eval metrics score a ranked list', () => {
  assert.equal(recallAtK(['a', 'b', 'c'], ['b'], 5), 1)
  assert.equal(meanReciprocalRank(['x', 'b'], ['b']), 0.5)
  const summary = summarizeEval([
    { recall_at_5: 1, recall_at_10: 1, mrr: 1, answer_ok: true },
    { recall_at_5: 0, recall_at_10: 1, mrr: 0.5, answer_ok: false },
  ])
  assert.equal(summary.questions, 2)
  assert.equal(summary.recall_at_5, 0.5)
})
