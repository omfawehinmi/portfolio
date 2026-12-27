import test from 'node:test'
import assert from 'node:assert/strict'
import {
  assertInputTokens,
  assertPromptSize,
  clampMaxTokens,
  createRateLimiter,
  createTokenLimiter,
  estimateTokens,
} from '../src/caps.js'

test('max token cap defaults to the configured ceiling', () => {
  assert.equal(clampMaxTokens(undefined, 1024), 1024)
  assert.equal(clampMaxTokens(4096, 1024), 1024)
  assert.equal(clampMaxTokens(256, 1024), 256)
})

test('prompt size cap rejects oversized text', () => {
  assert.equal(assertPromptSize('short', 10), 5)
  assert.throws(() => assertPromptSize('abcdefghijk', 10), /character cap/)
})

test('input token cap rejects oversized prompts', () => {
  assert.equal(estimateTokens('abcd'), 1)
  assert.equal(assertInputTokens('abcd', 2), 1)
  assert.throws(() => assertInputTokens('abcdefghijkl', 2), /input token cap/)
})

test('per-IP and global rate limits fail closed', () => {
  const limiter = createRateLimiter({ perIp: 2, globalLimit: 3, windowMs: 60_000 })
  limiter.check('10.0.0.1')
  limiter.check('10.0.0.1')
  assert.throws(() => limiter.check('10.0.0.1'), /Per-IP/)
  limiter.check('10.0.0.2')
  assert.throws(() => limiter.check('10.0.0.3'), /Global/)
})

test('per-minute token limiter fails closed', () => {
  const limiter = createTokenLimiter({ tokensPerMinute: 10, windowMs: 60_000 })
  limiter.check(6)
  assert.throws(() => limiter.check(5), /Per-minute token limit/)
})
