import test from 'node:test'
import assert from 'node:assert/strict'
import { assertReadonlyBotToken, OM_PROFILE } from '../src/openmetadata.js'
import { isAllowedKgProfile } from '../src/secrets.js'

function fakeJwt(claims) {
  const payload = Buffer.from(JSON.stringify(claims)).toString('base64url')
  return `aaa.${payload}.bbb`
}

test('OpenMetadata reads use the om-secrets-writer profile only', () => {
  assert.equal(OM_PROFILE, 'om-secrets-writer')
  assert.equal(isAllowedKgProfile('default'), false)
  assert.equal(isAllowedKgProfile('om-secrets-writer'), true)
})

test('read-only bot claims are accepted and admin claims are rejected', () => {
  assert.equal(
    assertReadonlyBotToken(fakeJwt({ sub: 'mcp-readonly-bot', roles: ['McpReadOnly'] })),
    true,
  )
  assert.throws(() => assertReadonlyBotToken(fakeJwt({ sub: 'admin', roles: ['Admin'] })))
  assert.throws(() => assertReadonlyBotToken(fakeJwt({ sub: 'mcp-readonly-bot', roles: ['DataConsumer'] })))
})
