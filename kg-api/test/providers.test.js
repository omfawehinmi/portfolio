import test from 'node:test'
import assert from 'node:assert/strict'
import {
  clearParameterCache,
  defaultProviderId,
  publicProviderStatus,
  readParameterValue,
  resolveProviderKeys,
} from '../src/secrets.js'
import { selectProvider } from '../src/providers.js'

test('missing SSM parameters mark cloud providers not configured and keep Qwen ready', async () => {
  const keys = await resolveProviderKeys(
    {
      xaiParameterName: '/myorglab/llm/xai_api_key',
      openaiParameterName: '/myorglab/llm/openai_api_key',
      xaiApiKey: '',
      openaiApiKey: '',
      awsProfile: 'kg-explorer',
      awsRegion: 'us-east-2',
    },
    {
      listAwsProfiles: async () => ['kg-explorer'],
      readParameterValue: async () => '',
    },
  )
  const status = publicProviderStatus(keys)
  assert.equal(status.grok.available, false)
  assert.equal(status.openai.available, false)
  assert.equal(status.qwen.available, true)
  assert.equal(status.grok.message, 'not configured')
  assert.equal(status.openai.message, 'not configured')
  assert.equal(defaultProviderId(status), 'qwen')
})

test('Grok becomes the default cloud option once keyed', () => {
  const status = publicProviderStatus({
    xai: { available: true, message: 'Configured for local testing/showcase only.' },
    openai: { available: false },
  })
  assert.equal(defaultProviderId(status), 'grok')
})

test('missing kg-explorer profile never falls back to default', async () => {
  const keys = await resolveProviderKeys(
    {
      xaiParameterName: '/myorglab/llm/xai_api_key',
      openaiParameterName: '/myorglab/llm/openai_api_key',
      xaiApiKey: '',
      openaiApiKey: '',
      awsProfile: 'kg-explorer',
      awsRegion: 'us-east-2',
    },
    {
      listAwsProfiles: async () => ['default'],
      readParameterValue: async () => {
        throw new Error('must not read SSM without the kg-explorer profile')
      },
    },
  )
  assert.equal(keys.xai.available, false)
  assert.equal(keys.openai.message, 'not configured')
})

test('default and super_user profiles are rejected even if listed', async () => {
  for (const awsProfile of ['default', 'super_user']) {
    const keys = await resolveProviderKeys(
      {
        xaiParameterName: '/myorglab/llm/xai_api_key',
        openaiParameterName: '/myorglab/llm/openai_api_key',
        xaiApiKey: '',
        openaiApiKey: '',
        awsProfile,
        awsRegion: 'us-east-2',
      },
      {
        listAwsProfiles: async () => ['default', 'super_user', 'kg-explorer'],
        readParameterValue: async () => {
          throw new Error('must not read with a blocked profile')
        },
      },
    )
    assert.equal(keys.xai.message, 'not configured')
    assert.equal(keys.openai.message, 'not configured')
  }
})

test('ParameterNotFound and AccessDenied map to not configured', async () => {
  clearParameterCache()
  for (const reason of ['ParameterNotFound', 'AccessDenied']) {
    const value = await readParameterValue(
      '/myorglab/llm/xai_api_key',
      { awsProfile: 'kg-explorer', awsRegion: 'us-east-2' },
      {
        runAws: async (args) => {
          assert.deepEqual(args.slice(0, 2), ['ssm', 'get-parameter'])
          assert.equal(args.includes('--with-decryption'), true)
          assert.equal(args.includes('--name'), true)
          assert.equal(args.includes('/myorglab/llm/xai_api_key'), true)
          assert.equal(args.some((part) => String(part).includes('describe')), false)
          return { ok: false, reason, stdout: '' }
        },
      },
    )
    assert.equal(value, '')
    clearParameterCache()
  }
})

test('SSM reads are cached so repeated lookups do not hammer AWS', async () => {
  clearParameterCache()
  let calls = 0
  const deps = {
    runAws: async () => {
      calls += 1
      return { ok: false, reason: 'ParameterNotFound', stdout: '' }
    },
  }
  const config = { awsProfile: 'kg-explorer', awsRegion: 'us-east-2' }
  await readParameterValue('/myorglab/llm/openai_api_key', config, deps)
  await readParameterValue('/myorglab/llm/openai_api_key', config, deps)
  assert.equal(calls, 1)
})

test('provider switch fails closed when a cloud key is missing', () => {
  const status = {
    grok: { available: false, message: 'not configured' },
    openai: { available: false, message: 'not configured' },
    qwen: { available: true, message: 'ok' },
  }
  assert.equal(selectProvider('qwen', status), 'qwen')
  assert.throws(() => selectProvider('grok', status), /not configured/)
  assert.throws(() => selectProvider('openai', status), /not configured/)
})
