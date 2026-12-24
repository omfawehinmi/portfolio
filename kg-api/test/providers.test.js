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
import { loadConfig } from '../src/config.js'

test('missing SSM parameters mark cloud providers not configured and keep Qwen ready', async () => {
  const keys = await resolveProviderKeys(
    {
      xaiParameterName: '/myorglab/llm/xai_api_key',
      openaiParameterName: '/myorglab/llm/openai_api_key',
      azureOpenaiKeyParameterName: '/myorglab/llm/azure_openai_api_key',
      azureOpenaiEndpointParameterName: '/myorglab/llm/azure_openai_endpoint',
      azureOpenaiDeployment: 'gpt-4.1-mini',
      xaiApiKey: '',
      openaiApiKey: '',
      azureOpenaiApiKey: '',
      azureOpenaiEndpoint: '',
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
  assert.equal(status.azure.available, false)
  assert.equal(status.qwen.available, true)
  assert.equal(status.grok.message, 'not configured')
  assert.equal(status.openai.message, 'not configured')
  assert.equal(status.azure.message, 'not configured')
  assert.equal(defaultProviderId(status), 'qwen')
})

test('Grok becomes the default cloud option once keyed', () => {
  const status = publicProviderStatus({
    xai: { available: true, message: 'Configured for local testing/showcase only.' },
    openai: { available: false },
    azure: { available: false },
  })
  assert.equal(defaultProviderId(status), 'grok')
})

test('Azure OpenAI stays not configured until key, endpoint, and deployment exist', async () => {
  const keys = await resolveProviderKeys(
    {
      xaiParameterName: '/myorglab/llm/xai_api_key',
      openaiParameterName: '/myorglab/llm/openai_api_key',
      azureOpenaiKeyParameterName: '/myorglab/llm/azure_openai_api_key',
      azureOpenaiEndpointParameterName: '/myorglab/llm/azure_openai_endpoint',
      azureOpenaiDeployment: 'gpt-4.1-mini',
      xaiApiKey: '',
      openaiApiKey: '',
      azureOpenaiApiKey: 'local-test-key',
      azureOpenaiEndpoint: '',
      awsProfile: 'kg-explorer',
      awsRegion: 'us-east-2',
    },
    {
      listAwsProfiles: async () => ['kg-explorer'],
      readParameterValue: async () => '',
    },
  )
  assert.equal(keys.azure.available, false)
  assert.equal(publicProviderStatus(keys).azure.message, 'not configured')
})

test('missing kg-explorer profile never falls back to default', async () => {
  const keys = await resolveProviderKeys(
    {
      xaiParameterName: '/myorglab/llm/xai_api_key',
      openaiParameterName: '/myorglab/llm/openai_api_key',
      azureOpenaiKeyParameterName: '/myorglab/llm/azure_openai_api_key',
      azureOpenaiEndpointParameterName: '/myorglab/llm/azure_openai_endpoint',
      azureOpenaiDeployment: 'gpt-4.1-mini',
      xaiApiKey: '',
      openaiApiKey: '',
      azureOpenaiApiKey: '',
      azureOpenaiEndpoint: '',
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
  assert.equal(keys.azure.message, 'not configured')
})

test('default and super_user profiles are rejected even if listed', async () => {
  for (const awsProfile of ['default', 'super_user']) {
    const keys = await resolveProviderKeys(
      {
        xaiParameterName: '/myorglab/llm/xai_api_key',
        openaiParameterName: '/myorglab/llm/openai_api_key',
        azureOpenaiKeyParameterName: '/myorglab/llm/azure_openai_api_key',
        azureOpenaiEndpointParameterName: '/myorglab/llm/azure_openai_endpoint',
        azureOpenaiDeployment: 'gpt-4.1-mini',
        xaiApiKey: '',
        openaiApiKey: '',
        azureOpenaiApiKey: '',
        azureOpenaiEndpoint: '',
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
    assert.equal(keys.azure.message, 'not configured')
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
    azure: { available: false, message: 'not configured' },
    qwen: { available: true, message: 'ok' },
  }
  assert.equal(selectProvider('qwen', status), 'qwen')
  assert.throws(() => selectProvider('grok', status), /not configured/)
  assert.throws(() => selectProvider('openai', status), /not configured/)
  assert.throws(() => selectProvider('azure', status), /not configured/)
})

test('Azure deployment and model stay config values', () => {
  const config = loadConfig({
    AZURE_OPENAI_DEPLOYMENT: 'gpt-4o-mini',
    AZURE_OPENAI_MODEL: 'gpt-4o-mini',
  })
  assert.equal(config.azureOpenaiDeployment, 'gpt-4o-mini')
  assert.equal(config.azureOpenaiModel, 'gpt-4o-mini')
})
