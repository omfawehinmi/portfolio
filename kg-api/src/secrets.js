import { spawn } from 'node:child_process'

const BLOCKED_PROFILES = new Set(['', 'default', 'super_user'])
const CACHE_TTL_MS = 5 * 60 * 1000
const cache = new Map()

export function isAllowedKgProfile(profile) {
  const name = String(profile || '').trim()
  return Boolean(name) && !BLOCKED_PROFILES.has(name)
}

export function isolatedAwsEnv(profile) {
  const env = { ...process.env }
  delete env.AWS_ACCESS_KEY_ID
  delete env.AWS_SECRET_ACCESS_KEY
  delete env.AWS_SESSION_TOKEN
  delete env.AWS_SECURITY_TOKEN
  delete env.AWS_PROFILE
  delete env.AWS_DEFAULT_PROFILE
  env.AWS_PROFILE = profile
  env.AWS_DEFAULT_PROFILE = profile
  env.AWS_SDK_LOAD_CONFIG = '1'
  return env
}

export async function listAwsProfiles() {
  return new Promise((resolve) => {
    const child = spawn('aws', ['configure', 'list-profiles'], {
      windowsHide: true,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: isolatedAwsEnv('kg-explorer'),
    })
    let stdout = ''
    child.stdout.on('data', (chunk) => {
      stdout += chunk
    })
    child.on('error', () => resolve([]))
    child.on('close', () => {
      resolve(
        stdout
          .split(/\r?\n/)
          .map((line) => line.trim())
          .filter(Boolean),
      )
    })
  })
}

function classifySsmFailure(stderr) {
  const text = String(stderr || '')
  if (text.includes('ParameterNotFound')) return 'ParameterNotFound'
  if (text.includes('AccessDenied')) return 'AccessDenied'
  return 'unavailable'
}

function runAws(args, { profile, region }) {
  if (!isAllowedKgProfile(profile)) {
    return Promise.resolve({ ok: false, reason: 'profile_blocked', stdout: '' })
  }
  return new Promise((resolve) => {
    const child = spawn(
      'aws',
      [...args, '--region', region, '--profile', profile, '--output', 'json'],
      {
        env: isolatedAwsEnv(profile),
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    )
    let stdout = ''
    let stderr = ''
    child.stdout.on('data', (chunk) => {
      stdout += chunk
    })
    child.stderr.on('data', (chunk) => {
      stderr += chunk
    })
    child.on('error', () => resolve({ ok: false, reason: 'spawn_failed', stdout: '' }))
    child.on('close', (code) => {
      resolve({
        ok: code === 0,
        reason: code === 0 ? 'ok' : classifySsmFailure(stderr),
        stdout,
      })
    })
  })
}

export function clearParameterCache() {
  cache.clear()
}

export async function readParameterValue(name, config, deps = {}) {
  const cacheKey = `${config.awsProfile}|${config.awsRegion}|${name}`
  const hit = cache.get(cacheKey)
  if (hit && Date.now() - hit.at < CACHE_TTL_MS) return hit.value

  const runner = deps.runAws || runAws
  const result = await runner(
    ['ssm', 'get-parameter', '--name', name, '--with-decryption', '--query', 'Parameter.Value'],
    { profile: config.awsProfile, region: config.awsRegion },
  )
  let value = ''
  if (result.ok) {
    try {
      const parsed = JSON.parse(result.stdout)
      value = typeof parsed === 'string' ? parsed : ''
    } catch {
      value = ''
    }
  }
  cache.set(cacheKey, { at: Date.now(), value, reason: result.reason || 'unavailable' })
  return value
}

function unconfigured(paramName) {
  return {
    available: false,
    parameterExists: false,
    parameterName: paramName,
    key: '',
    message: 'not configured',
  }
}

async function resolveOne({ envKey, paramName, config, readValue, profileReady }) {
  let key = envKey || ''
  if (!key && profileReady) {
    key = await readValue(paramName, config)
  }
  return {
    available: Boolean(key),
    parameterExists: Boolean(key),
    parameterName: paramName,
    key,
    message: key ? 'Configured for local testing/showcase only.' : 'not configured',
  }
}

export async function resolveProviderKeys(config, deps = {}) {
  const readValue = deps.readParameterValue || readParameterValue
  const profiles = deps.listAwsProfiles ? await deps.listAwsProfiles() : await listAwsProfiles()
  const profileReady =
    isAllowedKgProfile(config.awsProfile) && profiles.includes(config.awsProfile)

  if (!profileReady && !config.xaiApiKey && !config.openaiApiKey) {
    return {
      xai: unconfigured(config.xaiParameterName),
      openai: unconfigured(config.openaiParameterName),
    }
  }

  const xai = await resolveOne({
    envKey: config.xaiApiKey,
    paramName: config.xaiParameterName,
    config,
    readValue,
    profileReady,
  })
  const openai = await resolveOne({
    envKey: config.openaiApiKey,
    paramName: config.openaiParameterName,
    config,
    readValue,
    profileReady,
  })
  return { xai, openai }
}

export function publicProviderStatus(keys) {
  return {
    grok: {
      id: 'grok',
      label: 'Grok (xAI API)',
      showcaseOnly: true,
      available: Boolean(keys.xai?.available),
      configured: Boolean(keys.xai?.available),
      message: keys.xai?.available ? keys.xai.message : 'not configured',
      parameterName: keys.xai?.parameterName || '/myorglab/llm/xai_api_key',
    },
    openai: {
      id: 'openai',
      label: 'OpenAI API',
      showcaseOnly: true,
      available: Boolean(keys.openai?.available),
      configured: Boolean(keys.openai?.available),
      message: keys.openai?.available ? keys.openai.message : 'not configured',
      parameterName: keys.openai?.parameterName || '/myorglab/llm/openai_api_key',
    },
    qwen: {
      id: 'qwen',
      label: 'Local Qwen',
      showcaseOnly: false,
      available: true,
      configured: true,
      message: 'Uses the local Ollama qwen2.5:7b-instruct model.',
    },
  }
}

export function defaultProviderId(status) {
  if (status?.grok?.available) return 'grok'
  return 'qwen'
}
