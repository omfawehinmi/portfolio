import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const here = path.dirname(fileURLToPath(import.meta.url))
const apiRoot = path.join(here, '..')

function parseEnvFile(filePath) {
  if (!filePath || !fs.existsSync(filePath)) return {}
  const out = {}
  for (const line of fs.readFileSync(filePath, 'utf8').split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue
    const idx = trimmed.indexOf('=')
    if (idx < 1) continue
    const key = trimmed.slice(0, idx).trim()
    let value = trimmed.slice(idx + 1).trim()
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1)
    }
    out[key] = value
  }
  return out
}

function num(value, fallback) {
  const n = Number(value)
  return Number.isFinite(n) ? n : fallback
}

function flag(value, fallback = false) {
  if (value === undefined || value === null || value === '') return fallback
  return ['1', 'true', 'yes', 'on'].includes(String(value).toLowerCase())
}

export function loadConfig(overrides = {}) {
  const fileEnv = parseEnvFile(path.join(apiRoot, '.env'))
  const env = { ...fileEnv, ...process.env, ...overrides }
  const neo4jFile = parseEnvFile(
    env.KG_NEO4J_ENV_FILE ||
      'C:\\Users\\mfawe\\cursor-worker\\household-platform\\platform\\neo4j\\.env',
  )
  const runtime = env.KG_RUNTIME === 'container' ? 'container' : 'pc'
  return {
    runtime,
    host: env.KG_API_HOST || '127.0.0.1',
    port: num(env.KG_API_PORT, 8787),
    mode: env.KG_MODE || (runtime === 'container' ? 'public' : 'internal'),
    maxOutputTokens: num(env.KG_MAX_OUTPUT_TOKENS, 1024),
    maxInputTokens: num(env.KG_MAX_INPUT_TOKENS, 3000),
    tokensPerMinute: num(env.KG_TOKENS_PER_MINUTE, 20000),
    promptCharCap: num(env.KG_PROMPT_CHAR_CAP, 4000),
    requestTimeoutMs: num(env.KG_REQUEST_TIMEOUT_MS, runtime === 'container' ? 25000 : 90000),
    apimTimeoutMs: num(env.KG_APIM_TIMEOUT_MS, 30000),
    rateLimitPerIp: num(env.KG_RATE_LIMIT_PER_IP, 30),
    rateLimitGlobal: num(env.KG_RATE_LIMIT_GLOBAL, 120),
    evalDir: env.KG_EVAL_DIR || 'G:\\ontology-lora\\eval',
    evalManifest: env.KG_EVAL_MANIFEST || '',
    ollamaHost: env.OLLAMA_HOST || 'http://127.0.0.1:11434',
    ollamaModel: env.OLLAMA_MODEL || 'qwen2.5:7b-instruct',
    awsRegion: env.AWS_REGION || 'us-east-2',
    awsProfile: env.KG_AWS_PROFILE || 'kg-explorer',
    xaiParameterName: env.XAI_PARAMETER_NAME || '/myorglab/llm/xai_api_key',
    openaiParameterName: env.OPENAI_PARAMETER_NAME || '/myorglab/llm/openai_api_key',
    azureOpenaiKeyParameterName: env.AZURE_OPENAI_KEY_PARAMETER_NAME || '/myorglab/llm/azure_openai_api_key',
    azureOpenaiEndpointParameterName:
      env.AZURE_OPENAI_ENDPOINT_PARAMETER_NAME || '/myorglab/llm/azure_openai_endpoint',
    xaiApiKey: env.XAI_API_KEY || '',
    openaiApiKey: env.OPENAI_API_KEY || '',
    azureOpenaiApiKey: env.AZURE_OPENAI_API_KEY || '',
    azureOpenaiEndpoint: env.AZURE_OPENAI_ENDPOINT || '',
    azureOpenaiDeployment: env.AZURE_OPENAI_DEPLOYMENT || 'gpt-4.1-mini',
    azureOpenaiModel: env.AZURE_OPENAI_MODEL || 'gpt-4.1-mini',
    azureOpenaiApiVersion: env.AZURE_OPENAI_API_VERSION || '2024-10-21',
    graphBackend: env.KG_GRAPH_BACKEND || (runtime === 'container' ? 'synthetic' : 'local-neo4j'),
    pcKgApiUrl: env.KG_PC_KG_API_URL || '',
    cfAccessClientId: env.CF_ACCESS_CLIENT_ID || '',
    cfAccessClientSecret: env.CF_ACCESS_CLIENT_SECRET || '',
    pcGraphTimeoutMs: num(env.KG_PC_GRAPH_TIMEOUT_MS, 8000),
    searchBackend: env.KG_SEARCH_BACKEND || 'local',
    azureSearchEndpoint: env.AZURE_SEARCH_ENDPOINT || '',
    azureSearchIndex: env.AZURE_SEARCH_INDEX || 'kg-showcase-synthetic',
    azureSearchKey: env.AZURE_SEARCH_KEY || '',
    searchIndexMaxBytes: num(env.KG_SEARCH_INDEX_MAX_BYTES, 50 * 1024 * 1024),
    neo4jUri: env.NEO4J_URI || neo4jFile.NEO4J_URI || 'bolt://127.0.0.1:7687',
    neo4jUser: env.NEO4J_USER || neo4jFile.NEO4J_USER || 'neo4j',
    neo4jPassword: env.NEO4J_PASSWORD || neo4jFile.NEO4J_PASSWORD || '',
    entraTenantId: env.ENTRA_TENANT_ID || '',
    entraAudience: env.ENTRA_AUDIENCE || '',
    entraIssuer: env.ENTRA_ISSUER || '',
    requireJwt: flag(env.KG_REQUIRE_JWT, runtime === 'container'),
    fixturesDir: path.join(apiRoot, 'fixtures'),
  }
}
