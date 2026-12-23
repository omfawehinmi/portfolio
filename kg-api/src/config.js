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

export function loadConfig(overrides = {}) {
  const fileEnv = parseEnvFile(path.join(apiRoot, '.env'))
  const env = { ...fileEnv, ...process.env, ...overrides }
  const neo4jFile = parseEnvFile(
    env.KG_NEO4J_ENV_FILE ||
      'C:\\Users\\mfawe\\cursor-worker\\household-platform\\platform\\neo4j\\.env',
  )
  return {
    host: env.KG_API_HOST || '127.0.0.1',
    port: num(env.KG_API_PORT, 8787),
    mode: env.KG_MODE || 'internal',
    maxOutputTokens: num(env.KG_MAX_OUTPUT_TOKENS, 1024),
    promptCharCap: num(env.KG_PROMPT_CHAR_CAP, 4000),
    requestTimeoutMs: num(env.KG_REQUEST_TIMEOUT_MS, 90000),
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
    xaiApiKey: env.XAI_API_KEY || '',
    openaiApiKey: env.OPENAI_API_KEY || '',
    neo4jUri: env.NEO4J_URI || neo4jFile.NEO4J_URI || 'bolt://127.0.0.1:7687',
    neo4jUser: env.NEO4J_USER || neo4jFile.NEO4J_USER || 'neo4j',
    neo4jPassword: env.NEO4J_PASSWORD || neo4jFile.NEO4J_PASSWORD || '',
    fixturesDir: path.join(apiRoot, 'fixtures'),
  }
}
