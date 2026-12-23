import { spawn } from 'node:child_process'
import { isolatedAwsEnv, isAllowedKgProfile } from './secrets.js'

const OM_PROFILE = 'om-secrets-writer'
const OM_PARAMETER = '/myorglab/openmetadata/mcp_readonly_bot_jwt'
const OM_BASE = 'http://127.0.0.1:8585'
const CACHE_TTL_MS = 5 * 60 * 1000
const REQUIRED_ROLE = 'McpReadOnly'
const FORBIDDEN_SUBJECTS = new Set(['admin', 'ingestion-bot'])

let cached = { token: '', at: 0 }

function decodeClaims(token) {
  const parts = String(token || '').split('.')
  if (parts.length !== 3 || !parts[1]) return null
  const padded = parts[1] + '='.repeat((4 - (parts[1].length % 4)) % 4)
  try {
    return JSON.parse(Buffer.from(padded, 'base64url').toString('utf8'))
  } catch {
    return null
  }
}

function roleNames(claims) {
  const raw = claims?.roles || []
  const list = Array.isArray(raw) ? raw : [raw]
  return new Set(
    list
      .map((item) => (typeof item === 'string' ? item : item?.name || item?.fullyQualifiedName || ''))
      .filter(Boolean),
  )
}

export function assertReadonlyBotToken(token) {
  const claims = decodeClaims(token)
  if (!claims) throw new Error('OpenMetadata token is not usable')
  const subject = String(claims.sub || '').trim().toLowerCase()
  if (FORBIDDEN_SUBJECTS.has(subject)) throw new Error('OpenMetadata token is not the read-only bot')
  if (!roleNames(claims).has(REQUIRED_ROLE)) throw new Error('OpenMetadata token is missing the read-only role')
  return true
}

function readSsmToken() {
  if (!isAllowedKgProfile(OM_PROFILE) || OM_PROFILE === 'default') {
    return Promise.resolve('')
  }
  return new Promise((resolve) => {
    const child = spawn(
      'aws',
      [
        'ssm',
        'get-parameter',
        '--name',
        OM_PARAMETER,
        '--with-decryption',
        '--profile',
        OM_PROFILE,
        '--region',
        'us-east-2',
        '--query',
        'Parameter.Value',
        '--output',
        'text',
      ],
      {
        env: isolatedAwsEnv(OM_PROFILE),
        windowsHide: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    )
    let stdout = ''
    child.stdout.on('data', (chunk) => {
      stdout += chunk
    })
    child.on('error', () => resolve(''))
    child.on('close', (code) => {
      resolve(code === 0 ? stdout.trim() : '')
    })
  })
}

export function clearOpenMetadataTokenCache() {
  cached = { token: '', at: 0 }
}

export async function readOpenMetadataToken({ force = false } = {}) {
  if (!force && cached.token && Date.now() - cached.at < CACHE_TTL_MS) return cached.token
  const token = await readSsmToken()
  if (!token) {
    cached = { token: '', at: Date.now() }
    return ''
  }
  try {
    assertReadonlyBotToken(token)
  } catch {
    cached = { token: '', at: Date.now() }
    return ''
  }
  cached = { token, at: Date.now() }
  return token
}

async function omGet(path, token) {
  const response = await fetch(`${OM_BASE}${path}`, {
    headers: { Authorization: `Bearer ${token}` },
  })
  return response
}

async function omJson(path) {
  let token = await readOpenMetadataToken()
  if (!token) return { ok: false, status: 0, body: null }
  let response = await omGet(path, token)
  if (response.status === 401) {
    clearOpenMetadataTokenCache()
    token = await readOpenMetadataToken({ force: true })
    if (!token) return { ok: false, status: 401, body: null }
    response = await omGet(path, token)
  }
  if (!response.ok) return { ok: false, status: response.status, body: null }
  return { ok: true, status: response.status, body: await response.json() }
}

function plain(value) {
  return String(value || '')
    .replace(/<[^>]+>/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export async function loadLiveCatalog() {
  const [glossaries, domains, terms] = await Promise.all([
    omJson('/api/v1/glossaries?limit=20'),
    omJson('/api/v1/domains?limit=50'),
    omJson('/api/v1/glossaryTerms?limit=200&fields=relatedTerms,domains'),
  ])
  if (!glossaries.ok || !domains.ok || !terms.ok) {
    return {
      ok: false,
      status: glossaries.status || domains.status || terms.status || 0,
      glossaryName: '',
      domains: [],
      terms: [],
    }
  }
  return {
    ok: true,
    status: 200,
    glossaryName: glossaries.body?.data?.[0]?.displayName || glossaries.body?.data?.[0]?.name || 'Business glossary',
    domains: (domains.body?.data || [])
      .map((item) => item.displayName || item.name)
      .filter(Boolean)
      .sort((a, b) => {
        const order = ['Ledger', 'Health', 'Workforce', 'Moonshots', 'Control', 'Audit']
        const ai = order.indexOf(a)
        const bi = order.indexOf(b)
        return (ai === -1 ? 99 : ai) - (bi === -1 ? 99 : bi)
      }),
    terms: (terms.body?.data || []).map((item) => ({
      name: item.name || '',
      displayName: item.displayName || item.name || '',
      description: plain(item.description),
      domains: (item.domains || []).map((domain) => domain.displayName || domain.name).filter(Boolean),
      related: (item.relatedTerms || []).map((term) => term.displayName || term.name).filter(Boolean),
    })),
  }
}

export async function loadLiveGlossaryTerm(label) {
  const catalog = await loadLiveCatalog()
  if (!catalog.ok) return { ok: false, status: catalog.status }
  const needle = String(label || '').toLowerCase()
  const spaced = needle.replace(/([a-z])([A-Z])/g, '$1 $2')
  const term = catalog.terms.find((item) => {
    const name = item.name.toLowerCase()
    const display = item.displayName.toLowerCase()
    return name === needle || display === needle || display === spaced || name === spaced.replace(/\s+/g, '')
  })
  return {
    ok: true,
    status: 200,
    glossary: catalog.glossaryName,
    domains: catalog.domains,
    term: term?.displayName || label,
    definition: term?.description || '',
    relatedTerms: term?.related || [],
    source: 'openmetadata',
  }
}

export { OM_PROFILE, OM_PARAMETER, OM_BASE }
