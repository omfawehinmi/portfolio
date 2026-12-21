#!/usr/bin/env node
// Sync public-safe Household Data Platform counts and security posture into
// src/data/architecture.js and src/data/nodeNotes.js.
//
// Usage:
//   node scripts/sync-architecture.mjs --input docs/architecture-summary.json
//   node scripts/sync-architecture.mjs --check --input path/to/architecture-summary.json
//   node scripts/sync-architecture.mjs --dry-run
//
// Without --input, the script fetches docs/architecture-summary.json from
// myorglab-repos/household-platform main using HOUSEHOLD_PLATFORM_TOKEN.

import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = path.join(path.dirname(fileURLToPath(import.meta.url)), '..')
const ARCHITECTURE_REL = 'src/data/architecture.js'
const NODE_NOTES_REL = 'src/data/nodeNotes.js'
const SOURCE_REPO = 'myorglab-repos/household-platform'
const SOURCE_PATH = 'docs/architecture-summary.json'
const SOURCE_REF = 'main'
const SCHEMA_VERSION = '1.0.0'

const COUNT_KEYS = [
  'prod_databases',
  'dags',
  'warehouses',
  'semantic_views',
  'cortex_search_services',
  'mcp_tools',
  'mcp_servers',
  'dbt_models',
]

const POSTURE_KEYS = [
  'aws_secrets_manager',
  'ci_secret_scanning',
  'key_rotation',
  'least_privilege_snowflake_roles',
  'zero_hardcoded_credentials',
]

const NUMBER_WORDS = [
  'zero',
  'one',
  'two',
  'three',
  'four',
  'five',
  'six',
  'seven',
  'eight',
  'nine',
  'ten',
  'eleven',
  'twelve',
  'thirteen',
  'fourteen',
  'fifteen',
  'sixteen',
  'seventeen',
  'eighteen',
  'nineteen',
  'twenty',
]

const STAT_LABELS = {
  prod_databases: 'prod databases',
  mcp_servers: 'MCP servers',
  dags: 'Airflow DAG files',
  warehouses: 'warehouses',
  semantic_views: 'semantic views',
  cortex_search_services: 'Cortex Search services',
}

const PUBLIC_SAFETY_RULES = [
  { id: 'dollar-figure', re: /\$\s*\d|\bUSD\s*\d|\d+\s*USD\b/i },
  { id: 'arn', re: /\barn:aws:[a-z0-9-]+:/i },
  { id: 'email', re: /\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/i },
  { id: 'snowflake-hostname', re: /\b[a-z0-9.-]*snowflakecomputing\.com\b/i },
  {
    id: 'secret-like-token',
    re: /\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)\b/,
  },
]

export function parseArgs(argv) {
  const args = {
    input: null,
    check: false,
    dryRun: false,
    root: ROOT,
    help: false,
  }
  for (let i = 0; i < argv.length; i += 1) {
    const token = argv[i]
    if (token === '--help' || token === '-h') args.help = true
    else if (token === '--check') args.check = true
    else if (token === '--dry-run') args.dryRun = true
    else if (token === '--input') {
      args.input = argv[i + 1]
      i += 1
    } else if (token === '--root') {
      args.root = argv[i + 1]
      i += 1
    } else {
      throw new Error(`Unknown argument: ${token}`)
    }
  }
  if (args.check) args.dryRun = true
  return args
}

export function numberWord(n, { capitalize = false } = {}) {
  const word = NUMBER_WORDS[n]
  if (!word) return String(n)
  return capitalize ? word[0].toUpperCase() + word.slice(1) : word
}

export function collectStrings(value, out = []) {
  if (typeof value === 'string') out.push(value)
  else if (Array.isArray(value)) value.forEach((item) => collectStrings(item, out))
  else if (value && typeof value === 'object') {
    Object.values(value).forEach((item) => collectStrings(item, out))
  }
  return out
}

export function findPublicSafetyViolations(summary) {
  const hits = []
  for (const text of collectStrings(summary)) {
    for (const rule of PUBLIC_SAFETY_RULES) {
      if (rule.re.test(text)) hits.push({ id: rule.id, sample: text.slice(0, 80) })
    }
  }
  return hits
}

export function assertPublicSafe(summary) {
  const hits = findPublicSafetyViolations(summary)
  if (hits.length) {
    const kinds = [...new Set(hits.map((hit) => hit.id))].join(', ')
    throw new Error(`Refusing to sync: architecture summary failed the public-safety check (${kinds}).`)
  }
}

export function validateSummary(summary) {
  if (!summary || typeof summary !== 'object') {
    throw new Error('architecture-summary.json must be an object.')
  }
  if (summary.schema_version !== SCHEMA_VERSION) {
    throw new Error(`Unsupported schema_version: ${summary.schema_version}`)
  }
  if (summary.source_repo !== SOURCE_REPO) {
    throw new Error(`Unexpected source_repo: ${summary.source_repo}`)
  }
  const counts = summary.counts
  if (!counts || typeof counts !== 'object') {
    throw new Error('counts object is required.')
  }
  for (const key of COUNT_KEYS) {
    if (!Number.isInteger(counts[key]) || counts[key] < 0) {
      throw new Error(`counts.${key} must be a non-negative integer.`)
    }
  }
  const posture = summary.security_posture
  if (!posture || typeof posture !== 'object') {
    throw new Error('security_posture object is required.')
  }
  for (const key of POSTURE_KEYS) {
    if (typeof posture[key] !== 'string' || !posture[key].trim()) {
      throw new Error(`security_posture.${key} must be a non-empty string.`)
    }
  }
  return summary
}

function replaceStat(source, label, next) {
  const re = new RegExp(`(\\{ n: ')(\\d+)(', label: '${label}' \\})`)
  if (!re.test(source)) {
    throw new Error(`Could not find stat slot for "${label}" in architecture.js`)
  }
  return source.replace(re, `$1${next}$3`)
}

function replaceCountedPhrase(source, pattern, next, label) {
  const re = new RegExp(pattern, 'g')
  if (!re.test(source)) return source
  return source.replace(new RegExp(pattern, 'g'), (...args) => {
    const match = args[0]
    return match.replace(/\d+/, String(next))
  })
}

function replaceWordCount(source, nounPhrase, next) {
  const words = NUMBER_WORDS.flatMap((word) => [word, word[0].toUpperCase() + word.slice(1)]).join('|')
  const re = new RegExp(`\\b(${words}) ${nounPhrase}\\b`, 'g')
  return source.replace(re, (_, matched) => {
    const capitalize = matched[0] === matched[0].toUpperCase()
    return `${numberWord(next, { capitalize })} ${nounPhrase}`
  })
}

function currentStat(source, label) {
  const re = new RegExp(`\\{ n: '(\\d+)', label: '${label}' \\}`)
  const match = source.match(re)
  return match ? Number(match[1]) : null
}

function replaceExact(source, from, to) {
  if (!from || from === to) return source
  if (!source.includes(from)) return source
  return source.split(from).join(to)
}

export function postureCopy(posture) {
  const rotationDays = (posture.key_rotation.match(/(\d+)-day/) || [])[1] || '90'
  return {
    awsNote:
      'Runtime credentials, including script sign-in, the break-glass key and the tunnel keys, live in AWS Secrets Manager. Secret values are not committed to git. Snowflake key pairs rotate automatically on a ' +
      rotationDays +
      '-day credential life.',
    awsCard: 'runtime credentials · ' + rotationDays + '-day key rotation',
    infraSentence:
      ' Runtime credentials live in AWS Secrets Manager, and Snowflake key pairs rotate automatically with a ' +
      rotationDays +
      '-day credential life.',
    gitleaksNote: posture.ci_secret_scanning,
    leastPrivilegeNote: posture.least_privilege_snowflake_roles,
    zeroHardcodedNote: posture.zero_hardcoded_credentials,
  }
}

export function syncArchitectureSource(source, summary) {
  const counts = summary.counts
  let next = source

  for (const [key, label] of Object.entries(STAT_LABELS)) {
    next = replaceStat(next, label, counts[key])
  }

  next = replaceCountedPhrase(next, '\\d+ prod databases', counts.prod_databases)
  next = replaceCountedPhrase(next, '\\d+ MCP servers', counts.mcp_servers)
  next = replaceCountedPhrase(next, '\\d+ Airflow DAG files', counts.dags)
  next = replaceCountedPhrase(next, 'Of \\d+ DAG files', counts.dags)
  next = replaceCountedPhrase(next, '\\d+ semantic views', counts.semantic_views)
  next = replaceCountedPhrase(next, '\\d+ Analyst views', counts.semantic_views)
  next = replaceCountedPhrase(next, '\\d+ certified semantic views', counts.semantic_views)

  const previousSearchTotal = currentStat(source, 'Cortex Search services')
  if (previousSearchTotal != null) {
    next = next.replace(
      new RegExp(`\\b${previousSearchTotal} Cortex Search services\\b`, 'g'),
      `${counts.cortex_search_services} Cortex Search services`,
    )
  }

  next = replaceWordCount(next, 'production databases', counts.prod_databases)
  next = replaceCountedPhrase(next, '\\d+ MCP tools', counts.mcp_tools)
  next = replaceCountedPhrase(next, '\\d+ dbt models', counts.dbt_models)
  next = replaceCountedPhrase(next, 'dbt builds \\d+ models', counts.dbt_models)
  next = replaceCountedPhrase(next, 'connect agents to \\d+ tools', counts.mcp_tools)
  next = next.replace(
    /\b(?:Eight|eleven|Eleven|eight|Twelve|twelve|Nine|nine|Ten|ten) warehouses run today\b/g,
    `${numberWord(counts.warehouses, { capitalize: true })} warehouses run today`,
  )

  const copy = postureCopy(summary.security_posture)
  next = replaceExact(
    next,
    "{ t: 'AWS Secrets Manager', s: 'sign-in, break-glass and tunnel keys' }",
    `{ t: 'AWS Secrets Manager', s: '${copy.awsCard}' }`,
  )
  next = replaceExact(
    next,
    `{ t: 'AWS Secrets Manager', s: '${copy.awsCard}' }`,
    `{ t: 'AWS Secrets Manager', s: '${copy.awsCard}' }`,
  )

  const secretsSentence =
    'Secrets live in Snowflake, AWS Secrets Manager and encrypted Airflow connections, never in code.'
  if (next.includes(secretsSentence) && !next.includes('90-day credential life')) {
    next = next.replace(secretsSentence, secretsSentence + copy.infraSentence)
  }

  return next
}

export function syncNodeNotesSource(source, summary) {
  const counts = summary.counts
  let next = source
  next = replaceCountedPhrase(next, '\\d+ certified semantic views', counts.semantic_views)
  next = replaceCountedPhrase(next, '\\d+ semantic views', counts.semantic_views)
  next = replaceWordCount(next, 'production databases', counts.prod_databases)
  next = next.replace(
    /\b\d+ Cortex Search services over documents, emails and transcripts\b/g,
    `${counts.cortex_search_services} Cortex Search services over documents, emails and transcripts`,
  )

  const copy = postureCopy(summary.security_posture)
  next = replaceExact(
    next,
    "'Holds script sign-in, the break-glass key and the tunnel keys. Nothing is written to disk.'",
    `'${copy.awsNote}'`,
  )
  next = replaceExact(next, `'${copy.awsNote}'`, `'${copy.awsNote}'`)

  if (!next.includes('gitleaks secret scanning')) {
    throw new Error('nodeNotes.js is missing the gitleaks required-checks note.')
  }
  return next
}

export function unifiedDiff(before, after, relPath) {
  if (before === after) return ''
  const beforeLines = before.split('\n')
  const afterLines = after.split('\n')
  const lines = [`--- a/${relPath}`, `+++ b/${relPath}`]
  const max = Math.max(beforeLines.length, afterLines.length)
  for (let i = 0; i < max; i += 1) {
    const left = beforeLines[i]
    const right = afterLines[i]
    if (left === right) continue
    if (left !== undefined) lines.push(`-${left}`)
    if (right !== undefined) lines.push(`+${right}`)
  }
  return lines.join('\n')
}

export function syncSources({ architectureSource, nodeNotesSource, summary }) {
  validateSummary(summary)
  assertPublicSafe(summary)
  const architecture = syncArchitectureSource(architectureSource, summary)
  const nodeNotes = syncNodeNotesSource(nodeNotesSource, summary)
  return {
    architecture,
    nodeNotes,
    changed: architecture !== architectureSource || nodeNotes !== nodeNotesSource,
    diffs: [
      unifiedDiff(architectureSource, architecture, ARCHITECTURE_REL),
      unifiedDiff(nodeNotesSource, nodeNotes, NODE_NOTES_REL),
    ].filter(Boolean),
  }
}

export async function loadSummary({ input, token, fetchImpl = fetch } = {}) {
  if (input) {
    const raw = fs.readFileSync(path.resolve(input), 'utf8')
    return JSON.parse(raw)
  }
  if (!token) {
    throw new Error(
      'HOUSEHOLD_PLATFORM_TOKEN is not set. Add a fine-grained read-only PAT for myorglab-repos/household-platform, or pass --input <path>.',
    )
  }
  const url = `https://api.github.com/repos/${SOURCE_REPO}/contents/${SOURCE_PATH}?ref=${SOURCE_REF}`
  const response = await fetchImpl(url, {
    headers: {
      Accept: 'application/vnd.github.raw',
      Authorization: `Bearer ${token}`,
      'User-Agent': 'omfawehinmi-portfolio-architecture-sync',
      'X-GitHub-Api-Version': '2022-11-28',
    },
  })
  if (!response.ok) {
    throw new Error(
      `Could not fetch ${SOURCE_PATH} from ${SOURCE_REPO}@${SOURCE_REF} (HTTP ${response.status}). Confirm HOUSEHOLD_PLATFORM_TOKEN can read that private repository.`,
    )
  }
  const text = await response.text()
  try {
    return JSON.parse(text)
  } catch {
    const parsed = JSON.parse(text)
    if (parsed && parsed.content) {
      return JSON.parse(Buffer.from(parsed.content, 'base64').toString('utf8'))
    }
    throw new Error('GitHub response was not architecture-summary.json.')
  }
}

function printHelp() {
  console.log(`Sync household-platform architecture counts into the portfolio.

Options:
  --input <path>   Read a local architecture-summary.json
  --check          Print diffs and fail when files would change
  --dry-run        Print diffs without writing files
  --root <path>    Portfolio repo root (defaults to this checkout)
`)
}

export async function run(argv = process.argv.slice(2), env = process.env) {
  const args = parseArgs(argv)
  if (args.help) {
    printHelp()
    return { changed: false, wrote: false }
  }

  const summary = await loadSummary({
    input: args.input,
    token: env.HOUSEHOLD_PLATFORM_TOKEN,
  })
  const architecturePath = path.join(args.root, ARCHITECTURE_REL)
  const nodeNotesPath = path.join(args.root, NODE_NOTES_REL)
  const architectureSource = fs.readFileSync(architecturePath, 'utf8')
  const nodeNotesSource = fs.readFileSync(nodeNotesPath, 'utf8')
  const result = syncSources({ architectureSource, nodeNotesSource, summary })

  if (!result.changed) {
    console.log('Architecture counts and security posture already match the summary.')
    return { ...result, wrote: false }
  }

  for (const diff of result.diffs) {
    console.log(diff)
    console.log('')
  }

  if (args.dryRun) {
    console.log(args.check ? 'Check found architecture drift.' : 'Dry run only; files were left unchanged.')
    if (args.check) {
      const err = new Error('Architecture files are out of date.')
      err.code = 'DRIFT'
      throw err
    }
    return { ...result, wrote: false }
  }

  fs.writeFileSync(architecturePath, result.architecture)
  fs.writeFileSync(nodeNotesPath, result.nodeNotes)
  console.log('Updated src/data/architecture.js and src/data/nodeNotes.js.')
  return { ...result, wrote: true }
}

const isDirectRun = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)
if (isDirectRun) {
  run().catch((err) => {
    console.error(err.message || err)
    throw err
  })
}
