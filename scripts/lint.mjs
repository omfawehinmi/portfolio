import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { spawnSync } from 'node:child_process'

const root = path.join(path.dirname(fileURLToPath(import.meta.url)), '..')
const forbidden = ['e', 'x', 'i', 't'].join('')
const roots = [
  'kg-api',
  'src/kg',
  'docs',
  'scripts/lint.mjs',
  'DESIGN.md',
  'kg-explorer.html',
  'vite.config.js',
  'package.json',
  '.github/workflows/test.yml',
]

function walk(target, files = []) {
  const full = path.join(root, target)
  if (!fs.existsSync(full)) return files
  const stat = fs.statSync(full)
  if (stat.isFile()) {
    files.push(full)
    return files
  }
  for (const entry of fs.readdirSync(full, { withFileTypes: true })) {
    if (entry.name === 'node_modules') continue
    const next = path.join(target, entry.name)
    if (entry.isDirectory()) walk(next, files)
    else files.push(path.join(root, next))
  }
  return files
}

const files = roots.flatMap((item) => walk(item)).filter((file) => /\.(js|jsx|mjs|css|html|md|json|yml)$/.test(file))
let failed = false

for (const file of files) {
  const text = fs.readFileSync(file, 'utf8')
  if (text.toLowerCase().includes(forbidden)) {
    console.error(`forbidden token in ${path.relative(root, file)}`)
    failed = true
  }
  if (file.endsWith('.js') || file.endsWith('.mjs')) {
    const check = spawnSync(process.execPath, ['--check', file], { encoding: 'utf8' })
    if (check.status !== 0) {
      console.error(check.stderr || `syntax check failed for ${file}`)
      failed = true
    }
  }
}

if (failed) {
  throw new Error('lint failed')
}
console.log(`lint ok (${files.length} files)`)
