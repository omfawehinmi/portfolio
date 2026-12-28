import test from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import { COPY } from '../src/data/architecture.js'
import { ONTOLOGY_CLASSES, ONTOLOGY_PREDICATES, ONTOLOGY_COUNTS } from '../src/data/ontologyLive.js'
import { CATALOG_GROUPS, CATALOG_SCALE } from '../src/data/catalogLive.js'

const LOCKED = ['openmetadata', 'knowledge', 'graphragazure', 'orchestration']
const read = (rel) => fs.readFileSync(new URL(`../${rel}`, import.meta.url), 'utf8')

test('the ontology layer has only the four locked cards, in order', () => {
  assert.deepEqual(COPY.tiles.slice(0, 4).map((tile) => tile.id), LOCKED)
  assert.deepEqual(
    COPY.tiles.slice(0, 4).map((tile) => tile.title),
    ['OpenMetadata & Business Glossary', 'Knowledge Graph', 'Azure GraphRAG', 'Agent Orchestration'],
  )
  const projects = read('src/components/Projects.jsx')
  const order = projects.match(/const ONTOLOGY_TILE_IDS = \[([^\]]*)\]/)[1].match(/[a-z]+/g)
  assert.deepEqual(order, LOCKED)
})

test('Chat UI and local GraphRAG are removed and Transfer Learning stays hidden', () => {
  for (const tile of COPY.tiles) {
    assert.ok(!['chatui', 'graphrag'].includes(tile.id), tile.id)
    assert.doesNotMatch(`${tile.id} ${tile.title}`, /transfer/i)
  }
  for (const rel of ['src/components/Projects.jsx', 'src/components/CardSearch.jsx', 'src/components/diagrams/ArchitectureDiagram.jsx', 'src/components/diagrams/cardFigures.js', 'src/styles/bento.css']) {
    const text = read(rel)
    assert.doesNotMatch(text, /chatui|chat-ui|bx-chat|KgExplorerModal/, rel)
    assert.doesNotMatch(text, /\bgraphrag\b/, rel)
  }
})

test('every React hook used in Projects.jsx is imported', () => {
  const projects = read('src/components/Projects.jsx')
  const imported = projects.match(/import \{([^}]*)\} from 'react'/)[1].split(',').map((name) => name.trim())
  for (const hook of new Set(projects.match(/\buse(?:Effect|LayoutEffect|Ref|State|Memo|Callback|Id|Context|Reducer)\b/g))) {
    assert.ok(imported.includes(hook), `${hook} is not imported`)
  }
})

test('the section intro opens with the ontology layer, and section copy has no colons', () => {
  assert.match(COPY.section.intro, /^This is a comprehensive ontology infrastructure and centralized data repository spanning personal life, finances, and projects/)
  assert.match(COPY.section.intro, /A central repository for your data is crucial to scalability, interoperability, and reproducibility of workspaces across different platforms as AI evolves/)
  assert.doesNotMatch(COPY.section.intro, /:/)
  const projects = read('src/components/Projects.jsx')
  const layerCopy = projects.match(/<p className="bx-layer-copy">([\s\S]*?)<\/p>/)[1]
  assert.doesNotMatch(layerCopy, /:/)
  const css = read('src/styles/bento.css')
  assert.match(css, /\.bx-section-head \{[^}]*margin-inline:\s*0/)
  assert.match(css, /\.bx-intro \{[^}]*max-width:\s*46rem/)
  assert.match(css, /\.bx-intro \{[^}]*margin-inline:\s*0/)
  assert.match(css, /\.bx-intro \{[^}]*text-align:\s*left/)
  assert.match(css, /\.bx-layer-copy \{[^}]*text-align:\s*left/)
  assert.match(read('DESIGN.md'), /left-aligned block with a readable max width/)
})

test('knowledge graph domain pills can filter the class graph', () => {
  const card = read('src/components/KnowledgeGraphCard.jsx')
  assert.match(card, /role="tablist"/)
  assert.match(card, /HOUSEHOLD_LEDGER/)
  assert.match(card, /setDomain/)
  assert.match(card, /onMouseEnter=\{\(\) => setActiveId\(item\.id\)\}/)
})

test('knowledge graph classes carry bottom-right icons and distinct type colors', () => {
  const card = read('src/components/KnowledgeGraphCard.jsx')
  const marks = read('src/data/kgClassMarks.js')
  const design = read('DESIGN.md')
  assert.match(card, /badgeSize/)
  assert.match(card, /nd-plat/)
  assert.match(card, /KG_CLASS_MARKS/)
  assert.match(card, /data-role=\{role\}/)
  assert.match(card, /classSubtitle/)
  assert.match(marks, /Subject/)
  assert.match(marks, /LedgerInstitution/)
  assert.match(marks, /predicate:/)
  assert.match(marks, /KG_TONES/)
  assert.doesNotMatch(card, /DEGREE\[item\.id\]/)
  assert.match(design, /bottom-right icon that scales up when the node has room/)
  assert.match(design, /Predicate pills use a warm sand fill/)
  for (const item of ONTOLOGY_CLASSES) {
    assert.match(marks, new RegExp(`${item.id}:`))
  }
})

test('agent orchestration is a hub and spoke with GitHub and Snowflake together', () => {
  const card = read('src/components/diagrams/orchestrationCard.js')
  const design = read('DESIGN.md')
  assert.match(card, /GitHub and Snowflake hub/)
  assert.match(card, /AGENTS\.md/)
  assert.match(card, /drawSpokes/)
  assert.match(card, /RUNTIMES/)
  assert.doesNotMatch(card, /GitHub side rail/)
  assert.match(design, /top center hub/)
  assert.match(design, /spokes from the hub/)
})

test('diagram connectors share one reduced-motion-safe flow pulse', () => {
  const svg = read('src/components/diagrams/architectureSvg.js')
  const kg = read('src/components/KnowledgeGraphCard.jsx')
  const css = read('src/styles/bento.css')
  const projects = read('src/components/Projects.jsx')
  const design = read('DESIGN.md')
  assert.match(svg, /class="edge-flow"/)
  assert.match(svg, /pathLength="100"/)
  assert.match(svg, /flowPath\(d\)/)
  assert.match(kg, /pathLength="100"/)
  assert.match(css, /@property --bx-flow-offset/)
  assert.match(css, /@keyframes bx-flow-clock/)
  assert.match(css, /stroke-dasharray:\s*18 82/)
  assert.match(css, /stroke-dashoffset:\s*var\(--bx-flow-offset\)/)
  assert.match(design, /travels along each connector path/)
  assert.match(css, /prefers-reduced-motion: reduce[\s\S]*#projects \.edge-flow[\s\S]*display:\s*none/)
  assert.match(projects, /is-flow-hidden/)
  assert.match(design, /every diagram on the page shares one clock/)
  assert.match(design, /prefers-reduced-motion: reduce/)
})

test('diagram node icons sit bottom-right and can scale up when a node has room', () => {
  const svg = read('src/components/diagrams/architectureSvg.js')
  assert.match(svg, /const BADGE=14/)
  assert.match(svg, /const badgeSize=/)
  assert.match(svg, /python:\{bg:/)
  assert.match(svg, /s3:\{bg:/)
  assert.doesNotMatch(svg, /Sit the badge in the header bar/)
  assert.match(svg, /g \+= platformBadge\(x, y, w, h, o\.platform\)/)
  const flow = read('src/components/diagrams/GraphRagAzureDiagram.jsx')
  assert.match(flow, /platform: 's3'/)
  assert.match(flow, /platform: 'python'/)
  assert.match(flow, /platform: step\.platform/)
  assert.match(flow, /href="#project-lead"/)
  assert.match(flow, /bx-azure-infra-bar/)
  assert.match(flow, /The warehouse, pipelines, and semantic layer sit underneath this Azure GraphRAG path/)
  assert.match(flow, /Open the Household Data Infrastructure card ↓/)
  assert.doesNotMatch(flow, /<figcaption>Architecture<\/figcaption>/)
  assert.doesNotMatch(flow, /snowflake-underlay/)
  assert.doesNotMatch(flow, /Household data architecture underneath/)
  assert.match(flow, /Neo4j hybrid/)
  assert.match(flow, /\['Neo4j hybrid', 'search'\]/)
  assert.match(flow, /vector \+ full-text/)
  assert.match(flow, /platform: 'neo4j'/)
  assert.doesNotMatch(flow, /Cortex Search/)
  assert.doesNotMatch(flow, /links node id/)
  const azureCopy = COPY.tiles.find((tile) => tile.id === 'graphragazure')
  assert.doesNotMatch(`${azureCopy.lead} ${azureCopy.body}`, /Cortex Search/)
  assert.match(azureCopy.body, /vector and full-text search fused by RRF/)
  assert.match(azureCopy.body, /1 to 3 hop Cypher traversal/)
  assert.match(azureCopy.body, /BGE re-ranker sidecar/)
  assert.doesNotMatch(azureCopy.body, /Snowflake remains/)
  assert.doesNotMatch(flow, /sit underneath this Azure GraphRAG path:/)
  const design = read('DESIGN.md')
  assert.match(design, /bottom-right corner/)
  assert.match(design, /never sit in the header or at the top/)
  assert.match(design, /Bottom-right is the default standard on every diagram card/)
  assert.match(design, /When a node has room, the badge can scale up/)
})

test('ontology classes and predicates are complete', () => {
  const ids = new Set(ONTOLOGY_CLASSES.map((item) => item.id))
  assert.equal(ids.size, ONTOLOGY_COUNTS.classes)
  assert.equal(ONTOLOGY_PREDICATES.length, ONTOLOGY_COUNTS.predicates)
  for (const edge of ONTOLOGY_PREDICATES) {
    assert.ok(ids.has(edge.from), `missing source: ${edge.id}`)
    assert.ok(ids.has(edge.to), `missing destination: ${edge.id}`)
  }
})

test('catalog connections carry a breakdown and a handoff', () => {
  assert.ok(CATALOG_SCALE.length > 0)
  const connections = CATALOG_GROUPS.flatMap((group) => group.connections)
  assert.equal(new Set(connections.map((item) => item.id)).size, connections.length)
  for (const item of connections) {
    assert.ok(item.breakdown.length && item.handoff && item.logo, item.id)
  }
  const names = connections.map((item) => item.name)
  for (const name of [
    'Household Prod Snowflake',
    'Household Dev Snowflake',
    'Household Local Neo4j',
    'Household Platform Airflow',
    'Household Local Ontology Runtime',
    'Portfolio',
    'Knowledge Graph Explorer',
    'Client Portal Dashboard',
    'Client Financial Dashboard',
    'Power BI HR',
    'Household Website S3',
    'Household Prod Snowflake MCP',
    'Household Local kg-api',
    'Household Local Azure Option A',
    'Household Local Snowflake MCP',
    'Household Local Transfer Learning',
    'OpenMetadata Service',
  ]) {
    assert.ok(names.includes(name), name)
  }
  const dashboards = CATALOG_GROUPS.find((group) => group.id === 'dashboards')?.connections || []
  assert.equal(dashboards.length, 5)
  for (const item of dashboards) {
    assert.doesNotMatch(item.name, /household\s+local/i, item.name)
    assert.doesNotMatch(item.name, /\b\d{4}\b/, item.name)
  }
  assert.equal(dashboards.find((item) => item.id === 'powerbi-hr-local')?.logo, 'powerbi')
  for (const id of ['portfolio-5180', 'kg-explorer-5173', 'myorglab-5190', 'sof-3002']) {
    assert.equal(dashboards.find((item) => item.id === id)?.logo, 'webpage', id)
  }
  assert.equal(CATALOG_SCALE.find((stat) => stat.label === 'connected services')?.n, '17')
  assert.deepEqual(
    CATALOG_GROUPS.map((group) => group.id),
    ['databases', 'pipelines', 'dashboards', 'storage', 'apis', 'models', 'metadata', 'governance'],
  )
  const liveServices = CATALOG_GROUPS.filter((group) => group.id !== 'governance').flatMap((group) => group.connections)
  assert.equal(liveServices.length, 17)
})

test('layout combines full-width ontology/ERD cards with cohesive bento rows below source feeds and MCP', () => {
  const projects = read('src/components/Projects.jsx')
  const css = read('src/styles/bento.css')
  const diagram = read('src/components/diagrams/ArchitectureDiagram.jsx')
  assert.match(projects, /openMetadataTile[\s\S]*<LeadTile/)
  assert.match(projects, /isBlue = tile\.id === 'graphragazure' \|\| tile\.id === 'domains'/)
  assert.match(css, /\.bx-grid \{[^}]*align-items:\s*start/)
  assert.doesNotMatch(css, /\.bx-grid > \.bx-tile \{\s*height:\s*100%/)
  assert.match(css, /\.bx-lead \{[^}]*grid-column:\s*1 \/ -1;/)
  assert.match(css, /\.bx-t-openmetadata,[\s\S]*\.bx-t-dbt,[\s\S]*\.bx-t-terraform,[\s\S]*\.bx-t-mcp \{\s*grid-column:\s*1 \/ -1;/)
  assert.match(css, /\.bx-t-pipes,\s*\.bx-t-workflow \{\s*grid-column:\s*span 6;/)
  assert.match(css, /\.bx-t-security,\s*\.bx-t-infra,\s*\.bx-t-grokbot \{\s*grid-column:\s*span 6;/)
  assert.match(css, /\.bx-grid > \.bx-t-security:not\(\.is-expanded\) \{\s*grid-row:\s*span 2;/)
  assert.match(diagram, /domains:\s*\(_tall,\s*inst,\s*dbId\)\s*=>\s*dDatabase\(DIAG,\s*dbId \|\| 'ledger',\s*inst\)/)
})

test('OpenMetadata and Knowledge Graph default-select the first database and align with Snowflake nodes', () => {
  const om = read('src/components/OmConnections.jsx')
  const kg = read('src/components/KnowledgeGraphCard.jsx')
  const svg = read('src/components/diagrams/architectureSvg.js')
  const az = read('src/components/diagrams/GraphRagAzureDiagram.jsx')
  assert.match(svg, /powerbi:\{bg:/)
  assert.match(svg, /webpage:\{bg:/)
  assert.match(svg, /const W=680,H=376/)
  assert.match(om, /useState\('household-prod-snowflake'\)/)
  assert.doesNotMatch(om, /dDatabasePreview/)
  assert.match(kg, /useState\(SPOKES\[0\]\.cluster\)/)
  assert.match(kg, /bx-kg-liamnode/)
  assert.match(kg, /M1\.5,1\.5 L8\.5,5 L1\.5,8\.5 Z/)
  assert.match(az, /bx-azure-infra-bar__plat/)
  assert.match(az, /header: 'AWS S3'/)
  assert.match(az, /header: 'Neo4j · Azure'/)
})

test('Knowledge Graph includes live Snowflake projection totals, coverage gaps, dual projection, and SPARQL 1.1 panel', () => {
  const kg = read('src/components/KnowledgeGraphCard.jsx')
  const live = read('src/data/ontologyLive.js')
  const svg = read('src/components/diagrams/architectureSvg.js')
  const kgTile = COPY.tiles.find((tile) => tile.id === 'knowledge')
  assert.match(live, /2,419,113/)
  assert.match(live, /2,078,468/)
  assert.match(live, /V_GRAPH_NODE/)
  assert.match(live, /V_GRAPH_EDGE/)
  assert.match(live, /~89K/)
  assert.match(live, /~97K/)
  assert.match(live, /dbt health_build/)
  assert.match(live, /LedgerEmail/)
  assert.match(live, /http:\/\/localhost:7878\/query/)
  assert.match(svg, /oxigraph:\{bg:/)
  assert.match(kg, /SparqlQueryPanel/)
  assert.match(kg, /application\/sparql-query/)
  assert.match(kg, /Oxigraph · SPARQL 1\.1 sidecar/)
  assert.match(kg, /Neo4j 5\.26 · Cypher \/ GraphRAG/)
  assert.match(kg, /bx-kg-gaps/)
  assert.match(`${kgTile.lead} ${kgTile.body}`, /2,419,113/)
  assert.match(`${kgTile.lead} ${kgTile.body}`, /2,078,468/)
  assert.match(`${kgTile.lead} ${kgTile.body}`, /tested_in_pipeline/)
  assert.doesNotMatch(kg, /\/Users\/|C:\\\\|\/home\//)
  assert.doesNotMatch(live, /\/Users\/|C:\\\\|\/home\//)
})

test('PDF links open in an in-browser PDF viewer modal with Download, New tab, and mobile fallback', () => {
  const app = read('src/App.jsx')
  const modal = read('src/components/PdfViewerModal.jsx')
  const home = read('src/components/Home.jsx')
  const about = read('src/components/About.jsx')
  assert.match(app, /PdfViewerModal/)
  assert.match(app, /\\\.pdf/)
  assert.match(modal, /<dialog/)
  assert.match(modal, /showModal/)
  assert.match(modal, /download=\{filename\}/)
  assert.match(modal, /target="_blank"/)
  assert.match(modal, /pdf-modal__mobile-bar/)
  assert.match(modal, /<iframe/)
  assert.doesNotMatch(home, /download=""/)
  assert.doesNotMatch(about, /download=""/)
})

test('Azure GraphRAG card includes public-safe Design choices covering scale-to-zero, CPU BGE, APIM, S3 guardrails, and Entra ID', () => {
  const azureTile = COPY.tiles.find((tile) => tile.id === 'graphragazure')
  assert.ok(Array.isArray(azureTile.choices) && azureTile.choices.length === 5)
  const joined = azureTile.choices.map((c) => `${c.t} ${c.d}`).join(' ')
  assert.match(joined, /minReplicas = 0/)
  assert.match(joined, /60s idle cooldown/)
  assert.match(joined, /BGE/)
  assert.match(joined, /GPT-4\.1/)
  assert.match(joined, /GPT-4\.1-mini/)
  assert.match(joined, /\$10\/mo/)
  assert.match(joined, /Microsoft Entra ID/)
  assert.match(joined, /East US/)
  assert.doesNotMatch(joined, /\/Users\/|C:\\\\|\/home\/|@/)
})
