import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  CLASS_SOURCE_DATABASE,
  ONTOLOGY_CLASSES,
  ONTOLOGY_CLUSTERS,
  ONTOLOGY_COVERAGE_GAPS,
  ONTOLOGY_DATABASE_SHAPE,
  ONTOLOGY_PREDICATES,
  ONTOLOGY_PROJECTION_METRICS,
  PREDICATE_SOURCE_DATABASE,
  SPARQL_SAMPLE_QUERIES,
} from '../data/ontologyLive.js'
import { classRole, classSubtitle, KG_CLASS_MARKS, KG_CLUSTER_MARKS, KG_TONES } from '../data/kgClassMarks.js'
import LiamNodePop from './diagrams/LiamNodePop.jsx'
import { badgeSize, LIAM, PLATFORM } from './diagrams/architectureSvg.js'
import { matchesQuery } from './CardSearch.jsx'

// Six Snowflake spokes: HOUSEHOLD_LEDGER, MOONSHOTS, AGENTIC_WORKFORCE, HOUSEHOLD_HEALTH, CONTROL, AUDIT.
const SPOKES = ONTOLOGY_DATABASE_SHAPE

function spokeShapeLabel(spoke) {
  if (spoke.status === 'planned') return `${spoke.classes} planned / ${spoke.predicates}p`
  if (spoke.predicates > 0) return `${spoke.classes}c / ${spoke.predicates}p`
  return `${spoke.classes}c`
}

const KEY_PREDICATES = new Set(['posted_to', 'has_video', 'authored', 'patient_has_encounter', 'tested_in_pipeline'])

const LABEL_H = 20
const CHANNEL = 24
const ROW_GAP = 26
const GAP_X = 16
const GROUP_GAP = 26
const PILL_H = 20
const PREDICATE = KG_TONES.predicate

function classLabel(id) {
  return ONTOLOGY_CLASSES.find((item) => item.id === id)?.label || id
}

function pillWidth(label) {
  return Math.ceil(label.length * 6.7 + 18)
}

function nodeHeight(nodeW, memberCount, filtered) {
  if (filtered && memberCount === 1) return Math.min(82, Math.max(68, Math.round(nodeW * 0.22)))
  if (nodeW >= 150) return 66
  return 62
}

function layoutGraph(width, clusterId = '') {
  const W = Math.max(280, Math.round(width || 1040))
  const positions = {}
  const groups = []
  let y = 8
  const clusters = clusterId ? ONTOLOGY_CLUSTERS.filter((cluster) => cluster.id === clusterId) : ONTOLOGY_CLUSTERS
  clusters.forEach((cluster) => {
    const members = ONTOLOGY_CLASSES.filter((item) => item.cluster === cluster.id)
    const cols = clusterId && members.length === 1 ? 1 : W < 520 ? 2 : W < 820 ? 3 : 4
    const rawW = Math.floor((W - 48 - GAP_X * (cols - 1)) / cols)
    const nodeW = clusterId && members.length === 1 ? Math.min(rawW, 360) : rawW
    const nodeH = nodeHeight(nodeW, members.length, Boolean(clusterId))
    const rows = Math.ceil(members.length / cols)
    const gh = LABEL_H + CHANNEL + rows * nodeH + Math.max(0, rows - 1) * ROW_GAP + 14
    groups.push({ id: cluster.id, label: cluster.label, x: 8, y, w: W - 16, h: gh, cols })
    members.forEach((item, index) => {
      const col = index % cols
      const row = Math.floor(index / cols)
      const nx = 24 + col * (nodeW + GAP_X)
      const ny = y + LABEL_H + CHANNEL + row * (nodeH + ROW_GAP)
      positions[item.id] = {
        id: item.id,
        cluster: cluster.id,
        col,
        row,
        cols,
        x: nx + nodeW / 2,
        y: ny + nodeH / 2,
        nx,
        ny,
        w: nodeW,
        h: nodeH,
        label: item.label,
      }
    })
    y += gh + GROUP_GAP
  })
  return { W, H: y + 4, positions, groups }
}

function channelAbove(node) {
  return node.row === 0 ? node.ny - CHANNEL / 2 : node.ny - ROW_GAP / 2
}

function gutterX(node, side) {
  return side === 'right' ? node.nx + node.w + GAP_X / 2 : node.nx - GAP_X / 2
}

function routePredicate(pred, positions) {
  const a = positions[pred.from]
  const b = positions[pred.to]
  if (!a || !b) return null

  if (pred.from === pred.to) {
    const top = a.ny
    return {
      d: `M${a.x - 14},${top} C${a.x - 18},${top - 22} ${a.x + 18},${top - 22} ${a.x + 14},${top}`,
      pill: { x: a.x, y: top - 16 },
    }
  }

  if (a.cluster !== b.cluster) {
    const startY = a.ny + a.h
    const endY = b.ny
    const midY = (startY + endY) / 2
    const d =
      Math.abs(a.x - b.x) < 2
        ? `M${a.x},${startY} L${b.x},${endY}`
        : `M${a.x},${startY} L${a.x},${midY} L${b.x},${midY} L${b.x},${endY}`
    return { d, pill: { x: (a.x + b.x) / 2, y: midY } }
  }

  if (a.row === b.row && Math.abs(a.col - b.col) === 1) {
    const fromLeft = a.col < b.col
    const startX = fromLeft ? a.nx + a.w : a.nx
    const endX = fromLeft ? b.nx : b.nx + b.w
    return {
      d: `M${startX},${a.y} L${endX},${b.y}`,
      pill: { x: (startX + endX) / 2, y: channelAbove(a) },
    }
  }

  if (a.row === b.row) {
    const lane = channelAbove(a)
    return {
      d: `M${a.x},${a.ny} L${a.x},${lane} L${b.x},${lane} L${b.x},${b.ny}`,
      pill: { x: (a.x + b.x) / 2, y: lane },
    }
  }

  if (Math.abs(a.row - b.row) === 1) {
    const down = b.row > a.row
    const startY = down ? a.ny + a.h : a.ny
    const endY = down ? b.ny : b.ny + b.h
    const lane = (startY + endY) / 2
    if (a.col === b.col) {
      return {
        d: `M${a.x},${startY} L${b.x},${endY}`,
        pill: { x: a.x, y: lane },
      }
    }
    return {
      d: `M${a.x},${startY} L${a.x},${lane} L${b.x},${lane} L${b.x},${endY}`,
      pill: { x: (a.x + b.x) / 2, y: lane },
    }
  }

  const side = b.col >= a.col && a.col < a.cols - 1 ? 'right' : 'left'
  const gx = gutterX(a, side)
  const startX = side === 'right' ? a.nx + a.w : a.nx
  const down = b.row > a.row
  const lane = down ? b.ny - ROW_GAP / 2 : b.ny + b.h + ROW_GAP / 2
  const endY = down ? b.ny : b.ny + b.h
  return {
    d: `M${startX},${a.y} L${gx},${a.y} L${gx},${lane} L${b.x},${lane} L${b.x},${endY}`,
    pill: { x: (gx + b.x) / 2, y: lane },
  }
}

function ClassBadge({ x, y, w, h, mark }) {
  if (!mark) return null
  const s = badgeSize(w, h)
  const bx = x + w - s / 2 - 4
  const by = y + h - s / 2 - 4
  const icon = s * 0.66
  return (
    <g className="nd-plat" pointerEvents="none" aria-hidden="true">
      <circle cx={bx} cy={by} r={s / 2} fill={mark.bg} stroke={mark.stroke} strokeWidth="0.9" />
      <image href={mark.src} x={bx - icon / 2} y={by - icon / 2} width={icon} height={icon} preserveAspectRatio="xMidYMid meet" />
    </g>
  )
}

function formatSparqlValue(cell) {
  if (!cell || cell.value == null) return ''
  const raw = String(cell.value)
  return raw.replace(/^https?:\/\/ontology\.fawehinmi\.io\//, 'ont:')
}

function SparqlQueryPanel() {
  const defaultEndpoint = ONTOLOGY_PROJECTION_METRICS.oxigraph.defaultEndpoint
  const [endpoint, setEndpoint] = useState(defaultEndpoint)
  const [sampleId, setSampleId] = useState(SPARQL_SAMPLE_QUERIES[0].id)
  const [sparql, setSparql] = useState(SPARQL_SAMPLE_QUERIES[0].sparql)
  const [status, setStatus] = useState('idle') // 'idle' | 'running' | 'live' | 'offline' | 'error'
  const [result, setResult] = useState(null)
  const [message, setMessage] = useState('')

  const activeSample = SPARQL_SAMPLE_QUERIES.find((item) => item.id === sampleId) || SPARQL_SAMPLE_QUERIES[0]

  const selectSample = (sample) => {
    setSampleId(sample.id)
    setSparql(sample.sparql)
    if (status === 'live' || status === 'error') {
      setStatus('idle')
      setResult(null)
      setMessage('')
    }
  }

  const runQuery = async () => {
    const trimmedUrl = endpoint.trim()
    const trimmedQuery = sparql.trim()
    if (!trimmedUrl || !trimmedQuery) return
    setStatus('running')
    setMessage('')
    const controller = typeof AbortController !== 'undefined' ? new AbortController() : null
    const timer = controller ? setTimeout(() => controller.abort(), 6000) : null
    try {
      const response = await fetch(trimmedUrl, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/sparql-query',
          Accept: 'application/sparql-results+json',
        },
        body: trimmedQuery,
        signal: controller?.signal,
      })
      if (!response.ok) {
        const text = await response.text().catch(() => '')
        setStatus('error')
        setResult(null)
        setMessage(`Endpoint returned HTTP ${response.status}${text ? ` · ${text.slice(0, 120)}` : ''}`)
        return
      }
      const data = await response.json()
      if (typeof data.boolean === 'boolean') {
        setResult({ cols: ['result'], rows: [[String(data.boolean)]] })
      } else {
        const cols = data.head?.vars || []
        const bindings = data.results?.bindings || []
        const rows = bindings.slice(0, 25).map((row) => cols.map((col) => formatSparqlValue(row[col])))
        setResult({ cols, rows, total: bindings.length })
      }
      setStatus('live')
    } catch {
      setStatus('offline')
      setResult(null)
      setMessage(
        `Local Oxigraph container not reachable at ${trimmedUrl}. Start the Dockerized Oxigraph SPARQL 1.1 sidecar from household-platform or point the endpoint URL to a running instance.`,
      )
    } finally {
      if (timer) clearTimeout(timer)
    }
  }

  const statusLabel =
    status === 'live'
      ? 'Live Oxigraph'
      : status === 'running'
        ? 'Running…'
        : status === 'offline'
          ? 'Oxigraph offline'
          : status === 'error'
            ? 'Query error'
            : 'Local sidecar'

  return (
    <section
      className="bx-sparql"
      aria-label="SPARQL 1.1 query panel"
      onClick={(event) => event.stopPropagation()}
    >
      <div className="bx-sparql__head">
        <div className="bx-sparql__title">
          <span className="bx-sparql__badge" style={{ background: PLATFORM.oxigraph.bg, borderColor: PLATFORM.oxigraph.stroke }} aria-hidden="true">
            <img className="bx-kg-logo" src={PLATFORM.oxigraph.src} alt="" />
          </span>
          <div>
            <strong>SPARQL 1.1 query panel · Oxigraph sidecar</strong>
            <span>Runs directly against your local Dockerized Oxigraph endpoint with graceful offline fallback.</span>
          </div>
        </div>
        <span className={`bx-sparql__status bx-sparql__status--${status}`}>{statusLabel}</span>
      </div>

      <div className="bx-sparql__controls">
        <label className="bx-sparql__endpoint">
          <span>Endpoint</span>
          <input
            type="url"
            value={endpoint}
            onChange={(event) => setEndpoint(event.target.value)}
            placeholder={defaultEndpoint}
            aria-label="Oxigraph SPARQL 1.1 endpoint URL"
          />
        </label>
        <div className="bx-sparql__samples" role="group" aria-label="Sample SPARQL queries">
          {SPARQL_SAMPLE_QUERIES.map((sample) => (
            <button
              key={sample.id}
              type="button"
              className={`bx-sparql__chip${sampleId === sample.id ? ' is-active' : ''}`}
              onClick={() => selectSample(sample)}
              title={sample.description}
            >
              {sample.label}
            </button>
          ))}
        </div>
      </div>

      <div className="bx-sparql__editor">
        <textarea
          rows={7}
          value={sparql}
          onChange={(event) => setSparql(event.target.value)}
          spellCheck={false}
          aria-label="SPARQL 1.1 query"
        />
        <div className="bx-sparql__actions">
          <span className="bx-sparql__hint">{activeSample.description}</span>
          <button
            type="button"
            className="bx-sparql__run"
            onClick={runQuery}
            disabled={status === 'running'}
          >
            {status === 'running' ? 'Running…' : 'Run SPARQL'}
          </button>
        </div>
      </div>

      {status === 'live' && result ? (
        <div className="bx-sparql__out" aria-live="polite">
          <p className="bx-sparql__meta">
            Returned {result.total ?? result.rows.length} row{(result.total ?? result.rows.length) === 1 ? '' : 's'}
            {result.total > result.rows.length ? ` (showing first ${result.rows.length})` : ''}.
          </p>
          {result.cols.length ? (
            <div className="bx-sparql__tablewrap">
              <table className="bx-sparql__table">
                <thead>
                  <tr>
                    {result.cols.map((col) => (
                      <th key={col}>?{col}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.rows.length ? (
                    result.rows.map((row, idx) => (
                      <tr key={idx}>
                        {row.map((cell, ci) => (
                          <td key={ci}>{cell || '—'}</td>
                        ))}
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={result.cols.length}>0 rows returned.</td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          ) : null}
        </div>
      ) : (
        <div className={`bx-sparql__fallback${status === 'offline' || status === 'error' ? ' is-alert' : ''}`} aria-live="polite">
          <p>
            {message ||
              `Ready for local Oxigraph at ${defaultEndpoint}. When offline on the public site, the preview below shows the expected result shape for "${activeSample.label}".`}
          </p>
          <div className="bx-sparql__tablewrap">
            <table className="bx-sparql__table bx-sparql__table--preview">
              <thead>
                <tr>
                  {activeSample.previewCols.map((col) => (
                    <th key={col}>?{col}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeSample.previewRows.map((row, idx) => (
                  <tr key={idx}>
                    {row.map((cell, ci) => (
                      <td key={ci}>{cell}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  )
}

export default function KnowledgeGraphCard({ query = '' }) {
  const hostRef = useRef(null)
  const [width, setWidth] = useState(1040)
  const [activeId, setActiveId] = useState('')
  const [lockedId, setLockedId] = useState('')
  const [domain, setDomain] = useState(SPOKES[0].cluster)
  useLayoutEffect(() => {
    const host = hostRef.current
    if (!host) return undefined
    const measure = () => setWidth(Math.round(host.getBoundingClientRect().width || 1040))
    measure()
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(measure) : null
    if (observer) observer.observe(host)
    window.addEventListener('resize', measure)
    return () => {
      window.removeEventListener('resize', measure)
      if (observer) observer.disconnect()
    }
  }, [])
  const searching = Boolean(String(query).trim())
  const activeDomain = searching ? '' : domain
  const graph = useMemo(() => layoutGraph(width, activeDomain), [width, activeDomain])
  const routes = useMemo(
    () =>
      ONTOLOGY_PREDICATES.map((pred) => ({
        pred,
        route: routePredicate(pred, graph.positions),
      })).filter((item) => item.route),
    [graph],
  )
  const neighbors = useMemo(() => {
    const set = new Set()
    if (!activeId) return set
    set.add(activeId)
    ONTOLOGY_PREDICATES.forEach((pred) => {
      if (pred.from === activeId || pred.to === activeId) {
        set.add(pred.from)
        set.add(pred.to)
      }
    })
    return set
  }, [activeId])
  const triples = ONTOLOGY_PREDICATES.filter((pred) => pred.from === activeId || pred.to === activeId)
  const matches = useMemo(
    () =>
      new Set(
        ONTOLOGY_CLASSES.filter(
          (item) => (!activeDomain || item.cluster === activeDomain) && matchesQuery(`${item.label} ${item.cluster} ${CLASS_SOURCE_DATABASE[item.id] || ''}`, query),
        ).map((item) => item.id),
      ),
    [query, activeDomain],
  )

  return (
    <LiamNodePop className="bx-kg">
      <div
        ref={hostRef}
        onClick={(event) => event.stopPropagation()}
        onMouseLeave={() => setActiveId(lockedId)}
      >
        <figure className="bx-kg-hub">
          <figcaption>Snowflake hub and dual projection</figcaption>
          <div className="bx-kg-spokes" role="tablist" aria-label="Ontology domains">
            {SPOKES.map((spoke) => {
              const selected = domain === spoke.cluster
              const tone = KG_TONES[spoke.cluster]
              const mark = KG_CLUSTER_MARKS[spoke.cluster]
              return (
                <button
                  key={spoke.name}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  title={`${spoke.name} · ${spokeShapeLabel(spoke)}`}
                  className={selected ? 'is-selected' : domain ? 'is-dim' : ''}
                  style={{ borderLeftColor: tone.border, background: selected ? tone.fill : '#ffffff' }}
                  onClick={(event) => {
                    event.stopPropagation()
                    const next = selected ? '' : spoke.cluster
                    setDomain(next)
                    if (next && lockedId && ONTOLOGY_CLASSES.find((item) => item.id === lockedId)?.cluster !== next) {
                      setLockedId('')
                      setActiveId('')
                    }
                  }}
                >
                  <span className="bx-kg-spoke__label">{spoke.name}</span>
                  <span className="bx-kg-spoke__shape">{spokeShapeLabel(spoke)}</span>
                  <span className="bx-kg-spoke__badge" style={{ background: mark.bg, borderColor: mark.stroke }} aria-hidden="true">
                    <img className="bx-kg-logo" src={mark.src} alt="" />
                  </span>
                </button>
              )
            })}
            <button
              type="button"
              role="tab"
              aria-selected={!domain}
              className={`bx-kg-all${!domain ? ' is-selected' : ''}`}
              onClick={(event) => {
                event.stopPropagation()
                setDomain('')
              }}
            >
              All 6 databases
            </button>
          </div>
          <p className="bx-kg-arrow" aria-hidden="true">↓</p>
          <div
            className="bx-kg-hubcore bx-kg-liamnode nd"
            tabIndex={0}
            role="button"
            data-note-title="CONTROL.ONTOLOGY semantic hub"
            data-note-text="CONTROL.ONTOLOGY in Snowflake holds 30 classes, 23 predicates, 7 bridge keys, and 1 cross-DB bridge predicate (tested_in_pipeline). Live Snowflake views project 2,419,113 nodes and 2,078,468 edges into both Neo4j 5.26 and Oxigraph."
          >
            <span className="bx-kg-liamnode__head">Snowflake · CONTROL.ONTOLOGY</span>
            <span className="bx-kg-liamnode__body">
              <strong>Control ontology schema · 30 classes · 23 predicates · 7 bridge keys</strong>
              <span>6 production databases, 1 cross-DB bridge (tested_in_pipeline), projecting dual targets below.</span>
            </span>
            <span
              className="bx-kg-liamnode__plat"
              style={{ background: PLATFORM.snowflake.bg, borderColor: PLATFORM.snowflake.stroke }}
              aria-hidden="true"
            >
              <img className="bx-kg-logo" src={PLATFORM.snowflake.src} alt="" />
            </span>
          </div>
          <p className="bx-kg-arrow" aria-hidden="true">↓</p>
          <div className="bx-kg-project">
            <div
              className="bx-kg-liamnode nd"
              tabIndex={0}
              role="button"
              data-note-title="Snowflake live projection views"
              data-note-text="V_GRAPH_NODE projects 2,419,113 live nodes and V_GRAPH_EDGE projects 2,078,468 live edges/triples across all populated Snowflake domains."
            >
              <span className="bx-kg-liamnode__head">Snowflake · V_GRAPH_NODE / V_GRAPH_EDGE</span>
              <span className="bx-kg-liamnode__body">
                <strong>2,419,113 nodes · 2,078,468 edges</strong>
                <span>Full live Snowflake projection views feeding both graph engines.</span>
              </span>
              <span
                className="bx-kg-liamnode__plat"
                style={{ background: PLATFORM.snowflake.bg, borderColor: PLATFORM.snowflake.stroke }}
                aria-hidden="true"
              >
                <img className="bx-kg-logo" src={PLATFORM.snowflake.src} alt="" />
              </span>
            </div>
            <div
              className="bx-kg-liamnode nd"
              tabIndex={0}
              role="button"
              data-note-title="Neo4j 5.26 property graph"
              data-note-text="Neo4j 5.26 backs Cypher traversal and GraphRAG. Local Slice 1B sample holds ~89K nodes and ~97K edges, distinct from the full 2.4M-node Snowflake projection."
            >
              <span className="bx-kg-liamnode__head">Neo4j 5.26 · Cypher / GraphRAG</span>
              <span className="bx-kg-liamnode__body">
                <strong>Property graph · Slice 1B sample (~89K / ~97K)</strong>
                <span>Cypher traversal &amp; GraphRAG target (local Slice 1B subset).</span>
              </span>
              <span
                className="bx-kg-liamnode__plat"
                style={{ background: PLATFORM.neo4j.bg, borderColor: PLATFORM.neo4j.stroke }}
                aria-hidden="true"
              >
                <img className="bx-kg-logo" src={PLATFORM.neo4j.src} alt="" />
              </span>
            </div>
            <div
              className="bx-kg-liamnode nd"
              tabIndex={0}
              role="button"
              data-note-title="Oxigraph SPARQL 1.1 sidecar"
              data-note-text="Dockerized Oxigraph RDF triple store being built in household-platform for standards-based SPARQL 1.1 queries over CONTROL.ONTOLOGY triples."
            >
              <span className="bx-kg-liamnode__head">Oxigraph · SPARQL 1.1 sidecar</span>
              <span className="bx-kg-liamnode__body">
                <strong>Dockerized RDF triple store</strong>
                <span>SPARQL 1.1 projection (in progress in household-platform).</span>
              </span>
              <span
                className="bx-kg-liamnode__plat"
                style={{ background: PLATFORM.oxigraph.bg, borderColor: PLATFORM.oxigraph.stroke }}
                aria-hidden="true"
              >
                <img className="bx-kg-logo" src={PLATFORM.oxigraph.src} alt="" />
              </span>
            </div>
          </div>
        </figure>

        <svg className="bx-arch bx-arch--liam bx-kg-graph" viewBox={`0 0 ${graph.W} ${graph.H}`} role="group" aria-label="Ontology class graph with directional predicates">
          <defs>
            <filter id="kgcardsh" x="-50%" y="-50%" width="200%" height="220%">
              <feDropShadow dx="0" dy="1.5" stdDeviation="2" floodColor="#101828" floodOpacity="0.10" />
            </filter>
            <filter id="kgcardshH" x="-50%" y="-50%" width="200%" height="220%">
              <feDropShadow dx="0" dy="3" stdDeviation="3.2" floodColor="#101828" floodOpacity="0.14" />
            </filter>
            <marker id="kg-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M1.5,1.5 L8.5,5 L1.5,8.5 Z" fill={LIAM.conn} />
            </marker>
            <marker id="kg-arrow-hero" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
              <path d="M1.5,1.5 L8.5,5 L1.5,8.5 Z" fill={LIAM.green} />
            </marker>
          </defs>
          {graph.groups.map((group) => {
            const tone = KG_TONES[group.id]
            return (
              <g key={group.id}>
                <rect x={group.x} y={group.y} width={group.w} height={group.h} rx="8" fill="none" stroke={LIAM.border} strokeWidth="1.15" strokeDasharray="3.5 3.5" />
                <text x={group.x + 10} y={group.y + 16} fill={tone.ink} fontSize="12" fontWeight="500" fontFamily="Poppins, sans-serif">
                  {group.label.toUpperCase()}
                </text>
              </g>
            )
          })}
          {routes.map(({ pred, route }) => {
            const lit = activeId && (pred.from === activeId || pred.to === activeId)
            const dim = activeId && !lit
            const bridge = pred.id === 'tested_in_pipeline'
            return (
              <g key={pred.id}>
                <path
                  className="edge"
                  d={route.d}
                  fill="none"
                  stroke={lit || bridge ? LIAM.green : LIAM.conn}
                  strokeWidth={lit ? 2.2 : 1.35}
                  strokeDasharray={bridge ? '5 4' : undefined}
                  markerEnd={lit || bridge ? 'url(#kg-arrow-hero)' : 'url(#kg-arrow)'}
                  opacity={dim ? 0.18 : 1}
                />
                <path
                  className={`edge-flow${dim ? ' is-dim' : ''}`}
                  d={route.d}
                  pathLength="100"
                  fill="none"
                  stroke={LIAM.green}
                  strokeWidth="3"
                  strokeLinecap="round"
                  pointerEvents="none"
                  aria-hidden="true"
                />
              </g>
            )
          })}
          {ONTOLOGY_CLASSES.filter((item) => graph.positions[item.id]).map((item) => {
            const p = graph.positions[item.id]
            const related = activeId ? neighbors.has(item.id) : matches.has(item.id)
            const current = activeId === item.id
            const found = searching && matches.has(item.id)
            const source = CLASS_SOURCE_DATABASE[item.id]
            const tone = KG_TONES[item.cluster]
            const role = classRole(item.id, activeId, neighbors)
            const mark = KG_CLASS_MARKS[item.id]
            const badge = badgeSize(p.w, p.h)
            const selected = current || found || (activeId && related)
            const classPreds = ONTOLOGY_PREDICATES.filter((pr) => pr.from === item.id || pr.to === item.id)
            const predSummary = classPreds.length
              ? `${classPreds[0].label}${classPreds.length > 1 ? ` +${classPreds.length - 1}` : ''}`
              : 'standalone class'
            const rawLine3 = `${classSubtitle(item, role)} · ${predSummary}`
            const maxChars = Math.max(14, Math.floor((p.w - 28 - badge) / 6.1))
            const line3 = rawLine3.length > maxChars ? `${rawLine3.slice(0, maxChars - 1).trimEnd()}…` : rawLine3
            return (
              <g
                key={item.id}
                className="nd bx-kg-svgnode"
                tabIndex={0}
                role="button"
                aria-label={item.label}
                data-cluster={item.cluster}
                data-role={role}
                data-note-title={item.label}
                data-note-text={`Class in the ${source} spoke. Select it to highlight direct edges and neighbors.`}
                onMouseEnter={() => setActiveId(item.id)}
                onFocus={() => setActiveId(item.id)}
                onClick={(event) => {
                  event.stopPropagation()
                  setLockedId(item.id)
                  setActiveId(item.id)
                }}
                onKeyDown={(event) => {
                  if (event.key !== 'Enter' && event.key !== ' ') return
                  setLockedId(item.id)
                  setActiveId(item.id)
                }}
                opacity={related ? 1 : 0.22}
              >
                <g
                  className="nd-face"
                  filter={current ? 'url(#kgcardshH)' : 'url(#kgcardsh)'}
                  fill="#ffffff"
                  stroke={selected ? LIAM.green : LIAM.border}
                  strokeWidth={current || found ? 1.5 : 1}
                >
                  <rect x={p.nx} y={p.ny} width={p.w} height={p.h} rx="8" />
                </g>
                <rect x={p.nx + 1} y={p.ny + 8} width="3" height={p.h - 16} rx="1.5" fill={selected ? LIAM.green : tone.border} />
                <text x={p.nx + 12} y={p.ny + 18} textAnchor="start" fill={LIAM.ink} fontSize="12.5" fontWeight="600" fontFamily="Poppins, sans-serif">
                  {p.label}
                </text>
                <text x={p.nx + 12} y={p.ny + 35} textAnchor="start" fill={tone.ink} fontSize="10.5" fontWeight="500" fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace">
                  {item.id}
                </text>
                <text x={p.nx + 12} y={p.ny + 51} textAnchor="start" fill={role === 'class' ? LIAM.schema : tone.ink} fontSize="11" fontFamily="Poppins, sans-serif">
                  {line3}
                </text>
                <ClassBadge x={p.nx} y={p.ny} w={p.w} h={p.h} mark={mark} />
                <title>{`${item.label}, ${classSubtitle(item, role)}, ${badge}px icon`}</title>
              </g>
            )
          })}
          {routes.map(({ pred, route }) => {
            if (!KEY_PREDICATES.has(pred.id)) return null
            const lit = activeId && (pred.from === activeId || pred.to === activeId)
            const dim = activeId && !lit
            const w = pillWidth(pred.label)
            return (
              <g key={`${pred.id}-pill`} className="bx-kg-pill" data-role="predicate" opacity={dim ? 0.18 : 1}>
                <rect x={route.pill.x - w / 2} y={route.pill.y - PILL_H / 2} width={w} height={PILL_H} rx="10" fill={PREDICATE.fill} stroke={lit ? LIAM.green : PREDICATE.border} />
                <text x={route.pill.x} y={route.pill.y + 4} textAnchor="middle" fill={PREDICATE.ink} fontSize="12" fontFamily="Poppins, sans-serif">
                  {pred.label}
                </text>
              </g>
            )
          })}
        </svg>
        <div className="bx-kg-keys" aria-label="Knowledge graph color key">
          {ONTOLOGY_CLUSTERS.map((cluster) => (
            <span key={cluster.id}>
              <i style={{ background: KG_TONES[cluster.id].header, borderColor: KG_TONES[cluster.id].border }} />
              {KG_TONES[cluster.id].label}
            </span>
          ))}
          <span>
            <i style={{ background: PREDICATE.fill, borderColor: PREDICATE.border }} />
            Predicate
          </span>
        </div>
        <p className="bx-kg-legend">Select any class to inspect its edges. Dashed green marks the cross-database bridge.</p>

        {searching && !matches.size ? (
          <p className="bx-kg-detail" aria-live="polite">No class matches that search.</p>
        ) : activeId ? (
          <div className="bx-kg-detail" aria-live="polite">
            {!triples.length ? (
              <p>{classLabel(activeId)} has no declared predicates · {CLASS_SOURCE_DATABASE[activeId]}</p>
            ) : (
              triples.map((pred) => (
                <p key={pred.id}>
                  {classLabel(pred.from)} {'->'} {pred.label} {'->'} {classLabel(pred.to)} · {PREDICATE_SOURCE_DATABASE[pred.id] || CLASS_SOURCE_DATABASE[pred.from]}
                </p>
              ))
            )}
          </div>
        ) : null}

        <aside className="bx-kg-gaps" aria-label="Ontology coverage gaps">
          <strong>Coverage gaps</strong>
          <ul>
            {ONTOLOGY_COVERAGE_GAPS.map((gap) => (
              <li key={gap}>{gap}</li>
            ))}
          </ul>
        </aside>

        <SparqlQueryPanel />

        <div className="bx-card-links">
          <a className="bx-moretoggle" href="#project-graphragazure" onClick={(event) => event.stopPropagation()}>
            Open the Azure GraphRAG card ↓
          </a>
          <a className="bx-moretoggle" href="#project-domains" onClick={(event) => event.stopPropagation()}>
            Open the databases card ↓
          </a>
        </div>
      </div>
    </LiamNodePop>
  )
}
