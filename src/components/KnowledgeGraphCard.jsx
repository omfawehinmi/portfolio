import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  CLASS_SOURCE_DATABASE,
  ONTOLOGY_CLASSES,
  ONTOLOGY_CLUSTERS,
  ONTOLOGY_PREDICATES,
  PREDICATE_SOURCE_DATABASE,
} from '../data/ontologyLive.js'
import LiamNodePop from './diagrams/LiamNodePop.jsx'
import { LIAM, PLATFORM } from './diagrams/architectureSvg.js'
import { matchesQuery } from './CardSearch.jsx'

const SPOKES = [
  { name: 'HOUSEHOLD_LEDGER', cluster: 'ledger' },
  { name: 'MOONSHOTS', cluster: 'moonshots' },
  { name: 'AGENTIC_WORKFORCE', cluster: 'workforce' },
  { name: 'CONTROL', cluster: 'control' },
  { name: 'HOUSEHOLD_HEALTH', cluster: 'health' },
  { name: 'AUDIT', cluster: 'audit' },
]

const KEY_PREDICATES = new Set(['posted_to', 'has_video', 'authored', 'patient_has_encounter', 'tested_in_pipeline'])

const LABEL_H = 22
const CHANNEL = 28
const NODE_H = 46
const ROW_GAP = 34
const GAP_X = 18
const GROUP_GAP = 30
const PILL_H = 20

const DEGREE = {}
ONTOLOGY_PREDICATES.forEach((pred) => {
  new Set([pred.from, pred.to]).forEach((id) => {
    DEGREE[id] = (DEGREE[id] || 0) + 1
  })
})

function classLabel(id) {
  return ONTOLOGY_CLASSES.find((item) => item.id === id)?.label || id
}

function pillWidth(label) {
  return Math.ceil(label.length * 6.7 + 18)
}

function layoutGraph(width, clusterId = '') {
  const W = Math.max(280, Math.round(width || 1040))
  const positions = {}
  const groups = []
  let y = 8
  const clusters = clusterId ? ONTOLOGY_CLUSTERS.filter((cluster) => cluster.id === clusterId) : ONTOLOGY_CLUSTERS
  clusters.forEach((cluster) => {
    const members = ONTOLOGY_CLASSES.filter((item) => item.cluster === cluster.id)
    const cols = W < 520 ? 2 : W < 820 ? 3 : 4
    const nodeW = Math.floor((W - 48 - GAP_X * (cols - 1)) / cols)
    const rows = Math.ceil(members.length / cols)
    const gh = LABEL_H + CHANNEL + rows * NODE_H + Math.max(0, rows - 1) * ROW_GAP + 14
    groups.push({ id: cluster.id, label: cluster.label, x: 8, y, w: W - 16, h: gh, cols })
    members.forEach((item, index) => {
      const col = index % cols
      const row = Math.floor(index / cols)
      const nx = 24 + col * (nodeW + GAP_X)
      const ny = y + LABEL_H + CHANNEL + row * (NODE_H + ROW_GAP)
      positions[item.id] = {
        id: item.id,
        cluster: cluster.id,
        col,
        row,
        cols,
        x: nx + nodeW / 2,
        y: ny + NODE_H / 2,
        nx,
        ny,
        w: nodeW,
        h: NODE_H,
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

export default function KnowledgeGraphCard({ query = '' }) {
  const hostRef = useRef(null)
  const [width, setWidth] = useState(1040)
  const [activeId, setActiveId] = useState('')
  const [lockedId, setLockedId] = useState('')
  const [domain, setDomain] = useState('')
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
  const graph = useMemo(() => layoutGraph(width, domain), [width, domain])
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
  const searching = Boolean(String(query).trim())
  const matches = useMemo(
    () =>
      new Set(
        ONTOLOGY_CLASSES.filter(
          (item) => (!domain || item.cluster === domain) && matchesQuery(`${item.label} ${item.cluster} ${CLASS_SOURCE_DATABASE[item.id] || ''}`, query),
        ).map((item) => item.id),
      ),
    [query, domain],
  )

  return (
    <LiamNodePop className="bx-kg">
      <div
        ref={hostRef}
        onClick={(event) => event.stopPropagation()}
        onMouseLeave={() => setActiveId(lockedId)}
      >
        <figure className="bx-kg-hub">
          <figcaption>Hub and spoke</figcaption>
          <div className="bx-kg-spokes" role="tablist" aria-label="Ontology domains">
            {SPOKES.map((spoke) => {
              const selected = domain === spoke.cluster
              return (
                <button
                  key={spoke.name}
                  type="button"
                  role="tab"
                  aria-selected={selected}
                  className={selected ? 'is-selected' : domain ? 'is-dim' : ''}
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
                  {spoke.name}
                </button>
              )
            })}
          </div>
          <p className="bx-kg-arrow" aria-hidden="true">↓</p>
          <p className="bx-kg-hubcore nd" tabIndex={0} role="button" data-note-title="Control ontology schema" data-note-text="The Control ontology schema is the semantic hub. It holds the class list, the predicate list, the source objects, and the bridge keys.">
            <img className="bx-kg-logo" src={PLATFORM.snowflake.src} alt="" />
            Control ontology schema
          </p>
          <p className="bx-kg-hubnote">Class list, predicate list, source objects, and bridge keys. Each database keeps its own domain tables.</p>
          <p className="bx-kg-arrow" aria-hidden="true">↓</p>
          <div className="bx-kg-project">
            <span><img className="bx-kg-logo" src={PLATFORM.snowflake.src} alt="" />Graph node and edge views</span>
            <span><img className="bx-kg-logo" src={PLATFORM.snowflake.src} alt="" />Neo4j node and edge views</span>
            <span><img className="bx-kg-logo" src={PLATFORM.neo4j.src} alt="" />Local Neo4j, 30 classes and 23 predicates</span>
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
            <marker id="kg-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M1 1 L9 5 L1 9" fill="none" stroke={LIAM.conn} strokeWidth="1.6" />
            </marker>
            <marker id="kg-arrow-hero" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M1 1 L9 5 L1 9" fill="none" stroke={LIAM.green} strokeWidth="1.6" />
            </marker>
          </defs>
          {graph.groups.map((group) => (
            <g key={group.id}>
              <rect x={group.x} y={group.y} width={group.w} height={group.h} rx="8" fill="none" stroke={LIAM.border} strokeDasharray="3.5 3.5" />
              <text x={group.x + 10} y={group.y + 16} fill={LIAM.ink} fontSize="12" fontFamily="Poppins, sans-serif">
                {group.label.toUpperCase()}
              </text>
            </g>
          ))}
          {routes.map(({ pred, route }) => {
            const lit = activeId && (pred.from === activeId || pred.to === activeId)
            const dim = activeId && !lit
            const bridge = pred.id === 'tested_in_pipeline'
            return (
              <path
                key={pred.id}
                className="edge"
                d={route.d}
                fill="none"
                stroke={lit || bridge ? LIAM.green : LIAM.conn}
                strokeWidth={lit ? 2.4 : 1.4}
                strokeDasharray={bridge ? '5 4' : undefined}
                markerEnd={lit || bridge ? 'url(#kg-arrow-hero)' : 'url(#kg-arrow)'}
                opacity={dim ? 0.18 : 1}
              />
            )
          })}
          {ONTOLOGY_CLASSES.filter((item) => graph.positions[item.id]).map((item) => {
            const p = graph.positions[item.id]
            const related = activeId ? neighbors.has(item.id) : matches.has(item.id)
            const current = activeId === item.id
            const found = searching && matches.has(item.id)
            const source = CLASS_SOURCE_DATABASE[item.id]
            return (
              <g
                key={item.id}
                className="nd bx-kg-svgnode"
                tabIndex={0}
                role="button"
                aria-label={item.label}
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
                  stroke={current || found || (activeId && related) ? LIAM.green : LIAM.border}
                  strokeWidth={current || found ? 1.5 : 1}
                >
                  <rect x={p.nx} y={p.ny} width={p.w} height={p.h} rx="8" />
                </g>
                <path
                  d={`M${p.nx + 1},${p.ny + 23} V${p.ny + 9} Q${p.nx + 1},${p.ny + 1} ${p.nx + 9},${p.ny + 1} H${p.nx + p.w - 9} Q${p.nx + p.w - 1},${p.ny + 1} ${p.nx + p.w - 1},${p.ny + 9} V${p.ny + 23} Z`}
                  fill={LIAM.header}
                />
                <text x={p.x} y={p.ny + 16} textAnchor="middle" fill={LIAM.ink} fontSize="12" fontWeight="600" fontFamily="Poppins, sans-serif">
                  {p.label}
                </text>
                <text x={p.x} y={p.ny + 39} textAnchor="middle" fill={LIAM.schema} fontSize="12" fontFamily="Poppins, sans-serif">
                  {DEGREE[item.id] || 0} {DEGREE[item.id] === 1 ? 'predicate' : 'predicates'}
                </text>
              </g>
            )
          })}
          {routes.map(({ pred, route }) => {
            if (!KEY_PREDICATES.has(pred.id)) return null
            const lit = activeId && (pred.from === activeId || pred.to === activeId)
            const dim = activeId && !lit
            const w = pillWidth(pred.label)
            return (
              <g key={`${pred.id}-pill`} className="bx-kg-pill" opacity={dim ? 0.18 : 1}>
                <rect x={route.pill.x - w / 2} y={route.pill.y - PILL_H / 2} width={w} height={PILL_H} rx="10" fill="#ffffff" stroke={lit ? LIAM.green : LIAM.border} />
                <text x={route.pill.x} y={route.pill.y + 4} textAnchor="middle" fill={LIAM.ink} fontSize="12" fontFamily="Poppins, sans-serif">
                  {pred.label}
                </text>
              </g>
            )
          })}
        </svg>
        <p className="bx-kg-legend">Arrows follow each predicate. Dashed green marks the cross-database bridge from a control test result to an audit pipeline event. Key edges carry a short predicate label.</p>

        <div className="bx-kg-detail" aria-live="polite">
          {searching && !matches.size ? (
            <p>No class matches that search.</p>
          ) : activeId && !triples.length ? (
            <p>{classLabel(activeId)} has no declared predicates. Source database: {CLASS_SOURCE_DATABASE[activeId]}.</p>
          ) : activeId ? (
            triples.map((pred) => (
              <p key={pred.id}>
                {classLabel(pred.from)} {'->'} {pred.label} {'->'} {classLabel(pred.to)}. Source database: {PREDICATE_SOURCE_DATABASE[pred.id] || CLASS_SOURCE_DATABASE[pred.from]}.
              </p>
            ))
          ) : (
            <p>Select a class to highlight its direct edges and neighbors.</p>
          )}
        </div>
      </div>
    </LiamNodePop>
  )
}
