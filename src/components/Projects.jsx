import { useEffect, useRef, useState } from 'react'

import { COPY, DIAG } from '../data/architecture.js'
import ArchitectureDiagram from './diagrams/ArchitectureDiagram.jsx'
import McpMatrix from './McpMatrix.jsx'
import { PLATFORM } from './diagrams/architectureSvg.js'
import Icon from './ui/Icon.jsx'
import SectionHeader from './ui/SectionHeader.jsx'
import CardSearch, { SEARCH_LABELS, matchesQuery } from './CardSearch.jsx'
import GraphRagAzureDiagram from './diagrams/GraphRagAzureDiagram.jsx'
import OmConnections from './OmConnections.jsx'
import KnowledgeGraphCard from './KnowledgeGraphCard.jsx'
import { KG_CLUSTER_MARKS, KG_TONES } from '../data/kgClassMarks.js'

// Card E Transfer Learning stays reserved and is not rendered.
// Locked ontology order (DESIGN.md): OpenMetadata, Knowledge Graph, Azure GraphRAG, Agent Orchestration.
const ONTOLOGY_TILE_IDS = ['openmetadata', 'knowledge', 'graphragazure', 'orchestration']

/** Left jump rail: labeled anchors - names mirror what each block captures. */
const PROJECT_RAIL = [
  { id: 'openmetadata', label: 'OpenMetadata' },
  { id: 'lead', label: 'Data Infrastructure' },
  { id: 'knowledge', label: 'Knowledge Graph' },
  { id: 'graphragazure', label: 'Azure GraphRAG' },
  { id: 'orchestration', label: 'Agent Orchestration' },
  { id: 'pipes', label: 'Feeds → schemas' },
  { id: 'workflow', label: 'CI / CD ship path' },
  { id: 'airflow', label: 'Airflow DAGs' },
  { id: 'dbt', label: 'dbt layers' },
  { id: 'terraform', label: 'Terraform · infra' },
  { id: 'domains', label: 'DBs · tables · models' },
  { id: 'mcp', label: 'MCP · agents · tools' },
  { id: 'grokbot', label: 'Grokbot · per MCP' },
  { id: 'infra', label: 'Security · access' },
  { id: 'security', label: 'Roles · WH · cost' },
]

const KICKERS = {
  mcp: 'Servers · agents · tools',
  workflow: 'CI / CD ship path',
  domains: 'Columns · tables · modeling',
  airflow: 'Scheduler inventory',
  dbt: 'Transform layers · triggers',
  terraform: 'Infrastructure · apply · recovery',
  pipes: 'Source feeds → schemas',
  security: 'Roles · warehouses · cost',
  infra: 'Network · identity · secrets',
  grokbot: 'Agents per MCP server',
  openmetadata: 'Connections · glossary · catalog',
  knowledge: 'Ontology · Neo4j · 30 classes',
  orchestration: 'GitHub · Snowflake · agent runtimes',
  graphragazure: 'S3 · jobs · graph · gateway',
}

const OPEN_ALIASES = {
  lead: 'lead',
  mcp: 'mcp',
  workflow: 'workflow',
  domains: 'domains',
  airflow: 'airflow',
  dbt: 'dbt',
  terraform: 'terraform',
  pipes: 'pipes',
  security: 'security',
  infra: 'infra',
  grokbot: 'grokbot',
  openmetadata: 'openmetadata',
  knowledge: 'knowledge',
  orchestration: 'orchestration',
  stack: 'mcp',
  mychart: 'domains',
}

function resolveOpen(openId) {
  if (!openId) return { kind: null }
  const mapped = OPEN_ALIASES[openId] || openId
  if (mapped === 'lead') return { kind: null }
  const tile = COPY.tiles.find((item) => item.id === mapped)
  if (tile) return { kind: 'tile', tile }
  return { kind: null }
}

function useNarrow() {
  const [narrow, setNarrow] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia('(max-width: 767px)').matches : false,
  )

  useEffect(() => {
    const media = window.matchMedia('(max-width: 767px)')
    const onChange = () => setNarrow(media.matches)
    onChange()
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [])

  return narrow
}

/** Jump rail only when a reserved left column fits without colliding with tiles. */
function useRailVisible() {
  const [visible, setVisible] = useState(() =>
    typeof window !== 'undefined' ? window.matchMedia('(min-width: 1280px)').matches : false,
  )

  useEffect(() => {
    const media = window.matchMedia('(min-width: 1280px)')
    const onChange = () => setVisible(media.matches)
    onChange()
    media.addEventListener('change', onChange)
    return () => media.removeEventListener('change', onChange)
  }, [])

  return visible
}

const COLLAPSE_CHARS = 160

function FoldBody({ project, className = '', lines = 3, expandedExtra = null, more = '', moreId = '', action = null, onOpenChange = null }) {
  const text = project?.outcome || ''
  const extra = expandedExtra || (more ? <p className="project-tile__outcome bx-body">{more}</p> : null)
  const canCollapse = text.length > COLLAPSE_CHARS || Boolean(extra)
  const [open, setOpen] = useState(false)

  return (
    <div className={`project-tile__fold${canCollapse && !open ? ' is-collapsed' : ''}`}>
      <p
        className={`project-tile__outcome bx-body${className ? ` ${className}` : ''}${
          canCollapse && !open ? ' is-clamped' : ''
        }`}
        style={canCollapse && !open ? { WebkitLineClamp: lines } : undefined}
      >
        {text}
      </p>
      {moreId ? (
        <div className="bx-fold-extra" id={moreId} hidden={!open || !extra}>{extra}</div>
      ) : null}
      {canCollapse || action ? (
        <div className="bx-fold-actions">
          {canCollapse ? (
            <button
              type="button"
              className="bx-moretoggle"
              aria-expanded={open}
              aria-controls={moreId || undefined}
              onClick={(event) => {
                event.preventDefault()
                event.stopPropagation()
                setOpen((value) => {
                  const next = !value
                  onOpenChange?.(next)
                  return next
                })
              }}
            >
              {open ? 'Show less' : 'Show more'}
            </button>
          ) : null}
          {action}
        </div>
      ) : null}
    </div>
  )
}

function ExpandToggle({ expanded, onToggle, label, text = null }) {
  return (
    <button
      type="button"
      className={`bx-open${expanded ? ' is-expanded' : ''}${text ? ' bx-open--text' : ''}`}
      aria-expanded={expanded}
      aria-label={`${expanded ? 'Collapse' : 'Expand'} ${label}`}
      onClick={(event) => {
        event.stopPropagation()
        onToggle()
      }}
    >
      <Icon name={expanded ? 'uil-compress-arrows' : 'uil-expand-arrows-alt'} />
      {text ? <span>{expanded ? 'Collapse' : text}</span> : null}
    </button>
  )
}

function BulbIcon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M9 18h6" />
      <path d="M10 22h4" />
      <path d="M12 2a7 7 0 0 0-4 12.7c.6.5 1 1.3 1 2.1V17h6v-.2c0-.8.4-1.6 1-2.1A7 7 0 0 0 12 2z" />
    </svg>
  )
}

function DesignChoices({ title, choices }) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef(null)

  useEffect(() => {
    if (!open) return undefined
    const onDown = (event) => {
      if (!rootRef.current?.contains(event.target)) setOpen(false)
    }
    const onKey = (event) => {
      if (event.key === 'Escape') setOpen(false)
    }
    document.addEventListener('click', onDown, true)
    document.addEventListener('keydown', onKey, true)
    return () => {
      document.removeEventListener('click', onDown, true)
      document.removeEventListener('keydown', onKey, true)
    }
  }, [open])

  if (!choices?.length) return null
  return (
    <div
      className="bx-choices"
      ref={rootRef}
      onClick={(event) => event.stopPropagation()}
      onKeyDown={(event) => event.stopPropagation()}
    >
      {open ? (
        <div className="bx-choices__card" role="region" aria-label={`Design choices: ${title}`}>
          <p className="bx-choices__title">Design choices · {title}</p>
          <ul>
            {choices.map((choice) => (
              <li key={choice.t}>
                <strong>{choice.t}</strong>
                <span>{choice.d}</span>
              </li>
            ))}
          </ul>
          <p className="bx-choices__src">From household-data-architecture design decisions</p>
        </div>
      ) : null}
      <button
        type="button"
        className={`bx-choices__btn${open ? ' is-open' : ''}`}
        aria-expanded={open}
        aria-label={`Design choices for ${title}`}
        onClick={() => setOpen((value) => !value)}
      >
        <BulbIcon />
        <span>Design choices</span>
      </button>
    </div>
  )
}

function tileHandlers(expanded, id, onOpen) {
  if (expanded) return {}
  return {
    onClick: () => onOpen(id),
  }
}

function useProjectRailActive(ids) {
  const [activeId, setActiveId] = useState(ids[0] || null)

  useEffect(() => {
    const nodes = ids
      .map((id) => document.getElementById(`project-${id}`))
      .filter(Boolean)
    if (!nodes.length) return undefined

    const visible = new Map()
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          const key = entry.target.id.replace(/^project-/, '')
          if (entry.isIntersecting) visible.set(key, entry.intersectionRatio)
          else visible.delete(key)
        })
        let best = null
        let bestRatio = -1
        visible.forEach((ratio, key) => {
          if (ratio > bestRatio) {
            best = key
            bestRatio = ratio
          }
        })
        if (best) setActiveId(best)
      },
      { rootMargin: '-35% 0px -45% 0px', threshold: [0, 0.15, 0.35, 0.55, 0.75, 1] },
    )
    nodes.forEach((node) => observer.observe(node))
    return () => observer.disconnect()
  }, [ids])

  return activeId
}

function ProjectsJumpRail({ items, activeId }) {
  return (
    <nav className="bx-rail" aria-label="Projects sections">
      <ol className="bx-rail__list">
        {items.map((item) => (
          <li key={item.id}>
            <a
              href={`#project-${item.id}`}
              className={`bx-rail__link${activeId === item.id ? ' is-active' : ''}`}
              aria-current={activeId === item.id ? 'true' : undefined}
            >
              <span className="bx-rail__dot" aria-hidden="true" />
              <span className="bx-rail__label">{item.label}</span>
            </a>
          </li>
        ))}
      </ol>
    </nav>
  )
}

function LeadTile({ tall }) {
  const L = COPY.lead
  const [query, setQuery] = useState('')
  return (
    <article id="project-lead" className="bx-tile bx-lead bx-tile--hero bx-tile--blue" data-testid="project-tile">
      <div className="bx-head">
        <div>
          <p className="bx-kicker">Warehouse · semantic layer · MCP</p>
          <h3 className="bx-h2">{L.title}</h3>
          {L.subhead ? <p className="bx-subhead">{L.subhead}</p> : null}
        </div>
      </div>
      <CardSearch id="search-lead" label={SEARCH_LABELS.lead} value={query} onChange={setQuery} />
      <div className="bx-leadbody">
        <div className="bx-leadtext">
          <StatStrip stats={L.stats} />
          <FoldBody project={{ outcome: L.intro }} lines={3} moreId="project-lead-more" />
        </div>
        <figure className="bx-fig bx-leadfig">
          <ArchitectureDiagram kind="lead" tall={tall} inst="tile" query={query} />
        </figure>
        <div className="bx-card-links">
          <a className="bx-moretoggle" href="#project-pipes" onClick={(event) => event.stopPropagation()}>
            Open the source feeds &amp; pipelines card ↓
          </a>
          <a className="bx-moretoggle" href="#project-domains" onClick={(event) => event.stopPropagation()}>
            Open the databases card ↓
          </a>
        </div>
      </div>
    </article>
  )
}

function ShipPathChips({ value, onChange, query = '' }) {
  const platforms = DIAG.workflow.platforms.filter((p) => matchesQuery(`${p.label} ${p.path} ${p.summary}`, query))
  return (
    <div className="bx-shipchips" role="tablist" aria-label="Release path by platform">
      {platforms.map((p) => (
        <button
          key={p.id}
          type="button"
          role="tab"
          aria-selected={value === p.id}
          className={`bx-shipchip${value === p.id ? ' is-active' : ''}`}
          onClick={(event) => {
            event.stopPropagation()
            onChange(p.id)
          }}
        >
          {PLATFORM[p.logo] ? <img className="bx-shipchip-logo" src={PLATFORM[p.logo].src} alt="" /> : null}
          {p.label}
        </button>
      ))}
    </div>
  )
}

function TileFigure({ tile, tall, inst, ship, onShip, dbId, big = false, query = '' }) {
  const variant = tile.id === 'workflow' ? ship : tile.id === 'domains' ? dbId : null
  return (
    <figure className={`bx-fig${big ? ' bx-fig-big' : ''}${tile.id === 'domains' ? ' bx-fig--erd' : ''}`}>
      {tile.id === 'workflow' ? <ShipPathChips value={ship} onChange={onShip} query={query} /> : null}
      {tile.id === 'mcp' ? (
        <McpMatrix query={query} />
      ) : (
        <ArchitectureDiagram kind={tile.id} tall={tall} inst={inst} variant={variant} query={query} />
      )}
    </figure>
  )
}

function ArchitectureTile({ tile, onOpen, tall, expanded }) {
  const [ship, setShip] = useState(DIAG.workflow.platforms[0].id)
  const [dbId, setDbId] = useState(tile.databases?.[0]?.id || null)
  const [query, setQuery] = useState('')
  const diagramFirst = tile.id === 'grokbot' || tile.id === 'security' || tile.id === 'infra'
  const isHero = tile.id === 'mcp' || tile.id === 'domains' || tile.id === 'grokbot' || tile.id === 'graphragazure'
  const isBlue = tile.id === 'graphragazure' || tile.id === 'domains'
  const isAzureCard = tile.id === 'graphragazure'
  const [cardFOpen, setCardFOpen] = useState(false)
  const databases = (tile.databases || []).filter((db) =>
    matchesQuery(`${db.name} ${db.status} ${db.oneLine} ${(db.schemas || []).join(' ')} ${(db.objects || []).map((item) => item.name).join(' ')}`, query),
  )
  return (
    <article
      id={`project-${tile.id}`}
      className={`bx-tile bx-t-${tile.id}${isHero ? ' bx-tile--hero' : ''}${isBlue ? ' bx-tile--blue' : ''}${expanded ? ' is-expanded' : ''}`}
      data-testid="project-tile"
      {...(isAzureCard ? {} : tileHandlers(expanded, tile.id, onOpen))}
    >
      <div className="bx-head">
        <div>
          <p className="bx-kicker">{KICKERS[tile.id]}</p>
          <h3 className="bx-h2">{tile.title}</h3>
        </div>
        {isAzureCard ? null : (
          <ExpandToggle
            expanded={expanded}
            label={tile.title}
            onToggle={() => onOpen(expanded ? null : tile.id)}
          />
        )}
      </div>
      {isAzureCard ? null : (
        <CardSearch
          id={`search-${tile.id}`}
          label={SEARCH_LABELS[tile.id] || 'Search this card'}
          value={query}
          onChange={setQuery}
        />
      )}
      {expanded ? (
        <TilePanel tile={tile} tall={tall} ship={ship} onShip={setShip} dbId={dbId} onDb={setDbId} query={query} />
      ) : (
        <>
          {diagramFirst ? (
            <>
              <TileFigure tile={tile} tall={tall} inst="tile" ship={ship} onShip={setShip} dbId={dbId} query={query} />
              {tile.id === 'security' ? <RolesTable collapsed query={query} /> : null}
            </>
          ) : null}
          <FoldBody
            project={{ outcome: tile.lead || tile.body }}
            lines={isHero ? 4 : 3}
            more={tile.lead ? tile.body : ''}
            moreId={`project-${tile.id}-more`}
            onOpenChange={isAzureCard ? setCardFOpen : null}
          />
          {tile.stats ? <StatStrip stats={tile.stats} /> : null}
          {tile.id === 'domains' && databases.length ? (
            <div className="bx-dbtabs bx-dbtabs--tile" role="tablist" aria-label="Snowflake databases">
              {databases.map((db) => {
                const selected = dbId === db.id
                const tone = KG_TONES[db.id]
                const mark = KG_CLUSTER_MARKS[db.id]
                return (
                  <button
                    key={db.id}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    title={`${db.name} · ${db.status}`}
                    className={`bx-dbtab${selected ? ' is-active' : ''}`}
                    style={tone ? { borderLeftColor: tone.border, background: selected ? tone.fill : '#ffffff' } : undefined}
                    onClick={(event) => {
                      event.stopPropagation()
                      setDbId(db.id)
                    }}
                  >
                    <span className="bx-dbtab__label">{db.name}</span>
                    {mark ? (
                      <span className="bx-kg-spoke__badge" style={{ background: mark.bg, borderColor: mark.stroke }} aria-hidden="true">
                        <img className="bx-kg-logo" src={mark.src} alt="" />
                      </span>
                    ) : null}
                  </button>
                )
              })}
            </div>
          ) : null}
          {diagramFirst ? null : isAzureCard ? (
            <GraphRagAzureDiagram large={cardFOpen} />
          ) : tile.id === 'openmetadata' ? (
            <OmConnections query={query} />
          ) : tile.id === 'knowledge' ? (
            <KnowledgeGraphCard query={query} />
          ) : (
            <>
              <TileFigure tile={tile} tall={tall} inst="tile" ship={ship} onShip={setShip} dbId={dbId} query={query} />
              {tile.id === 'orchestration' ? (
                <div className="bx-card-links">
                  <a className="bx-moretoggle" href="#project-mcp" onClick={(event) => event.stopPropagation()}>
                    Open the MCP servers &amp; tools card ↓
                  </a>
                  <a className="bx-moretoggle" href="#project-grokbot" onClick={(event) => event.stopPropagation()}>
                    Open the Grokbot architecture card ↓
                  </a>
                </div>
              ) : null}
            </>
          )}
        </>
      )}
      <DesignChoices title={tile.title} choices={tile.choices} />
    </article>
  )
}

function StatStrip({ stats }) {
  if (!stats?.length) return null
  return (
    <ul className="bx-stats">
      {stats.map((stat) => (
        <li key={stat.label}>
          <strong>{stat.n}</strong>
          <span>{stat.label}</span>
        </li>
      ))}
    </ul>
  )
}

function RolesTable({ collapsed = false, previewGroups = 1, query = '' }) {
  const [open, setOpen] = useState(false)
  const groups = DIAG.security.roles
    .map((group) => ({
      ...group,
      items: group.items.filter(([role, use, wh]) => matchesQuery(`${group.group} ${role} ${use} ${wh}`, query)),
    }))
    .filter((group) => group.items.length)
  const total = groups.reduce((sum, g) => sum + g.items.length, 0)
  const visible = collapsed && !open && !query ? groups.slice(0, previewGroups) : groups
  return (
    <div className="bx-roles">
      <p className="bx-roles__label">All {total} Snowflake roles</p>
      <div className="bx-mcpm-scroll">
        <table className="bx-mcpm-table bx-roles__table">
          <thead>
            <tr>
              <th>Role</th>
              <th>Used for</th>
              <th>Warehouse</th>
            </tr>
          </thead>
          {visible.map((g) => (
            <tbody key={g.group}>
              <tr className="bx-roles__group">
                <td colSpan={3}>{g.group}</td>
              </tr>
              {g.items.map(([role, use, wh]) => (
                <tr key={role}>
                  <td>
                    <code>{role}</code>
                  </td>
                  <td>{use}</td>
                  <td className="bx-roles__wh">{wh}</td>
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>
      {collapsed ? (
        <button
          type="button"
          className="bx-moretoggle"
          aria-expanded={open}
          onClick={(event) => {
            event.preventDefault()
            event.stopPropagation()
            setOpen((value) => !value)
          }}
        >
          {open ? 'Show fewer roles' : `Show all ${total} roles`}
        </button>
      ) : null}
    </div>
  )
}

function RowTable({ rows, collapsed = false, previewCount = 2, query = '' }) {
  const [open, setOpen] = useState(false)
  const filtered = (rows || []).filter((row) => matchesQuery(`${row.name} ${row.role} ${row.schedule || ''} ${row.status || ''}`, query))
  if (!filtered.length) return query ? <p className="bx-card-search__empty">No matching entries.</p> : null
  const canCollapse = collapsed && !query && filtered.length > previewCount
  const visible = canCollapse && !open ? filtered.slice(0, previewCount) : filtered
  return (
    <div className="bx-rows">
      {visible.map((row) => (
        <div className="bx-rowline" key={row.name}>
          <code>{row.name}</code>
          <p>{row.role}</p>
          {row.schedule ? <span className="bx-rowmeta">{row.schedule}</span> : null}
          {row.status ? <span className="bx-rowstatus">{row.status}</span> : null}
        </div>
      ))}
      {canCollapse ? (
        <button
          type="button"
          className="bx-moretoggle"
          aria-expanded={open}
          onClick={(event) => {
            event.preventDefault()
            event.stopPropagation()
            setOpen((value) => !value)
          }}
        >
          {open ? 'Show less' : `Show ${rows.length - previewCount} more`}
        </button>
      ) : null}
    </div>
  )
}

function DomainsPanel({ tile, tall, dbId, setDbId, query = '' }) {
  const databases = (tile.databases || []).filter((db) =>
    matchesQuery(`${db.name} ${db.status} ${db.oneLine} ${(db.schemas || []).join(' ')} ${(db.objects || []).map((item) => `${item.name} ${item.note}`).join(' ')}`, query),
  )
  const active = databases.find((db) => db.id === dbId) || databases[0]
  return (
    <div className="bx-panel-body bx-panel-body--erd">
      <div className="bx-dbtabs" role="tablist" aria-label="Snowflake databases">
        {databases.map((db) => {
          const selected = active?.id === db.id
          const tone = KG_TONES[db.id]
          const mark = KG_CLUSTER_MARKS[db.id]
          return (
            <button
              key={db.id}
              type="button"
              role="tab"
              aria-selected={selected}
              title={`${db.name} · ${db.status}`}
              className={`bx-dbtab${selected ? ' is-active' : ''}`}
              style={tone ? { borderLeftColor: tone.border, background: selected ? tone.fill : '#ffffff' } : undefined}
              onClick={() => setDbId(db.id)}
            >
              <span className="bx-dbtab__label">{db.name}</span>
              {mark ? (
                <span className="bx-kg-spoke__badge" style={{ background: mark.bg, borderColor: mark.stroke }} aria-hidden="true">
                  <img className="bx-kg-logo" src={mark.src} alt="" />
                </span>
              ) : null}
            </button>
          )
        })}
      </div>
      <figure className="bx-fig bx-fig-big bx-fig--erd">
        <ArchitectureDiagram kind="domains" tall={tall} inst="open" dbId={active?.id} query={query} />
      </figure>
    </div>
  )
}

function TilePanel({ tile, tall, ship, onShip, dbId, onDb, query = '' }) {
  if (tile.id === 'domains') return <DomainsPanel tile={tile} tall={tall} dbId={dbId} setDbId={onDb} query={query} />
  if (tile.id === 'openmetadata')
    return (
      <div className="bx-panel-body">
        <p>{tile.body}</p>
        <OmConnections query={query} expanded />
      </div>
    )
  if (tile.id === 'knowledge')
    return (
      <div className="bx-panel-body">
        <p>{tile.body}</p>
        <KnowledgeGraphCard query={query} />
      </div>
    )
  if (tile.id === 'workflow')
    return (
      <div className="bx-panel-body">
        <p>{tile.body}</p>
        <TileFigure tile={tile} tall={tall} inst="open" ship={ship} onShip={onShip} big query={query} />
        <RowTable rows={tile.rows} query={query} />
      </div>
    )
  return (
    <div className="bx-panel-body">
      <TileFigure tile={tile} tall={tall} inst="open" ship={ship} onShip={onShip} big query={query} />
      {tile.id === 'security' ? <RolesTable query={query} /> : null}
      <p>{tile.body}</p>
      <RowTable rows={tile.rows} query={query} />
    </div>
  )
}

const INFRA_TILE_ORDER = ['pipes', 'workflow', 'airflow', 'dbt', 'terraform', 'domains', 'mcp', 'security', 'infra', 'grokbot']

export default function Projects({ openId, onOpen }) {
  const tall = useNarrow()
  const railVisible = useRailVisible()
  const open = resolveOpen(openId)
  const ontologyTiles = ONTOLOGY_TILE_IDS.map((id) => COPY.tiles.find((tile) => tile.id === id)).filter(Boolean)
  const [openMetadataTile, ...otherOntologyTiles] = ontologyTiles
  const restRaw = COPY.tiles.filter((tile) => !ONTOLOGY_TILE_IDS.includes(tile.id))
  const restTiles = [
    ...INFRA_TILE_ORDER.map((id) => restRaw.find((tile) => tile.id === id)).filter(Boolean),
    ...restRaw.filter((tile) => !INFRA_TILE_ORDER.includes(tile.id)),
  ]
  const railItems = PROJECT_RAIL.filter((item) => item.id === 'lead' || COPY.tiles.some((tile) => tile.id === item.id))
  const railIds = railItems.map((item) => item.id)
  const activeRail = useProjectRailActive(railVisible ? railIds : [])
  const expandedId = open.kind === 'tile' ? open.tile.id : null

  useEffect(() => {
    if (!expandedId) return
    const el = document.getElementById(`project-${expandedId}`)
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [expandedId])

  // Pause the shared diagram clock while the tab is hidden.
  useEffect(() => {
    const root = document.getElementById('projects')
    if (!root) return undefined
    const onVisibility = () => root.classList.toggle('is-flow-hidden', document.hidden)
    document.addEventListener('visibilitychange', onVisibility)
    return () => document.removeEventListener('visibilitychange', onVisibility)
  }, [])

  // Escape collapses the in-place expanded tile (tiles no longer open a dialog).
  useEffect(() => {
    if (!expandedId) return undefined
    const onKey = (event) => {
      if (event.key !== 'Escape') return
      if (event.target?.closest?.('.bx-choices')) return
      onOpen(null)
    }
    document.addEventListener('keydown', onKey, true)
    return () => document.removeEventListener('keydown', onKey, true)
  }, [expandedId, onOpen])

  return (
    <section className="projects section" id="projects">
      {/* Rail padding applies only to this shell - title aligns cleanly with the left-aligned intro block. */}
      <div className="bx-with-rail">
        {railVisible ? <ProjectsJumpRail items={railItems} activeId={activeRail} /> : null}

        <div className="container bx">
          <div className="bx-section-head">
            <SectionHeader title={COPY.section.title} subtitle={COPY.section.kicker} />
          </div>
          <p className="bx-intro">{COPY.section.intro}</p>
          <div className="bx-grid">
            <p className="bx-kicker bx-layer">Ontology layer</p>
            {openMetadataTile ? (
              <ArchitectureTile
                key={openMetadataTile.id}
                tile={openMetadataTile}
                onOpen={onOpen}
                tall={tall}
                expanded={expandedId === openMetadataTile.id}
              />
            ) : null}
            <LeadTile tall={tall} />
            {otherOntologyTiles.map((tile) => (
              <ArchitectureTile
                key={tile.id}
                tile={tile}
                onOpen={onOpen}
                tall={tall}
                expanded={expandedId === tile.id && tile.id !== 'graphragazure'}
              />
            ))}
            <div className="bx-layer-head">
              <span className="bx-layer-rule" aria-hidden="true" />
              <h3>Data Infrastructure</h3>
              <p className="bx-layer-copy">
                Workflows, pipelines, and the semantic layer that the ontology sits on. Snowflake holds the warehouse. Cortex Search and MCP stay in the stack.
              </p>
            </div>
            {restTiles.map((tile) => (
              <ArchitectureTile key={tile.id} tile={tile} onOpen={onOpen} tall={tall} expanded={expandedId === tile.id} />
            ))}
          </div>
        </div>
      </div>
    </section>
  )
}
