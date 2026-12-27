import { useLayoutEffect, useMemo, useRef, useState } from 'react'
import { CATALOG_GROUPS, CATALOG_SCALE } from '../data/catalogLive.js'
import { dDatabasePreview, PLATFORM } from './diagrams/architectureSvg.js'
import { cardLayout } from './diagrams/cardFigures.js'
import { cardOmWalkSvg } from './diagrams/ontologyCards.js'
import { matchesQuery } from './CardSearch.jsx'
import LiamNodePop from './diagrams/LiamNodePop.jsx'

const ERD_DB_TABS = [
  { id: 'ledger', label: 'HOUSEHOLD_LEDGER' },
  { id: 'moonshots', label: 'MOONSHOTS' },
  { id: 'workforce', label: 'AGENTIC_WORKFORCE' },
  { id: 'control', label: 'CONTROL' },
  { id: 'health', label: 'HOUSEHOLD_HEALTH' },
]

const MARKS = {
  glossary: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="6" y="4" width="20" height="24" rx="2" fill="none" stroke="%230f7a4c" stroke-width="2"/><path d="M11 11 H21 M11 16 H21 M11 21 H17" stroke="%230f7a4c" stroke-width="2"/></svg>',
  tags: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><path d="M5 14 L14 5 H27 V18 L18 27 Z" fill="none" stroke="%230f7a4c" stroke-width="2"/><circle cx="22" cy="10" r="2" fill="%230f7a4c"/></svg>',
  pipeline: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="4" y="12" width="8" height="8" rx="2" fill="none" stroke="%230f7a4c" stroke-width="2"/><rect x="20" y="12" width="8" height="8" rx="2" fill="none" stroke="%230f7a4c" stroke-width="2"/><path d="M12 16 H20" stroke="%2398a2b3" stroke-width="2"/></svg>',
  dashboard: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect x="4" y="6" width="24" height="16" rx="2" fill="none" stroke="%230f7a4c" stroke-width="2"/><path d="M10 26 H22 M16 22 V26" stroke="%230f7a4c" stroke-width="2"/></svg>',
  api: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><path d="M12 8 L6 16 L12 24 M20 8 L26 16 L20 24" fill="none" stroke="%230f7a4c" stroke-width="2"/></svg>',
  model: 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><circle cx="16" cy="16" r="4" fill="none" stroke="%230f7a4c" stroke-width="2"/><path d="M16 4 V8 M16 24 V28 M4 16 H8 M24 16 H28 M7 7 L10 10 M22 22 L25 25 M25 7 L22 10 M10 22 L7 25" stroke="%230f7a4c" stroke-width="2"/></svg>',
}

function stop(event) {
  event.preventDefault()
  event.stopPropagation()
}

function iconSrc(logo) {
  if (PLATFORM[logo]?.src) return PLATFORM[logo].src
  return MARKS[logo] || MARKS.pipeline
}

function iconStyle(logo) {
  const plat = PLATFORM[logo]
  if (!plat) return undefined
  return { background: plat.bg, borderColor: plat.stroke }
}

export default function OmConnections({ query = '', expanded = false }) {
  const hostRef = useRef(null)
  const [openId, setOpenId] = useState('household-prod-snowflake')
  const [erdDbId, setErdDbId] = useState(ERD_DB_TABS[0].id)
  const [width, setWidth] = useState(620)
  const [walk, setWalk] = useState('')
  const [erdSvg, setErdSvg] = useState('')

  useLayoutEffect(() => {
    const render = () => {
      const measured = Math.round(hostRef.current?.getBoundingClientRect().width || 0)
      if (measured < 40) return
      setWidth(measured)
      setWalk(cardOmWalkSvg(expanded ? 'open' : 'tile', cardLayout(measured), measured))
    }
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render)
    else render()
    window.addEventListener('resize', render)
    const observer = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(render) : null
    if (observer && hostRef.current) observer.observe(hostRef.current)
    return () => {
      window.removeEventListener('resize', render)
      if (observer) observer.disconnect()
    }
  }, [expanded])

  useLayoutEffect(() => {
    if (width < 40) return
    const innerWidth = Math.max(280, width - 32)
    const build = () => setErdSvg(dDatabasePreview(erdDbId, expanded ? 'omopen' : 'omtile', innerWidth))
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(build)
    else build()
  }, [erdDbId, width, expanded])

  const groups = useMemo(
    () =>
      CATALOG_GROUPS.map((group) => ({
        ...group,
        connections: group.connections.filter((item) =>
          matchesQuery(`${item.name} ${item.serviceType} ${group.label} ${item.assets.join(' ')}`, query),
        ),
      })).filter((group) => group.connections.length),
    [query],
  )
  const flat = groups.flatMap((group) => group.connections)
  const active = flat.find((item) => item.id === openId) || flat[0] || null
  const showErd = active?.id === 'household-prod-snowflake' || active?.id === 'household-snowflake-dev'

  return (
    <LiamNodePop className="bx-omwalk">
      <div ref={hostRef} onClick={(event) => event.stopPropagation()}>
        <p className="bx-om-scale__label">Scope and Scale</p>
        <p className="bx-omwalk__lead">Live catalog counts. These are aggregate totals only.</p>
        <ul className="bx-stats bx-om-scale">
          {CATALOG_SCALE.map((stat) => (
            <li key={stat.label}>
              <strong>{stat.n}</strong>
              <span>{stat.label}</span>
            </li>
          ))}
        </ul>
        {walk ? <div className="bx-svg" dangerouslySetInnerHTML={{ __html: walk }} /> : null}
        <p className="bx-omwalk__lead">Connections follow the OpenMetadata Connections page, grouped by service type. Select a row to read that connection.</p>
        <div className="bx-conn-groups">
          {groups.map((group) => (
            <section key={group.id} className="bx-conn-group">
              <h4>
                {group.label}
                <span>{group.connections.length}</span>
              </h4>
              <div className="bx-conn-list">
                {group.connections.map((item) => {
                  const selected = active?.id === item.id
                  const metric = item.breakdown[0]
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`nd bx-conn-card${selected ? ' is-selected' : ''}`}
                      aria-pressed={selected}
                      data-logo={item.logo}
                      data-note-title={item.name}
                      data-note-text={`${item.serviceType}. ${item.cadence}`}
                      onClick={(event) => {
                        stop(event)
                        setOpenId(item.id)
                      }}
                    >
                      <span className="bx-conn-card__icon" style={iconStyle(item.logo)} aria-hidden="true">
                        <img src={iconSrc(item.logo)} alt="" />
                      </span>
                      <span className="bx-conn-card__copy">
                        <strong>{item.name}</strong>
                        <span>{item.serviceType}</span>
                      </span>
                      {metric ? (
                        <span className="bx-conn-card__meta">
                          <strong>{metric.n}</strong>
                          <span>{metric.label}</span>
                        </span>
                      ) : null}
                    </button>
                  )
                })}
              </div>
            </section>
          ))}
        </div>
        {active ? (
          <div className="bx-conn-detail" aria-live="polite">
            <div className="bx-conn-detail__head">
              <span className="bx-conn-card__icon" style={iconStyle(active.logo)} aria-hidden="true">
                <img src={iconSrc(active.logo)} alt="" />
              </span>
              <div>
                <h5>{active.name}</h5>
                <p>{active.cadence}</p>
              </div>
            </div>
            <ul className="bx-stats">
              {active.breakdown.map((metric) => (
                <li key={metric.label}>
                  <strong>{metric.n}</strong>
                  <span>{metric.label}</span>
                </li>
              ))}
            </ul>
            {showErd ? (
              <div className="bx-om-erd">
                <div className="bx-dbtabs bx-dbtabs--tile bx-om-erd__tabs" role="tablist" aria-label="OpenMetadata database ERD views">
                  {ERD_DB_TABS.map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={erdDbId === tab.id}
                      className={`bx-dbtab${erdDbId === tab.id ? ' is-active' : ''}`}
                      onClick={(event) => {
                        stop(event)
                        setErdDbId(tab.id)
                      }}
                    >
                      <strong>{tab.label}</strong>
                      <span>ERD view</span>
                    </button>
                  ))}
                </div>
                {erdSvg ? <div className="bx-svg bx-om-erd__svg" dangerouslySetInnerHTML={{ __html: erdSvg }} /> : null}
              </div>
            ) : null}
            <ul className="bx-conn-detail__dbs">
              {active.assets.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
            <p>{active.handoff}</p>
            <a className="bx-moretoggle" href={active.href} onClick={(event) => event.stopPropagation()}>
              {active.hrefLabel}
            </a>
          </div>
        ) : (
          <p className="bx-conn-detail">No connection matches that search.</p>
        )}
      </div>
    </LiamNodePop>
  )
}
