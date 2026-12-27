import { useLayoutEffect, useMemo, useState } from 'react'
import { CATALOG_CONNECTIONS } from '../data/ontologyLive.js'
import { PLATFORM } from './diagrams/architectureSvg.js'
import { cardLayout } from './diagrams/cardFigures.js'
import { cardOmWalkSvg } from './diagrams/ontologyCards.js'
import { matchesQuery } from './CardSearch.jsx'

function stop(event) {
  event.preventDefault()
  event.stopPropagation()
}

export default function OmConnections({ query = '' }) {
  const [openId, setOpenId] = useState(CATALOG_CONNECTIONS[0].id)
  const [walk, setWalk] = useState('')
  useLayoutEffect(() => {
    const render = () => setWalk(cardOmWalkSvg('tile', cardLayout()))
    if (document.fonts && document.fonts.ready) document.fonts.ready.then(render)
    else render()
    window.addEventListener('resize', render)
    return () => window.removeEventListener('resize', render)
  }, [])
  const connections = useMemo(
    () =>
      CATALOG_CONNECTIONS.filter((item) =>
        matchesQuery(`${item.name} ${item.serviceType} ${item.category} ${item.summary} ${item.databases.join(' ')}`, query),
      ),
    [query],
  )
  const active = connections.find((item) => item.id === openId) || connections[0] || null

  return (
    <div className="bx-omwalk">
      {walk ? <div className="bx-svg-wrap" dangerouslySetInnerHTML={{ __html: walk }} /> : null}
      <p className="bx-omwalk__lead">Connections follow the OpenMetadata Connections page: one card per catalog service. Select a card to read that connection’s aggregate metrics.</p>
      <div className="bx-conn-grid" role="list">
        {connections.map((item) => {
          const selected = active?.id === item.id
          const logo = PLATFORM[item.logo]
          return (
            <button
              key={item.id}
              type="button"
              role="listitem"
              className={`bx-conn-card${selected ? ' is-selected' : ''}`}
              aria-pressed={selected}
              onClick={(event) => {
                stop(event)
                setOpenId(item.id)
              }}
            >
              <span className="bx-conn-card__icon" aria-hidden="true">
                {logo ? <img src={logo.src} alt="" /> : null}
              </span>
              <span className="bx-conn-card__copy">
                <strong>{item.name}</strong>
                <span>{item.serviceType}</span>
                <span>{item.category}</span>
              </span>
            </button>
          )
        })}
      </div>
      {active ? (
        <div className="bx-conn-detail" aria-live="polite">
          <h5>{active.name}</h5>
          <p>{active.walk}</p>
          <ul className="bx-stats">
            {active.metrics.map((metric) => (
              <li key={metric.label}>
                <strong>{metric.n}</strong>
                <span>{metric.label}</span>
              </li>
            ))}
          </ul>
          {active.databases.length ? (
            <p className="bx-conn-detail__dbs">{active.databases.join(' · ')}</p>
          ) : null}
          <a
            className="bx-moretoggle"
            href={active.href}
            onClick={(event) => event.stopPropagation()}
          >
            {active.hrefLabel}
          </a>
        </div>
      ) : (
        <p className="bx-conn-detail">No connection matches that search.</p>
      )}
    </div>
  )
}
