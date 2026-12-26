import { useEffect, useMemo, useRef, useState } from 'react'
import {
  expandGraph,
  loadEval,
  loadGlossary,
  loadProviders,
  probeApi,
  runGraphRag,
  searchGraph,
} from './api.js'
import {
  SYNTHETIC_GLOSSARY,
  SYNTHETIC_NOTICE,
  evalExample,
  expandDemo,
  searchDemo,
} from './syntheticDemo.js'
import DetailDrawer from './DetailDrawer.jsx'
import { cardFromPayload, formatMetric, metricLabel } from './evalCard.js'
import { formatDelta, formatRate } from './evalDashboard.js'
import evalDashboardExample from '../../kg-api/fixtures/eval-dashboard.example.json'
import ForceGraph, { lineageRows } from './ForceGraph.jsx'
import KgChatView from './KgChatView.jsx'
import { syntheticTraceResult } from './syntheticTrace.js'
import {
  LIVE_DOMAINS,
  PUBLIC_DOMAINS,
  classLabel,
  displayGlossaryText,
  domainLabel,
  predicateLabel,
  sourceLabel,
  stepLabel,
} from './labels.js'

// Public PR stays on the synthetic explorer even if a local shell still has the real-preview flag.
const REAL = false
const DEFAULT_PROVIDERS = {
  grok: { id: 'grok', label: 'Grok (xAI API)', showcaseOnly: true, available: false },
  openai: { id: 'openai', label: 'OpenAI API', showcaseOnly: true, available: false },
  qwen: { id: 'qwen', label: 'Local Qwen', showcaseOnly: false, available: true },
}
const RAIL = [
  { id: 'explore', label: 'Explore' },
  { id: 'lineage', label: 'Lineage' },
  { id: 'glossary', label: 'Glossary' },
  { id: 'graphrag', label: 'GraphRAG' },
  { id: 'eval', label: 'Eval' },
  { id: 'settings', label: 'Settings' },
]
const TABS = ['Overview', 'Schema', 'Lineage', 'Glossary', 'Relationships']
const STEPS = ['retrieved_subgraph', 'generated_cypher', 'result_rows', 'llm_answer']

function EvalMatrix({ title, card }) {
  if (!card) return null
  return (
    <article className="kg-card">
      <h2>{title}</h2>
      <p className="kg-muted">Gold set {card.gold_set_version || 'n/a'} · {card.models.length} models · {card.tasks.length} tasks</p>
      {card.tasks.map((task) => (
        <div key={task.id}>
          <h3>{task.label}</h3>
          <table className="kg-table">
            <thead>
              <tr>
                <th>Metric</th>
                {card.models.map((model) => <th key={model.id}>{model.label}</th>)}
              </tr>
            </thead>
            <tbody>
              {task.metrics.map((metric) => (
                <tr key={metric}>
                  <td>{metricLabel(metric)}</td>
                  {card.models.map((model) => (
                    <td key={model.id}>{formatMetric(metric, card.scores?.[model.id]?.[task.id]?.[metric])}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ))}
    </article>
  )
}

function pct(value) {
  if (value == null) return 'n/a'
  return `${(Number(value) * 100).toFixed(1)}%`
}
function seconds(ms) {
  if (ms == null) return 'n/a'
  return `${(Number(ms) / 1000).toFixed(2)} s`
}
function clock(ms) {
  const total = Math.max(0, Math.floor(ms / 1000))
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}
function pts(base, lora) {
  if (base == null || lora == null) return 'n/a'
  const delta = (Number(lora) - Number(base)) * 100
  return `${delta > 0 ? '+' : ''}${delta.toFixed(1)} pts`
}

export default function KgExplorerApp({ embedded = false, chat = false, onClose = null } = {}) {
  const localHost = typeof window !== 'undefined' && ['127.0.0.1', 'localhost', 'kg-review.fawehinmi.io'].includes(window.location.hostname)
  const [apiLive, setApiLive] = useState(false)
  const [mode, setMode] = useState(REAL && localHost ? 'internal' : 'public')
  const [rail, setRail] = useState(chat ? 'graphrag' : 'explore')
  const [tab, setTab] = useState('Overview')
  const [menuOpen, setMenuOpen] = useState(false)
  const [q, setQ] = useState('')
  const [label, setLabel] = useState('')
  const [predicate, setPredicate] = useState('')
  const [sourceDb, setSourceDb] = useState('')
  const [hops, setHops] = useState(REAL ? 1 : 2)
  const [graphView, setGraphView] = useState('graph')
  const [zoom, setZoom] = useState(1)
  const [graph, setGraph] = useState(() => searchDemo({ mode: 'public' }))
  const [focusId, setFocusId] = useState('syn-studio-1')
  const [selectedId, setSelectedId] = useState('syn-studio-1')
  const [selectedEdgeId, setSelectedEdgeId] = useState('')
  const [expandedIds, setExpandedIds] = useState(() => new Set())
  const [drawer, setDrawer] = useState(null)
  const [examplesOpen, setExamplesOpen] = useState(false)
  const [providers, setProviders] = useState(DEFAULT_PROVIDERS)
  const [provider, setProvider] = useState('qwen')
  const [question, setQuestion] = useState(
    chat
      ? ''
      : REAL
        ? 'Which institutions hold ledger accounts, and which transactions posted to them?'
        : 'Which shows does Northwind Studio host, and what topics are they tagged with?',
  )
  const [asked, setAsked] = useState('')
  const [trace, setTrace] = useState(null)
  const [traceState, setTraceState] = useState('idle')
  const [traceStep, setTraceStep] = useState(0)
  const [elapsed, setElapsed] = useState(0)
  const [traceError, setTraceError] = useState('')
  const abortRef = useRef(null)
  const [evalCard, setEvalCard] = useState({
    source: 'synthetic',
    baseline: { run_id: 'slice-1c-v1', report: evalExample },
    latest: { run_id: 'slice-1c-v1', report: evalExample },
    same: true,
    runs: [{ run_id: 'slice-1c-v1', model_label: evalExample.model_label, pinned_baseline: true }],
  })
  const [glossary, setGlossary] = useState({ definition: '' })
  const [glossaryState, setGlossaryState] = useState('loading')
  const [graphState, setGraphState] = useState('loading')
  const [evalState, setEvalState] = useState('loading')
  const [liveDomains, setLiveDomains] = useState([])
  const [status, setStatus] = useState('Loading')
  const [compact, setCompact] = useState(() => typeof window !== 'undefined' && window.innerWidth < 1024)

  const selectedNode = graph.nodes.find((node) => node.node_id === selectedId) || graph.nodes[0]
  const focusNode = graph.nodes.find((node) => node.node_id === focusId) || selectedNode
  const selectedEdge = graph.edges.find((edge) => edge.edge_id === selectedEdgeId)
  const related = useMemo(() => {
    const seen = new Set()
    return graph.edges.filter((edge) => {
      if (edge.start_node_id !== selectedNode?.node_id && edge.end_node_id !== selectedNode?.node_id) return false
      if (seen.has(edge.edge_id)) return false
      seen.add(edge.edge_id)
      return true
    })
  }, [graph, selectedNode])
  const domains = liveDomains.length ? liveDomains : REAL && mode === 'internal' ? LIVE_DOMAINS : PUBLIC_DOMAINS
  const entitySection = rail === 'explore' || rail === 'lineage' || rail === 'glossary'
  const demoMode = !(REAL && mode === 'internal' && apiLive)

  useEffect(() => {
    const onResize = () => setCompact(window.innerWidth < 1024)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  useEffect(() => {
    let cancelled = false
    async function boot() {
      const health = await probeApi()
      if (cancelled) return
      setApiLive(Boolean(health))
      if (health) {
        try {
          const payload = await loadProviders()
          if (!cancelled && payload.providers) {
            setProviders(payload.providers)
            setProvider(payload.defaultProvider || 'qwen')
          }
          const evalPayload = await loadEval({ mode: REAL ? 'internal' : 'public' })
          if (!cancelled) {
            setEvalCard(evalPayload)
            setEvalState(evalPayload.runs?.length ? 'ready' : 'empty')
          }
        } catch {
          if (!cancelled) setEvalState('error')
        }
      } else if (!cancelled) {
        setEvalState('ready')
      }
      await loadGraph(Boolean(health) && REAL)
    }
    boot()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!selectedNode) return
    const fallback = SYNTHETIC_GLOSSARY[selectedNode.label] || ''
    setGlossary({ definition: fallback, term: classLabel(selectedNode.label) })
    setGlossaryState('loading')
    if (!apiLive) {
      setGlossaryState(fallback ? 'ready' : 'empty')
      return
    }
    loadGlossary({ label: selectedNode.label, mode })
      .then((payload) => {
        if (payload.domains?.length) setLiveDomains(payload.domains)
        if (payload.definition) {
          setGlossary(payload)
          setGlossaryState('ready')
        } else {
          setGlossaryState('empty')
        }
      })
      .catch(() => setGlossaryState('error'))
  }, [selectedNode?.node_id, apiLive, mode])

  useEffect(() => {
    if (traceState !== 'running') return undefined
    const started = Date.now()
    const timer = setInterval(() => {
      const ms = Date.now() - started
      setElapsed(ms)
      setTraceStep(Math.min(3, Math.floor(ms / 8000)))
    }, 500)
    return () => clearInterval(timer)
  }, [traceState])

  async function loadGraph(liveInternal) {
    setGraphState('loading')
    try {
      const next =
        liveInternal
          ? await searchGraph({ q, label, predicate, sourceDb, mode: 'internal', demo: '0' })
          : searchDemo({ q, label, predicate, sourceDb, mode: 'public' })
      let view = next
      if (liveInternal && next.nodes[0] && next.edges.length === 0) {
        view = await expandGraph({
          nodeId: next.nodes[0].node_id,
          hops: String(hops),
          predicate,
          mode: 'internal',
          demo: '0',
        })
      }
      setGraph(view)
      if (view.nodes[0]) {
        setSelectedId(view.nodes[0].node_id)
        setFocusId(view.nodes[0].node_id)
      }
      setStatus(view.nodes.length ? '' : 'No matching entities.')
      setGraphState(view.nodes.length ? 'ready' : 'empty')
    } catch (err) {
      setGraph(searchDemo({ mode: 'public' }))
      setStatus(err.message || 'The graph could not be loaded.')
      setGraphState('error')
    }
  }

  async function reloadFocus(nodeId, nextHops = hops) {
    try {
      const next =
        !demoMode
          ? await expandGraph({ nodeId, hops: String(nextHops), predicate, mode: 'internal', demo: '0' })
          : expandDemo({ nodeId, hops: nextHops, predicate, mode: 'public' })
      setGraph(next)
      setFocusId(nodeId)
      setStatus(`Showing ${nextHops} hops, ${next.nodes.length} entities.`)
    } catch (err) {
      setStatus(err.message || 'The graph could not be loaded.')
    }
  }

  async function runTrace(nextProvider = provider) {
    const askedNow = question.trim()
    if (!askedNow) return
    setAsked(askedNow)
    if (nextProvider !== 'qwen' && !providers[nextProvider]?.available) {
      setTraceState('blocked')
      setTraceError(`${providers[nextProvider]?.label || nextProvider} is not configured. The trace did not run, and nothing was sent to a cloud provider. Pick Local Qwen in the Model list to run it here.`)
      return
    }
    const useSynthetic = Boolean(chat)
    if (!chat && !apiLive) {
      setTraceError('The local API is offline. Start kg-api to run a trace.')
      setTraceState('error')
      return
    }
    const controller = new AbortController()
    abortRef.current = controller
    setTrace(null)
    setTraceError('')
    setTraceState('running')
    setTraceStep(0)
    setElapsed(0)
    setRail('graphrag')
    try {
      if (useSynthetic) {
        await new Promise((resolve, reject) => {
          const timer = window.setTimeout(resolve, 2400)
          controller.signal.addEventListener('abort', () => {
            window.clearTimeout(timer)
            reject(Object.assign(new Error('Trace cancelled.'), { aborted: true }))
          })
        })
        setTrace(syntheticTraceResult(askedNow))
        setTraceState('done')
        setTraceStep(4)
        return
      }
      const result = await runGraphRag(
        { question: askedNow, provider: nextProvider, mode: demoMode ? 'public' : 'internal', demo: demoMode, maxTokens: 1024 },
        controller.signal,
      )
      setTrace(result)
      setTraceState('done')
      setTraceStep(4)
    } catch (err) {
      if (controller.signal.aborted || err.aborted) {
        setTraceState('cancelled')
        setTraceError('Trace cancelled.')
      } else if (err.status === 429) {
        setTraceState('error')
        setTraceError('Too many requests. Try again in a minute.')
      } else if (err.status === 503) {
        setTraceState('blocked')
        setTraceError(err.message)
      } else {
        setTraceState('error')
        setTraceError(err.message || 'The trace took longer than 90 seconds and stopped.')
      }
    }
  }

  function cancelTrace() {
    abortRef.current?.abort()
  }

  const metrics = evalCard.baseline?.report?.metrics
  const latestMetrics = evalCard.latest?.report?.metrics
  const multi = evalCard.same === false
  const baselineCard = cardFromPayload(evalCard, 'baseline')
  const latestCard = cardFromPayload(evalCard, 'latest')
  const exampleCard = multi ? latestCard : baselineCard
  const dashboard = evalCard.dashboard || evalDashboardExample
  const rows = lineageRows(graph.nodes, graph.edges, focusId)

  return (
    <div className={`kg-shell${drawer ? ' is-drawer' : ''}${embedded ? ' kg-shell--embedded' : ''}`}>
      <aside className={`kg-rail${menuOpen ? ' is-open' : ''}`}>
        {embedded ? (
          <button type="button" className="kg-back" onClick={onClose}>Back to portfolio</button>
        ) : (
          <a className="kg-back" href="https://fawehinmi.io/">Back to portfolio</a>
        )}
        <div className="kg-rail__brand">
          <strong>Knowledge Graph Explorer</strong>
          <span>Local, read only</span>
        </div>
        <nav aria-label="Explorer sections">
          {RAIL.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`kg-rail__link${rail === item.id ? ' is-active' : ''}`}
              onClick={() => {
                setRail(item.id)
                setMenuOpen(false)
                if (item.id === 'lineage') setTab('Lineage')
                if (item.id === 'glossary') setTab('Glossary')
                if (item.id === 'explore') setTab('Overview')
              }}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <p className="kg-rail__domains-label">Domains</p>
        <ul className="kg-rail__domains">
          {domains.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
        <p className="kg-rail__note">
          Layout follows open-source metadata catalog patterns, Apache License 2.0. Not affiliated with OpenMetadata or Collate.
        </p>
      </aside>

      {chat && rail === 'graphrag' ? (
        <div className="kg-main kg-main--chat">
          <header className="kg-topbar">
            <button type="button" className="kg-menu" onClick={() => setMenuOpen((open) => !open)}>
              Menu
            </button>
            <strong>Knowledge Graph Explorer</strong>
            {embedded ? (
              <button type="button" className="kg-text-btn" onClick={onClose}>Back to portfolio</button>
            ) : (
              <a href="https://fawehinmi.io/">Portfolio</a>
            )}
          </header>
          <KgChatView
            providers={providers}
            provider={provider}
            onProvider={setProvider}
            question={question}
            onQuestion={setQuestion}
            asked={asked}
            trace={trace}
            traceState={traceState}
            traceError={traceError}
            elapsed={elapsed}
            traceStep={traceStep}
            onRun={runTrace}
            onCancel={cancelTrace}
          />
        </div>
      ) : (
      <div className="kg-main" inert={drawer ? '' : undefined}>
        <header className="kg-topbar">
          <button type="button" className="kg-menu" onClick={() => setMenuOpen((open) => !open)}>
            Menu
          </button>
          <strong>Knowledge Graph Explorer</strong>
          {embedded ? (
            <button type="button" className="kg-text-btn" onClick={onClose}>Back to portfolio</button>
          ) : (
            <a href="https://fawehinmi.io/">Portfolio</a>
          )}
        </header>

        <p className="kg-crumb">
          {rail === 'eval' ? 'Eval / Cypher generation' : rail === 'settings' ? 'Settings / Answer provider' : `${RAIL.find((item) => item.id === rail)?.label} / ${domainLabel(selectedNode?.source_database)} / ${classLabel(selectedNode?.label)}`}
        </p>
        <div className="kg-entity">
          <div className="kg-entity__icon" aria-hidden="true" />
          <div>
            <h1>{rail === 'eval' ? 'Eval' : rail === 'settings' ? 'Settings' : rail === 'graphrag' ? 'GraphRAG' : selectedNode?.display_name}</h1>
            <p className="kg-muted">
              {rail === 'eval'
                ? 'Base vs LoRA on Cypher generation'
                : rail === 'settings'
                  ? 'Providers for the GraphRAG answer'
                  : `${classLabel(selectedNode?.label)} · Domain ${domainLabel(selectedNode?.source_database)}`}
            </p>
            {rail === 'eval' || rail === 'settings' || rail === 'graphrag' ? null : (
              <p className="kg-source-caption">{sourceLabel(selectedNode?.source_database)}</p>
            )}
          </div>
        </div>
        <p className="kg-notice">{demoMode ? SYNTHETIC_NOTICE : 'Internal mode. Live graph rows stay on this PC.'}</p>

        {entitySection ? (
          <div className="kg-tabs" role="tablist" aria-label="Entity views">
            {TABS.map((item) => (
              <button
                key={item}
                type="button"
                role="tab"
                aria-selected={tab === item && rail !== 'graphrag'}
                className={tab === item ? 'is-active' : ''}
                onClick={() => {
                  setTab(item)
                  if (item === 'Lineage') setRail('lineage')
                  else if (item === 'Glossary') setRail('glossary')
                  else setRail('explore')
                }}
              >
                {item}
              </button>
            ))}
          </div>
        ) : null}

        <div className={`kg-body${tab === 'Lineage' && rail === 'lineage' ? ' kg-body--wide' : ''}`}>
          <section className="kg-panel">
            {rail === 'explore' && tab === 'Overview' ? (
              <>
                <article className="kg-card">
                  <h2>Description</h2>
                  {glossaryState === 'loading' ? <div className="kg-skel" /> : null}
                  {glossaryState === 'error' ? (
                    <p>
                      The glossary term could not be loaded.{' '}
                      <button type="button" className="kg-text-btn" onClick={() => setSelectedId(selectedNode.node_id)}>Retry</button>
                    </p>
                  ) : null}
                  {glossaryState !== 'loading' && glossaryState !== 'error' ? (
                    <p>{displayGlossaryText(glossary.definition) || 'No glossary term is linked to this entity.'}</p>
                  ) : null}
                </article>
                <article className="kg-card">
                  <h2>Connected entities</h2>
                  {related.length ? (
                    <table className="kg-table">
                      <thead>
                        <tr><th>Entity</th><th>Type</th><th>Relationship</th><th>Domain</th></tr>
                      </thead>
                      <tbody>
                        {related.map((edge) => {
                          const outgoing = edge.start_node_id === selectedNode.node_id
                          const otherId = outgoing ? edge.end_node_id : edge.start_node_id
                          const other = graph.nodes.find((node) => node.node_id === otherId)
                          return (
                            <tr key={edge.edge_id}>
                              <td><button type="button" className="kg-text-btn" onClick={() => setSelectedId(otherId)}>{other?.display_name}</button></td>
                              <td>{classLabel(other?.label)}</td>
                              <td>{predicateLabel(edge.rel_type)} ({outgoing ? 'out' : 'in'})</td>
                              <td>{domainLabel(other?.source_database)}</td>
                            </tr>
                          )
                        })}
                      </tbody>
                    </table>
                  ) : (
                    <p>No relationships in view.</p>
                  )}
                </article>
                <article className="kg-card">
                  <h2>Ask the graph</h2>
                  <p>GraphRAG retrieves a subgraph, writes read-only Cypher, then answers from the rows.</p>
                  <label className="kg-field">
                    Question
                    <textarea value={question} onChange={(event) => setQuestion(event.target.value)} />
                  </label>
                  <button type="button" className="kg-btn" onClick={() => runTrace()}>Run trace</button>
                  <p className="kg-muted">Answers come from Local Qwen. A trace usually takes about 80 seconds.</p>
                </article>
              </>
            ) : null}

            {rail === 'explore' && tab === 'Schema' ? (
              <table className="kg-table">
                <tbody>
                  <tr><th>Name</th><td>{selectedNode?.display_name}</td></tr>
                  <tr><th>Type</th><td>{classLabel(selectedNode?.label)}</td></tr>
                  <tr><th>Source</th><td className="kg-source-caption">{sourceLabel(selectedNode?.source_database)}</td></tr>
                  <tr><th>Identifier</th><td><code>{selectedNode?.node_id}</code></td></tr>
                  {mode === 'internal' && REAL ? (
                    <>
                      <tr><th>Visibility</th><td>{selectedNode?.visibility_tier}</td></tr>
                      <tr><th>Sensitivity</th><td>{selectedNode?.sensitivity_class}</td></tr>
                    </>
                  ) : null}
                </tbody>
              </table>
            ) : null}

            {(rail === 'lineage' || tab === 'Lineage') && rail !== 'eval' && rail !== 'settings' && rail !== 'graphrag' ? (
              <>
                <div className="kg-toolbar">
                  <span>Hops from {classLabel(focusNode?.label)}</span>
                  <div className="kg-hop" role="group" aria-label="Hop depth">
                    <button
                      type="button"
                      className="kg-hop__btn"
                      aria-label="Fewer hops"
                      aria-disabled={hops <= 1}
                      onClick={() => {
                        if (hops <= 1) return
                        const next = hops - 1
                        setHops(next)
                        reloadFocus(focusId, next)
                      }}
                    >
                      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                        <path d="M3 8h10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                      </svg>
                    </button>
                    <span className="kg-hop__value" aria-live="polite">{hops} {hops === 1 ? 'hop' : 'hops'}</span>
                    <button
                      type="button"
                      className="kg-hop__btn"
                      aria-label="More hops"
                      aria-disabled={hops >= 3}
                      onClick={() => {
                        if (hops >= 3) return
                        const next = hops + 1
                        setHops(next)
                        reloadFocus(focusId, next)
                      }}
                    >
                      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
                        <path d="M8 3v10M3 8h10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                      </svg>
                    </button>
                  </div>
                  <div className="kg-seg" role="group" aria-label="Graph or table">
                    <button type="button" className={graphView === 'graph' ? 'is-active' : ''} onClick={() => setGraphView('graph')}>Graph</button>
                    <button type="button" className={graphView === 'table' ? 'is-active' : ''} onClick={() => setGraphView('table')}>Table</button>
                  </div>
                  <button type="button" className="kg-icon-btn" aria-label="Zoom out" onClick={() => setZoom((value) => Math.max(0.7, value - 0.1))}>−</button>
                  <span>{Math.round(zoom * 100)}%</span>
                  <button type="button" className="kg-icon-btn" aria-label="Zoom in" onClick={() => setZoom((value) => Math.min(1.4, value + 0.1))}>+</button>
                  <button type="button" className="kg-btn kg-btn-secondary" onClick={() => setZoom(1)}>Fit</button>
                </div>
                {graphState === 'loading' ? <p role="status">Loading graph</p> : null}
                {graphState === 'error' ? (
                  <p className="kg-notice is-error">
                    The graph could not be loaded.{' '}
                    <button type="button" className="kg-btn" onClick={() => loadGraph(!demoMode)}>Retry</button>
                  </p>
                ) : null}
                {status === 'No matching entities.' ? <p role="status">No matching entities.</p> : null}
                {graphState === 'empty' && status !== 'No matching entities.' ? (
                  <p role="status">No connected entities within {hops} hops.</p>
                ) : null}
                {graphView === 'graph' ? (
                  <ForceGraph
                    nodes={graph.nodes}
                    edges={graph.edges}
                    focusId={focusId}
                    selectedId={selectedId}
                    selectedEdgeId={selectedEdgeId}
                    expandedIds={expandedIds}
                    hops={hops}
                    view={zoom}
                    compact={compact}
                    onSelectNode={(id) => {
                      setSelectedId(id)
                      setSelectedEdgeId('')
                      setDrawer('node')
                    }}
                    onSelectEdge={(id) => {
                      setSelectedEdgeId(id)
                      setDrawer('edge')
                    }}
                    onExpand={(id) => {
                      setExpandedIds((current) => new Set([...current, id]))
                      reloadFocus(id, 1)
                    }}
                    onCollapse={(id) => {
                      setExpandedIds((current) => {
                        const next = new Set(current)
                        next.delete(id)
                        return next
                      })
                    }}
                  />
                ) : null}
                <p className="kg-muted">Table view of this graph ({graph.nodes.length} nodes, {graph.edges.length} relationships). The canvas shows at most 12 nodes in each hop column.</p>
                <table className="kg-table">
                  <thead><tr><th>From</th><th>Relationship</th><th>To</th><th>Hops</th></tr></thead>
                  <tbody>
                    {rows.slice(0, 24).map((row) => (
                      <tr key={row.edge.edge_id}>
                        <td><button type="button" className="kg-text-btn" onClick={() => { setSelectedEdgeId(row.edge.edge_id); setDrawer('edge') }}>{row.from.display_name}</button></td>
                        <td>{predicateLabel(row.edge.rel_type)}</td>
                        <td>{row.to.display_name}</td>
                        <td>{row.hops}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            ) : null}

            {(rail === 'glossary' || tab === 'Glossary') && rail !== 'eval' && rail !== 'settings' && rail !== 'graphrag' && rail !== 'lineage' ? (
              <>
                <p className="kg-muted">{glossary.glossary || 'Business glossary'} · Domain {domainLabel(selectedNode?.source_database)}</p>
                <h2>{classLabel(selectedNode?.label)}</h2>
                <article className="kg-card">
                  <h3>Description</h3>
                  {glossaryState === 'loading' ? <div className="kg-skel" /> : null}
                  {glossaryState === 'error' ? <p>The glossary term could not be loaded.</p> : null}
                  {glossaryState !== 'loading' && glossaryState !== 'error' ? (
                    <p>{displayGlossaryText(glossary.definition) || 'No glossary term is linked to this entity.'}</p>
                  ) : null}
                </article>
                <article className="kg-card">
                  <h3>Assets linked to this term</h3>
                  <p>{selectedNode?.display_name}</p>
                </article>
                <article className="kg-card">
                  <h3>Related terms</h3>
                  <ul className="kg-related">
                    {related.map((edge) => {
                      const otherId = edge.start_node_id === selectedNode.node_id ? edge.end_node_id : edge.start_node_id
                      const other = graph.nodes.find((node) => node.node_id === otherId)
                      return (
                        <li key={edge.edge_id}>
                          <button type="button" className="kg-text-btn" onClick={() => setSelectedId(otherId)}>{other?.display_name}</button>
                          <span>{predicateLabel(edge.rel_type)}</span>
                        </li>
                      )
                    })}
                  </ul>
                </article>
              </>
            ) : null}

            {rail === 'explore' && tab === 'Relationships' ? (
              related.length ? (
                <ul className="kg-related">
                  {related.map((edge) => (
                    <li key={edge.edge_id}>
                      <span>{predicateLabel(edge.rel_type)}</span>
                      <span>{graph.nodes.find((node) => node.node_id === edge.start_node_id)?.display_name} to {graph.nodes.find((node) => node.node_id === edge.end_node_id)?.display_name}</span>
                    </li>
                  ))}
                </ul>
              ) : <p>No relationships in view.</p>
            ) : null}

            {rail === 'explore' && tab === 'Overview' ? null : null}

            {rail === 'graphrag' ? (
              <>
                <article className="kg-card">
                  <h2>Ask the graph</h2>
                  <label className="kg-field">
                    Question
                    <textarea value={question} onChange={(event) => setQuestion(event.target.value)} />
                  </label>
                  <p className="kg-muted">Provider: {providers[provider]?.label || 'Local Qwen'}</p>
                  <button type="button" className="kg-btn" disabled={traceState === 'running'} onClick={() => runTrace()}>Run trace</button>
                </article>
                {traceState === 'running' ? (
                  <article className="kg-card" role="status">
                    <div className="kg-progress-head">
                      <h2>Running trace</h2>
                      <span>Elapsed {clock(elapsed)} of about 1:20</span>
                    </div>
                    <div className="kg-progress"><span style={{ width: `${((traceStep + 1) / 4) * 100}%` }} /></div>
                    <p>Step {traceStep + 1} of 4. Local Qwen usually takes about 80 seconds.</p>
                    <ol className="kg-steps">
                      {STEPS.map((step, index) => (
                        <li key={step}>
                          <strong>{stepLabel(step)}</strong>
                          <span>{index < traceStep ? 'Done' : index === traceStep ? 'Running' : 'Waiting'}</span>
                        </li>
                      ))}
                    </ol>
                    <button type="button" className="kg-btn kg-btn-secondary" onClick={cancelTrace}>Cancel trace</button>
                  </article>
                ) : null}
                {traceState === 'cancelled' || traceState === 'error' || traceState === 'blocked' ? (
                  <p className={`kg-notice ${traceState === 'blocked' ? 'is-warn' : 'is-error'}`}>{traceError}</p>
                ) : null}
                {traceState === 'blocked' ? (
                  <button type="button" className="kg-btn" onClick={() => { setProvider('qwen'); runTrace('qwen') }}>Use Local Qwen and run</button>
                ) : null}
                {trace ? (
                  <div className="kg-trace">
                    {trace.steps.map((step) => (
                      <article key={step.step} className="kg-card">
                        <h3>{stepLabel(step.step)} · {step.ms} ms</h3>
                        {step.cypher ? <pre><code>{step.cypher}</code></pre> : null}
                        {step.nodes ? <p>{step.nodes.map((node) => node.display_name).join(', ')}</p> : null}
                        {step.rows ? (
                          <table className="kg-table">
                            <tbody>
                              {step.rows.map((row) => (
                                <tr key={row.node_id}><td>{row.display_name}</td><td>{classLabel(row.label)}</td></tr>
                              ))}
                            </tbody>
                          </table>
                        ) : null}
                        {step.answer ? <p>{step.answer}</p> : null}
                        {step.error ? <p>{step.error}</p> : null}
                      </article>
                    ))}
                  </div>
                ) : traceState === 'running' ? (
                  <article className="kg-card"><h2>Answer</h2><div className="kg-skel" /><div className="kg-skel" /></article>
                ) : null}
              </>
            ) : null}

            {rail === 'settings' ? (
              <>
                <h2>Answer provider</h2>
                <p className="kg-muted">Choose which model writes the GraphRAG answer. Keys are read on this PC only and never shown.</p>
                <div className="kg-provider-grid">
                  {['grok', 'openai', 'qwen'].map((id) => {
                    const item = providers[id] || DEFAULT_PROVIDERS[id]
                    const blocked = id !== 'qwen' && !item.available
                    return (
                      <label key={id} className={`kg-provider${provider === id ? ' is-selected' : ''}${blocked ? ' is-blocked' : ''}`}>
                        <input
                          type="radio"
                          name="provider"
                          disabled={blocked}
                          checked={provider === id}
                          onChange={() => setProvider(id)}
                        />
                        <strong>{item.label}</strong>
                        <span>
                          {id === 'qwen'
                            ? 'Default. Uses the local Ollama qwen2.5:7b-instruct model.'
                            : 'Testing and showcase only. Not configured: no key found for this provider.'}
                        </span>
                      </label>
                    )
                  })}
                </div>
                {traceState === 'blocked' ? <p className="kg-notice is-warn">{traceError}</p> : null}
                <div className="kg-toolbar">
                  <button type="button" className="kg-btn" onClick={() => { setProvider('qwen'); runTrace('qwen') }}>Use Local Qwen and run</button>
                  <button type="button" className="kg-btn kg-btn-secondary" disabled>Run with Grok</button>
                </div>
              </>
            ) : null}

            {rail === 'eval' ? (
              <>
                {evalState === 'loading' ? <p role="status">Loading eval</p> : null}
                {evalState === 'error' ? (
                  <p className="kg-notice is-error">
                    Eval results could not be loaded.{' '}
                    <button type="button" className="kg-btn" onClick={() => loadEval({ mode: REAL ? 'internal' : 'public' }).then(setEvalCard).catch(() => setEvalState('error'))}>Retry</button>
                  </p>
                ) : null}
                {evalState === 'empty' ? <p>No eval runs yet.</p> : null}
                {evalCard.runs?.length > 1 ? (
                  <label className="kg-field">
                    Run
                    <select
                      value={evalCard.latest?.run_id || ''}
                      onChange={(event) => loadEval({ mode: REAL ? 'internal' : 'public', run: event.target.value }).then(setEvalCard)}
                    >
                      {evalCard.runs.map((run) => (
                        <option key={run.run_id} value={run.run_id}>{run.run_id}</option>
                      ))}
                    </select>
                  </label>
                ) : null}
                {evalState === 'ready' && baselineCard ? (
                  <div className={multi ? 'kg-eval-split' : ''}>
                    <EvalMatrix title={`Baseline · ${baselineCard.run_id}`} card={baselineCard} />
                    {multi && latestCard ? <EvalMatrix title={`Latest · ${latestCard.run_id}`} card={latestCard} /> : null}
                  </div>
                ) : null}
                {evalState === 'ready' && !multi ? (
                  <p>Only the baseline run exists, so it is shown once. Newer runs will appear beside it.</p>
                ) : null}
                {evalState === 'ready' ? (
                  <button type="button" className="kg-btn kg-btn-secondary" onClick={() => setExamplesOpen(true)}>
                    Example wins and failures
                  </button>
                ) : null}
                {evalState === 'ready' && dashboard ? (
                  <div className="kg-eval-dashboard">
                    <p className="kg-muted">Synthetic layout fixture. Public export stays pending Michael's review. No live gold rows are in this repository.</p>
                    <article className="kg-card">
                      <h2>Leaderboard</h2>
                      <table className="kg-table">
                        <thead>
                          <tr>
                            <th>Method</th>
                            <th>Execution accuracy</th>
                            <th>95% interval</th>
                          </tr>
                        </thead>
                        <tbody>
                          {dashboard.leaderboard.map((row) => (
                            <tr key={row.run_id}>
                              <td>{row.method}</td>
                              <td>{formatRate(row.value)}</td>
                              <td>{formatRate(row.ci_low)} – {formatRate(row.ci_high)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </article>
                    <article className="kg-card">
                      <h2>Run trend</h2>
                      <table className="kg-table">
                        <thead>
                          <tr>
                            <th>Order</th>
                            <th>Run</th>
                            <th>Execution accuracy</th>
                            <th>Triple F1</th>
                          </tr>
                        </thead>
                        <tbody>
                          {dashboard.trends.map((row) => (
                            <tr key={row.run_id}>
                              <td>{row.order}</td>
                              <td>{row.run_id}</td>
                              <td>{formatRate(row.execution_accuracy)}</td>
                              <td>{formatRate(row.triple_f1)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </article>
                    <article className="kg-card">
                      <h2>Run diff</h2>
                      <p className="kg-muted">{dashboard.diff.parent_run_id} → {dashboard.diff.child_run_id}</p>
                      <table className="kg-table">
                        <thead>
                          <tr>
                            <th>Field</th>
                            <th>Parent</th>
                            <th>Child</th>
                          </tr>
                        </thead>
                        <tbody>
                          {dashboard.diff.fields.map((row) => (
                            <tr key={row.field}>
                              <td>{row.field}</td>
                              <td>{row.parent}</td>
                              <td>{row.child}</td>
                            </tr>
                          ))}
                          {dashboard.diff.metric_deltas.map((row) => (
                            <tr key={row.metric}>
                              <td>{row.metric}</td>
                              <td colSpan="2">{formatDelta(row.delta)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </article>
                    <article className="kg-card">
                      <h2>Wins and failures</h2>
                      <ul className="kg-related">
                        {dashboard.examples.map((example) => (
                          <li key={example.prompt}>
                            <div>
                              <strong>{example.kind === 'win' ? 'Win' : 'Failure'}</strong>
                              <p>{example.prompt}</p>
                              <p className="kg-muted">Gold: {example.gold}</p>
                              <p className="kg-muted">Base: {example.base}</p>
                              <p className="kg-muted">Contender: {example.contender}</p>
                            </div>
                          </li>
                        ))}
                      </ul>
                    </article>
                    <article className="kg-card">
                      <h2>Relation confusion</h2>
                      <table className="kg-table">
                        <thead>
                          <tr>
                            <th>Gold</th>
                            <th>Predicted</th>
                            <th>Count</th>
                          </tr>
                        </thead>
                        <tbody>
                          {dashboard.relation_confusion.map((row) => (
                            <tr key={`${row.gold}-${row.predicted}`}>
                              <td>{row.gold}</td>
                              <td>{row.predicted}</td>
                              <td>{row.count}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </article>
                    <article className="kg-card">
                      <h2>Robustness</h2>
                      <table className="kg-table">
                        <thead>
                          <tr>
                            <th>Slice</th>
                            <th>Execution accuracy</th>
                          </tr>
                        </thead>
                        <tbody>
                          {dashboard.robustness.map((row) => (
                            <tr key={row.slice}>
                              <td>{row.slice}</td>
                              <td>{formatRate(row.execution_accuracy)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </article>
                  </div>
                ) : null}
              </>
            ) : null}

            {rail === 'explore' ? (
              <details className="kg-search">
                <summary>Search the catalog</summary>
                <div className="kg-toolbar">
                  <input value={q} onChange={(event) => setQ(event.target.value)} aria-label="Search" />
                  <input value={label} onChange={(event) => setLabel(event.target.value)} aria-label="Class filter" placeholder="Class" />
                  <input value={predicate} onChange={(event) => setPredicate(event.target.value)} aria-label="Relationship filter" placeholder="Relationship" />
                  <button type="button" className="kg-btn" onClick={() => loadGraph(!demoMode)}>Search</button>
                </div>
              </details>
            ) : null}
          </section>

          {rail !== 'lineage' && tab !== 'Lineage' ? (
            <aside className="kg-side">
              {rail === 'glossary' || tab === 'Glossary' ? (
                <>
                  <h2>Term details</h2>
                  <dl className="kg-dl">
                    <div><dt>Glossary</dt><dd>{glossary.glossary || 'Business glossary'}</dd></div>
                    <div><dt>Domain</dt><dd>{domainLabel(selectedNode?.source_database)}</dd></div>
                    <div><dt>Ontology class</dt><dd>{classLabel(selectedNode?.label)}</dd></div>
                    <div><dt>Source</dt><dd className="kg-source-caption">{sourceLabel(selectedNode?.source_database)}</dd></div>
                  </dl>
                  <h2>Domains</h2>
                  <ul>{domains.map((item) => <li key={item}>{item}</li>)}</ul>
                </>
              ) : (
                <>
                  <h2>Details</h2>
                  <dl className="kg-dl">
                    <div><dt>Type</dt><dd>{classLabel(selectedNode?.label)}</dd></div>
                    <div><dt>Domain</dt><dd>{domainLabel(selectedNode?.source_database)}</dd></div>
                    <div><dt>Source</dt><dd className="kg-source-caption">{sourceLabel(selectedNode?.source_database)}</dd></div>
                    <div><dt>Glossary term</dt><dd>{classLabel(selectedNode?.label)}</dd></div>
                    <div><dt>Relationships</dt><dd>{related.length}</dd></div>
                    {REAL && mode === 'internal' ? <div><dt>Visibility</dt><dd>Internal, this PC only</dd></div> : null}
                  </dl>
                  <h2>Glossary</h2>
                  <p><strong>{classLabel(selectedNode?.label)}</strong></p>
                  <p>{displayGlossaryText(glossary.definition)}</p>
                </>
              )}
            </aside>
          ) : null}
        </div>

        <footer className="kg-footer">
          <p>Layout inspiration: open-source metadata catalog patterns, Apache License 2.0.</p>
          <p>Not affiliated with OpenMetadata or Collate. {embedded ? (
            <button type="button" className="kg-text-btn" onClick={onClose}>Back to portfolio</button>
          ) : (
            <a href="https://fawehinmi.io/">Back to portfolio</a>
          )}</p>
        </footer>
      </div>
      )}

      {examplesOpen ? (
        <div className="kg-drawer-root">
          <button type="button" className="kg-scrim" aria-label="Close examples" onClick={() => setExamplesOpen(false)} />
          <aside className="kg-drawer" role="dialog" aria-modal="true" aria-labelledby="kg-examples-title">
            <header className="kg-drawer__head">
              <div>
                <p className="kg-muted">Eval examples</p>
                <h2 id="kg-examples-title">Wins and failures</h2>
              </div>
              <button type="button" className="kg-icon-btn" aria-label="Close examples" onClick={() => setExamplesOpen(false)}>×</button>
            </header>
            <div className="kg-drawer__body">
              {exampleCard?.examples?.length ? (
                <ul className="kg-related">
                  {exampleCard.examples.map((example, index) => (
                    <li key={`${example.model}-${index}`}>
                      <div>
                        <strong>{example.kind === 'win' ? 'Win' : 'Failure'} · {exampleCard.models.find((model) => model.id === example.model)?.label || example.model}</strong>
                        <p>{example.prompt}</p>
                        <p className="kg-muted">Expected: {example.expected}</p>
                        <p className="kg-muted">Actual: {example.actual}</p>
                      </div>
                    </li>
                  ))}
                </ul>
              ) : (
                <p>This run has no stored examples. A later multi-task run carries 5 to 10 wins and failures.</p>
              )}
            </div>
          </aside>
        </div>
      ) : null}

      <DetailDrawer
        open={Boolean(drawer)}
        kind={drawer}
        node={selectedNode}
        edge={selectedEdge}
        nodes={graph.nodes}
        internal={REAL && mode === 'internal'}
        onClose={() => setDrawer(null)}
        onFocus={() => {
          setDrawer(null)
          reloadFocus(selectedId, hops)
        }}
        onExpand={() => reloadFocus(selectedId, 1)}
      />
    </div>
  )
}
