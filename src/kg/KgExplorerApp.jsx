import { useEffect, useMemo, useState } from 'react'
import {
  expandGraph,
  loadEval,
  loadProviders,
  probeApi,
  runGraphRag,
  searchGraph,
} from './api.js'
import {
  SYNTHETIC_NOTICE,
  allowlist,
  evalExample,
  expandDemo,
  searchDemo,
} from './syntheticDemo.js'
import ForceGraph from './ForceGraph.jsx'
import { classLabel, humanizeToken, predicateLabel, sourceLabel } from './labels.js'

const DEFAULT_PROVIDERS = {
  grok: { id: 'grok', label: 'Grok (xAI API)', showcaseOnly: true, available: false, message: 'not configured' },
  openai: { id: 'openai', label: 'OpenAI API', showcaseOnly: true, available: false, message: 'not configured' },
  qwen: {
    id: 'qwen',
    label: 'Local Qwen',
    showcaseOnly: false,
    available: true,
    message: 'Active default until a cloud key is placed. Ollama qwen2.5:7b-instruct.',
  },
}

const NAV = [
  { id: 'explore', label: 'Explore' },
  { id: 'lineage', label: 'Lineage' },
  { id: 'glossary', label: 'Glossary' },
  { id: 'eval', label: 'Eval' },
  { id: 'settings', label: 'Settings' },
]

const TABS = ['Overview', 'Schema', 'Lineage', 'Glossary', 'Relationships']

const GLOSSARY = {
  ExampleStudio: 'A synthetic studio that publishes example shows for the public demo.',
  ExampleShow: 'A synthetic show hosted by the example studio.',
  ExampleTopic: 'A synthetic topic tag attached to an example show.',
  OntologyNode: 'Base label for catalog entities in the local graph.',
}

function pct(value) {
  if (value == null) return 'n/a'
  return `${(Number(value) * 100).toFixed(1)}%`
}

function seconds(ms) {
  if (ms == null) return 'n/a'
  return `${(Number(ms) / 1000).toFixed(2)} s`
}

function isLocalHost() {
  return ['127.0.0.1', 'localhost'].includes(window.location.hostname)
}

function domainFor(node) {
  if (!node) return 'Catalog'
  if (String(node.label || '').startsWith('Example')) return 'Synthetic catalog'
  return 'Ontology'
}

export default function KgExplorerApp() {
  const [apiLive, setApiLive] = useState(false)
  const [mode, setMode] = useState('public')
  const localHost = typeof window !== 'undefined' && isLocalHost()
  const [nav, setNav] = useState('explore')
  const [tab, setTab] = useState('Overview')
  const [q, setQ] = useState('')
  const [label, setLabel] = useState('')
  const [predicate, setPredicate] = useState('')
  const [sourceDb, setSourceDb] = useState('')
  const [hops, setHops] = useState(1)
  const [graph, setGraph] = useState(() => searchDemo({ mode: 'public' }))
  const [selectedId, setSelectedId] = useState('syn-studio-1')
  const [expandedIds, setExpandedIds] = useState(() => new Set(['syn-studio-1']))
  const [providers, setProviders] = useState(DEFAULT_PROVIDERS)
  const [provider, setProvider] = useState('qwen')
  const [question, setQuestion] = useState(
    'Which shows does Northwind Studio host, and what topics are they tagged with?',
  )
  const [trace, setTrace] = useState(null)
  const [evalCard, setEvalCard] = useState({
    source: 'synthetic',
    baseline: { run_id: 'slice-1c-v1', report: evalExample },
    latest: { run_id: 'slice-1c-v1', report: evalExample },
    same: true,
    runs: [{ run_id: 'slice-1c-v1', model_label: evalExample.model_label, pinned_baseline: true }],
  })
  const [selectedRun, setSelectedRun] = useState('slice-1c-v1')
  const [status, setStatus] = useState('Synthetic demo mode')
  const [busy, setBusy] = useState(false)
  const [railOpen, setRailOpen] = useState(false)

  const selectedNode = useMemo(
    () => graph.nodes.find((node) => node.node_id === selectedId) || graph.nodes[0],
    [graph, selectedId],
  )
  const relatedEdges = graph.edges.filter(
    (edge) => edge.start_node_id === selectedNode?.node_id || edge.end_node_id === selectedNode?.node_id,
  )
  const onlyBaseline = (evalCard.runs || []).length < 2 || evalCard.same

  useEffect(() => {
    let cancelled = false
    async function boot() {
      const health = await probeApi()
      if (cancelled) return
      if (!health) {
        setApiLive(false)
        setGraph(searchDemo({ mode: 'public' }))
        setStatus('Synthetic demo mode. Local API is not required for this preview.')
        return
      }
      setApiLive(true)
      try {
        const providerPayload = await loadProviders()
        if (!cancelled && providerPayload.providers) {
          const next = { ...DEFAULT_PROVIDERS, ...providerPayload.providers }
          setProviders(next)
          if (next.grok?.available) setProvider('grok')
        }
        const evalPayload = await loadEval({ mode: 'public', demo: '1' })
        if (!cancelled) setEvalCard(evalPayload)
      } catch {
        /* keep synthetic defaults */
      }
      await runSearch(true)
    }
    boot()
    return () => {
      cancelled = true
    }
  }, [])

  useEffect(() => {
    if (!apiLive) return
    runSearch(mode !== 'internal')
  }, [mode])

  async function runSearch(forceDemo = false) {
    setBusy(true)
    try {
      const useDemo = forceDemo || mode !== 'internal' || !apiLive
      const next =
        !apiLive || useDemo
          ? searchDemo({ q, label, predicate, sourceDb, mode: 'public' })
          : await searchGraph({ q, label, predicate, sourceDb, mode, demo: '0' })
      setGraph(next)
      if (next.nodes[0]) setSelectedId(next.nodes[0].node_id)
      setStatus(useDemo ? 'Showing synthetic example nodes only.' : 'Internal mode: live local graph on this PC.')
    } catch (err) {
      setGraph(searchDemo({ q, label, predicate, sourceDb, mode: 'public' }))
      setStatus(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function expandNode(nodeId) {
    const node = graph.nodes.find((item) => item.node_id === nodeId) || selectedNode
    if (!node) return
    setSelectedId(node.node_id)
    setBusy(true)
    try {
      const useDemo = mode !== 'internal' || !apiLive
      const next = useDemo
        ? expandDemo({ nodeId: node.node_id, hops, predicate, mode: 'public' })
        : await expandGraph({ nodeId: node.node_id, hops: String(hops), predicate, mode, demo: '0' })
      setGraph(next)
      setExpandedIds((current) => new Set([...current, node.node_id]))
      setStatus(`Expanded ${classLabel(node.label)} by ${hops} hop${hops === 1 ? '' : 's'}.`)
    } catch (err) {
      setStatus(err.message)
    } finally {
      setBusy(false)
    }
  }

  function collapseNode(nodeId) {
    setExpandedIds((current) => {
      const next = new Set(current)
      next.delete(nodeId)
      return next
    })
    setGraph(searchDemo({ mode: 'public' }))
    setSelectedId(nodeId)
  }

  async function askTrace() {
    setBusy(true)
    try {
      if (provider !== 'qwen' && !providers[provider]?.available) {
        setStatus('not configured')
        return
      }
      if (!apiLive) {
        setStatus('Start the local kg-api server to run the GraphRAG trace with Qwen.')
        return
      }
      const next = await runGraphRag({ question, provider, mode, demo: mode !== 'internal' })
      setTrace(next)
      setStatus(`Trace finished in ${next.total_ms} ms.`)
    } catch (err) {
      setStatus(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function refreshEval(runId) {
    setSelectedRun(runId)
    if (!apiLive) return
    try {
      setEvalCard(await loadEval({ mode: 'public', run: runId }))
    } catch (err) {
      setStatus(err.message)
    }
  }

  const baselineMetrics = evalCard.baseline?.report?.metrics
  const latestMetrics = evalCard.latest?.report?.metrics

  return (
    <div className="kg-shell">
      <aside className={`kg-rail${railOpen ? ' is-open' : ''}`}>
        <div className="kg-rail__brand">
          <strong>Catalog explorer</strong>
          <span>Local preview</span>
        </div>
        <nav aria-label="Explorer sections">
          {NAV.map((item) => (
            <button
              key={item.id}
              type="button"
              className={`kg-rail__link${nav === item.id ? ' is-active' : ''}`}
              onClick={() => {
                setNav(item.id)
                setRailOpen(false)
                if (item.id === 'lineage') setTab('Lineage')
                if (item.id === 'glossary') setTab('Glossary')
                if (item.id === 'explore') setTab('Overview')
              }}
            >
              {item.label}
            </button>
          ))}
        </nav>
        <p className="kg-rail__note">
          Read-only graph search, lineage, glossary terms, eval cards, and provider settings. Public
          view uses invented example rows only.
        </p>
      </aside>

      <div className="kg-main">
        <header className="kg-top">
          <button type="button" className="kg-rail__toggle" onClick={() => setRailOpen((open) => !open)}>
            Menu
          </button>
          <div>
            <p className="kg-crumb">
              {sourceLabel(selectedNode?.source_database)} / {domainFor(selectedNode)} /{' '}
              {classLabel(selectedNode?.label)}
            </p>
            <h1>{selectedNode?.display_name || 'Catalog explorer'}</h1>
            <p className="kg-entity-meta">
              {classLabel(selectedNode?.label)} · {sourceLabel(selectedNode?.source_database)}
            </p>
          </div>
        </header>

        <div className="kg-notice" role="status">
          {mode === 'internal'
            ? 'Internal mode reads the live local graph on this PC only. Public screenshots stay on the synthetic demo.'
            : SYNTHETIC_NOTICE}
        </div>
        {localHost && apiLive ? (
          <label className="kg-mode-row">
            <input
              type="checkbox"
              checked={mode === 'internal'}
              onChange={(event) => setMode(event.target.checked ? 'internal' : 'public')}
            />
            Internal mode (localhost only)
          </label>
        ) : null}

        <div className="kg-tabs" role="tablist">
          {TABS.map((item) => (
            <button
              key={item}
              type="button"
              role="tab"
              aria-selected={tab === item}
              className={tab === item ? 'is-active' : ''}
              onClick={() => setTab(item)}
            >
              {item}
            </button>
          ))}
        </div>

        <div className="kg-body">
          <section className="kg-panel">
            {(nav === 'settings' || (nav === 'explore' && tab === 'Overview')) ? (
              <>
                {nav !== 'settings' ? (
                  <>
                    <div className="kg-toolbar">
                      <div className="kg-field">
                        <label htmlFor="kg-q">Search</label>
                        <input id="kg-q" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Harbor Notes" />
                      </div>
                      <div className="kg-field">
                        <label htmlFor="kg-label">Type</label>
                        <select id="kg-label" value={label} onChange={(e) => setLabel(e.target.value)}>
                          <option value="">All types</option>
                          {allowlist.labels
                            .filter((item) => item.startsWith('Example') || item === 'OntologyNode')
                            .map((item) => (
                              <option key={item} value={item}>
                                {classLabel(item)}
                              </option>
                            ))}
                        </select>
                      </div>
                      <div className="kg-field">
                        <label htmlFor="kg-pred">Relationship</label>
                        <select id="kg-pred" value={predicate} onChange={(e) => setPredicate(e.target.value)}>
                          <option value="">All relationships</option>
                          {allowlist.predicates
                            .filter((item) => item.startsWith('example_'))
                            .map((item) => (
                              <option key={item} value={item}>
                                {predicateLabel(item)}
                              </option>
                            ))}
                        </select>
                      </div>
                      <button className="kg-btn" type="button" onClick={() => runSearch()} disabled={busy}>
                        Search
                      </button>
                    </div>
                    <ul className="kg-list">
                      {graph.nodes.map((node) => (
                        <li key={node.node_id}>
                          <button
                            type="button"
                            className="kg-node"
                            aria-pressed={selectedNode?.node_id === node.node_id}
                            onClick={() => setSelectedId(node.node_id)}
                          >
                            {node.display_name}
                            <span className="kg-meta">
                              {classLabel(node.label)} · {sourceLabel(node.source_database)}
                            </span>
                          </button>
                        </li>
                      ))}
                    </ul>
                  </>
                ) : null}
                {nav === 'settings' ? (
                  <div className="kg-provider-row">
                    {['grok', 'openai', 'qwen'].map((id) => {
                      const item = providers[id] || DEFAULT_PROVIDERS[id]
                      return (
                        <label key={id} className="kg-field">
                          <span>
                            <input
                              type="radio"
                              name="provider"
                              value={id}
                              checked={provider === id}
                              onChange={() => setProvider(id)}
                            />{' '}
                            {item.label}
                            {item.showcaseOnly ? ' · testing/showcase only' : ''}
                          </span>
                          {!item.available ? <span className="kg-unavailable">not configured</span> : null}
                        </label>
                      )
                    })}
                  </div>
                ) : null}
              </>
            ) : null}

            {tab === 'Schema' ? (
              <table className="kg-table">
                <thead>
                  <tr>
                    <th>Field</th>
                    <th>Value</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Name</td>
                    <td>{selectedNode?.display_name}</td>
                  </tr>
                  <tr>
                    <td>Type</td>
                    <td>{classLabel(selectedNode?.label)}</td>
                  </tr>
                  <tr>
                    <td>Source</td>
                    <td>{sourceLabel(selectedNode?.source_database)}</td>
                  </tr>
                  <tr>
                    <td>Identifier</td>
                    <td>
                      <code>{selectedNode?.node_id}</code>
                    </td>
                  </tr>
                </tbody>
              </table>
            ) : null}

            {nav === 'lineage' || (nav === 'explore' && tab === 'Lineage') ? (
              <>
                <ForceGraph
                  nodes={graph.nodes}
                  edges={graph.edges}
                  selectedId={selectedNode?.node_id}
                  expandedIds={expandedIds}
                  onSelect={setSelectedId}
                  onExpand={expandNode}
                  onCollapse={collapseNode}
                />
                <div className="kg-toolbar" style={{ marginTop: '0.75rem' }}>
                  <div className="kg-field">
                    <label htmlFor="kg-hops">Hops</label>
                    <select id="kg-hops" value={hops} onChange={(e) => setHops(Number(e.target.value))}>
                      <option value={1}>1 hop</option>
                      <option value={2}>2 hops</option>
                      <option value={3}>3 hops</option>
                    </select>
                  </div>
                </div>
              </>
            ) : null}

            {nav === 'glossary' || (nav === 'explore' && tab === 'Glossary') ? (
              <p>{GLOSSARY[selectedNode?.label] || 'No glossary term is attached to this synthetic entity.'}</p>
            ) : null}

            {tab === 'Relationships' ? (
              <ul className="kg-list">
                {relatedEdges.map((edge) => (
                  <li key={edge.edge_id}>
                    {predicateLabel(edge.rel_type)} (<code>{edge.rel_type}</code>)
                  </li>
                ))}
              </ul>
            ) : null}

            {nav === 'eval' ? (
              <>
                <div className="kg-eval-toolbar">
                  <div className="kg-field">
                    <label htmlFor="kg-run">Run</label>
                    <select id="kg-run" value={selectedRun} onChange={(e) => refreshEval(e.target.value)}>
                      {(evalCard.runs || []).map((run) => (
                        <option key={run.run_id} value={run.run_id}>
                          {run.run_id}
                          {run.pinned_baseline ? ' · baseline' : ''}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                <p className="kg-help">Newer runs will appear here.</p>
                <h3>Baseline · base vs LoRA</h3>
                <table className="kg-table">
                  <thead>
                    <tr>
                      <th>Metric</th>
                      <th>Base</th>
                      <th>LoRA</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td>Valid Cypher</td>
                      <td>{pct(baselineMetrics?.base?.valid_cypher)}</td>
                      <td>{pct(baselineMetrics?.lora?.valid_cypher)}</td>
                    </tr>
                    <tr>
                      <td>Allowlist compliance</td>
                      <td>{pct(baselineMetrics?.base?.allowlist_ok)}</td>
                      <td>{pct(baselineMetrics?.lora?.allowlist_ok)}</td>
                    </tr>
                    <tr>
                      <td>Latency</td>
                      <td>{seconds(baselineMetrics?.base?.latency_ms_mean)}</td>
                      <td>{seconds(baselineMetrics?.lora?.latency_ms_mean)}</td>
                    </tr>
                  </tbody>
                </table>
                {!onlyBaseline ? (
                  <>
                    <h3>Latest run</h3>
                    <table className="kg-table">
                      <thead>
                        <tr>
                          <th>Metric</th>
                          <th>Base</th>
                          <th>LoRA</th>
                        </tr>
                      </thead>
                      <tbody>
                        <tr>
                          <td>Valid Cypher</td>
                          <td>{pct(latestMetrics?.base?.valid_cypher)}</td>
                          <td>{pct(latestMetrics?.lora?.valid_cypher)}</td>
                        </tr>
                        <tr>
                          <td>Allowlist compliance</td>
                          <td>{pct(latestMetrics?.base?.allowlist_ok)}</td>
                          <td>{pct(latestMetrics?.lora?.allowlist_ok)}</td>
                        </tr>
                        <tr>
                          <td>Latency</td>
                          <td>{seconds(latestMetrics?.base?.latency_ms_mean)}</td>
                          <td>{seconds(latestMetrics?.lora?.latency_ms_mean)}</td>
                        </tr>
                      </tbody>
                    </table>
                  </>
                ) : null}
              </>
            ) : null}

            {nav === 'explore' && tab === 'Overview' ? (
              <div className="kg-trace-block">
                <h2>GraphRAG query trace</h2>
                <div className="kg-field">
                  <label htmlFor="kg-question">Question</label>
                  <textarea id="kg-question" value={question} onChange={(e) => setQuestion(e.target.value)} />
                </div>
                <button className="kg-btn" type="button" onClick={askTrace} disabled={busy}>
                  Run trace
                </button>
                {trace ? (
                  <div className="kg-trace">
                    {trace.steps.map((step) => (
                      <article key={step.step}>
                        <h3>
                          {humanizeToken(step.step)} · {step.ms} ms
                        </h3>
                        {step.cypher ? (
                          <pre>
                            <code>{step.cypher}</code>
                          </pre>
                        ) : null}
                        {step.answer ? <p>{step.answer}</p> : null}
                        {step.nodes ? <p>{step.nodes.map((node) => node.display_name).join(', ')}</p> : null}
                        {step.error ? <p>{step.error}</p> : null}
                      </article>
                    ))}
                  </div>
                ) : (
                  <p className="kg-help">Ask a question to see retrieval, Cypher, rows, and the model answer.</p>
                )}
              </div>
            ) : null}
          </section>

          <aside className="kg-glossary">
            <h2>Glossary</h2>
            <p className="kg-glossary__term">{classLabel(selectedNode?.label)}</p>
            <p>{GLOSSARY[selectedNode?.label] || 'Select an entity to read its glossary term.'}</p>
            <p className="kg-help">
              Domain: {domainFor(selectedNode)}. Source: {sourceLabel(selectedNode?.source_database)}.
            </p>
          </aside>
        </div>

        <footer className="kg-footer">
          <p>{status}</p>
          <p>Layout inspiration: open-source metadata catalog patterns, Apache License 2.0.</p>
        </footer>
      </div>
    </div>
  )
}
