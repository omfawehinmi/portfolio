import { useEffect, useRef } from 'react'
import { STARTER_QUESTIONS } from './syntheticTrace.js'

const STEPS = ['retrieved_subgraph', 'generated_cypher', 'result_rows', 'llm_answer']
const STEP_NAMES = {
  retrieved_subgraph: 'Retrieved subgraph',
  generated_cypher: 'Cypher with params',
  result_rows: 'Result rows',
  llm_answer: 'Model answer',
}
function stepLabel(step) {
  return STEP_NAMES[step] || step
}

function clock(ms) {
  const total = Math.max(0, Math.floor(ms / 1000))
  return `${Math.floor(total / 60)}:${String(total % 60).padStart(2, '0')}`
}

function seconds(ms) {
  if (ms == null) return ''
  return `${(Number(ms) / 1000).toFixed(1)} s`
}

function stepDetail(step) {
  if (!step) return ''
  if (step.nodes) return `${step.nodes.length} nodes around the named terms, expanded one hop.`
  if (step.cypher) return step.cypher
  if (step.rows) return `${step.rows.length} rows: ${step.rows.map((row) => row.display_name).join(', ')}.`
  if (step.answer) return `Written by ${step.model || 'Local Qwen'} from the result rows only.`
  return ''
}

export default function KgChatView({
  providers,
  provider,
  onProvider,
  question,
  onQuestion,
  asked,
  trace,
  traceState,
  traceError,
  elapsed,
  traceStep,
  onRun,
  onCancel,
}) {
  const empty = !asked && traceState === 'idle' && !trace
  const modelLabel = providers[provider]?.label || 'Local Qwen'
  const answerMs = trace?.steps?.reduce((sum, step) => sum + (Number(step.ms) || 0), 0) || 0
  const runningRef = useRef(null)

  useEffect(() => {
    if (traceState !== 'running') return
    runningRef.current?.scrollIntoView({ block: 'nearest', inline: 'nearest' })
  }, [traceState])

  return (
    <div className="kg-chat">
      <div className="kg-chat__scroll">
        <div className="kg-chat__inner">
          <div className="kg-chat__model">
            <label htmlFor="kg-chat-model">Model</label>
            <select
              id="kg-chat-model"
              value={provider}
              onChange={(event) => onProvider(event.target.value)}
            >
              <option value="qwen">Local Qwen</option>
              <option value="grok">Grok (xAI API)</option>
              <option value="openai">OpenAI API</option>
            </select>
            <span className="kg-chat__note">Local Qwen answers today. Grok (xAI API) and OpenAI are not configured.</span>
          </div>

          <div className="kg-chat__stream">
            {empty ? (
              <div className="kg-chat__empty">
                <h2>Ask the graph</h2>
                <p>
                  Type a question in the Ask the graph box and press Run trace. The answer comes only from rows retrieved
                  from the synthetic graph, one hop out. Open Show steps under an answer to read the four step retrieval
                  trace.
                </p>
                <ul className="kg-chat__sugs">
                  {STARTER_QUESTIONS.map((item) => (
                    <li key={item}>
                      <button type="button" onClick={() => onQuestion(item)}>
                        {item}
                      </button>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}

            {asked ? <div className="kg-chat__msg kg-chat__msg--user">{asked}</div> : null}

            {traceState === 'running' ? (
              <div className="kg-chat__msg kg-chat__msg--bot" aria-live="polite" ref={runningRef}>
                <div className="kg-chat__prog">
                  <strong>Running trace</strong>
                  <span>Elapsed {clock(elapsed)} of about 1:20</span>
                </div>
                <div
                  className="kg-chat__bar"
                  role="progressbar"
                  aria-valuemin="0"
                  aria-valuemax="4"
                  aria-valuenow={traceStep + 1}
                  aria-label={`Trace progress, step ${traceStep + 1} of 4`}
                >
                  <i style={{ width: `${((traceStep + 1) / 4) * 100}%` }} />
                </div>
                <p className="kg-chat__meta">Step {traceStep + 1} of 4. Local Qwen usually takes about 80 seconds.</p>
                <ol className="kg-chat__trace">
                  {STEPS.map((step, index) => (
                    <li key={step}>
                      <span className={`kg-chat__n${index === traceStep ? ' is-run' : ''}`}>{index + 1}</span>
                      <div>
                        <strong>{stepLabel(step)}</strong>
                        <div className="kg-chat__d">{index < traceStep ? 'Done' : index === traceStep ? 'Running' : 'Waiting'}</div>
                      </div>
                    </li>
                  ))}
                </ol>
              </div>
            ) : null}

            {traceState === 'blocked' ? (
              <div className="kg-chat__notice" role="status">
                <strong>{modelLabel} is not configured</strong>
                The trace did not run, and nothing was sent to a cloud provider. Pick Local Qwen in the Model list to run it
                here.
              </div>
            ) : null}

            {traceState === 'error' || traceState === 'cancelled' ? (
              <div className="kg-chat__notice kg-chat__notice--err" role="alert">
                <strong>The trace stopped before it finished</strong>
                {traceError || 'The local graph service did not respond.'} Your question is still in the box.
                <div className="kg-chat__running">
                  <button type="button" className="kg-btn kg-btn-secondary" onClick={() => onRun()}>
                    Run trace again
                  </button>
                </div>
              </div>
            ) : null}

            {trace && traceState === 'done' ? (
              <div className="kg-chat__msg kg-chat__msg--bot">
                <p>{trace.answer || trace.steps?.find((step) => step.answer)?.answer}</p>
                <div className="kg-chat__meta">
                  Answered by {trace.model || modelLabel} in {clock(answerMs)}. Synthetic example answer.
                </div>
                <details className="kg-chat__steps">
                  <summary>
                    Show steps <span>four step retrieval trace</span>
                  </summary>
                  <ol className="kg-chat__trace">
                    {(trace.steps || []).map((step, index) => (
                      <li key={step.step || index}>
                        <span className="kg-chat__n">{index + 1}</span>
                        <div>
                          <strong>{stepLabel(step.step)}</strong>
                          <div className="kg-chat__d">{stepDetail(step)}</div>
                        </div>
                        <span className="kg-chat__t">{seconds(step.ms)}</span>
                      </li>
                    ))}
                  </ol>
                </details>
              </div>
            ) : null}
          </div>
        </div>
      </div>

      {traceState === 'running' ? (
        <div className="kg-chat__cancelbar">
          <button type="button" className="kg-btn kg-btn-secondary" onClick={onCancel}>
            Cancel trace
          </button>
        </div>
      ) : null}

      <div className="kg-chat__composer">
        <form
          onSubmit={(event) => {
            event.preventDefault()
            onRun()
          }}
        >
          <label htmlFor="kg-chat-q">Ask the graph</label>
          <textarea
            id="kg-chat-q"
            rows={1}
            placeholder="Ask the graph"
            value={question}
            onChange={(event) => onQuestion(event.target.value)}
          />
          <button type="submit" className="kg-btn" disabled={traceState === 'running'}>
            Run trace
          </button>
        </form>
      </div>
    </div>
  )
}
