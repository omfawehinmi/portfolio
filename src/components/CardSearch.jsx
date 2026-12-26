export const SEARCH_LABELS = {
  lead: 'Search nodes',
  openmetadata: 'Search glossary nodes',
  knowledge: 'Search graph nodes',
  graphrag: 'Search workflow nodes',
  chatui: 'Search chat preview',
  orchestration: 'Search orchestration',
  webbuilds: 'Search web builds',
  workflow: 'Search ship path',
  pipes: 'Search feeds',
  airflow: 'Search DAGs',
  dbt: 'Search dbt layers',
  terraform: 'Search infrastructure',
  domains: 'Search tables',
  mcp: 'Search tools',
  security: 'Search roles',
  infra: 'Search security nodes',
  grokbot: 'Search agents',
}

export function matchesQuery(text, query) {
  const needle = String(query || '').trim().toLowerCase()
  if (!needle) return true
  return String(text || '').toLowerCase().includes(needle)
}

export default function CardSearch({ id, label, value, onChange }) {
  return (
    <label className="bx-card-search" htmlFor={id}>
      <span className="bx-card-search__label">{label}</span>
      <input
        id={id}
        type="search"
        value={value}
        placeholder={label}
        autoComplete="off"
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => event.stopPropagation()}
        onChange={(event) => onChange(event.target.value)}
      />
    </label>
  )
}
