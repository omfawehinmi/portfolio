/** Abstract catalog diagram. Synthetic labels only, no real data. */
export default function OpenMetadataDiagram({ tall = false }) {
  const height = tall ? 280 : 220
  return (
    <svg
      className="bx-arch bx-om-diagram"
      viewBox={`0 0 640 ${height}`}
      role="img"
      aria-label="Abstract diagram of a metadata catalog, glossary vocabulary, warehouse, and local MCP endpoint"
    >
      <rect x="24" y="28" width="160" height="72" rx="10" fill="#ffffff" stroke="#e2e5eb" />
      <rect x="240" y="28" width="160" height="72" rx="10" fill="#e8f8ef" stroke="#12b76a" />
      <rect x="456" y="28" width="160" height="72" rx="10" fill="#ffffff" stroke="#e2e5eb" />
      <rect x="240" y="132" width="160" height="64" rx="10" fill="#ffffff" stroke="#e2e5eb" />
      <path d="M184 64 H240" stroke="#98a2b3" strokeWidth="1.6" fill="none" />
      <path d="M400 64 H456" stroke="#98a2b3" strokeWidth="1.6" fill="none" />
      <path d="M320 100 V132" stroke="#98a2b3" strokeWidth="1.6" fill="none" />
      <g fill="#1a1f2c" fontFamily="Poppins, sans-serif" fontSize="14" fontWeight="600" textAnchor="middle">
        <text x="104" y="70">Warehouse</text>
        <text x="320" y="70">Catalog</text>
        <text x="536" y="70">Glossary</text>
        <text x="320" y="170">Local MCP</text>
      </g>
    </svg>
  )
}
