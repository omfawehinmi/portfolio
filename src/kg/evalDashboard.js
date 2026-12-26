export function formatRate(value) {
  if (value == null) return 'n/a'
  return `${(Number(value) * 100).toFixed(1)}%`
}

export function formatDelta(value) {
  if (value == null) return 'n/a'
  const pts = Number(value) * 100
  return `${pts > 0 ? '+' : ''}${pts.toFixed(1)} pts`
}
