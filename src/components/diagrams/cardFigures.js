// Shared responsive layout for the ontology card figures.
// Layouts: wide (1200+), medium (600-1199), narrow (under 600).
export function cardLayout(width = typeof window !== 'undefined' ? window.innerWidth : 1440) {
  if (width >= 1200) return 'wide'
  if (width >= 600) return 'medium'
  return 'narrow'
}
