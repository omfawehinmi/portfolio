const CLASS_LABELS = {
  ExampleStudio: 'Example Studio',
  ExampleShow: 'Example Show',
  ExampleTopic: 'Example Topic',
  OntologyNode: 'Ontology Node',
  LedgerAccount: 'Ledger Account',
  LedgerTransaction: 'Ledger Transaction',
  LedgerInstitution: 'Ledger Institution',
  LedgerHolding: 'Ledger Holding',
  LedgerMerchant: 'Ledger Merchant',
  LedgerCategory: 'Ledger Category',
  LedgerLoan: 'Ledger Loan',
  RecurringStream: 'Recurring Stream',
}

const PREDICATE_LABELS = {
  example_hosts: 'Hosts',
  example_tagged: 'Tagged',
  posted_to: 'Posted to',
  held_at: 'Held at',
  held_in: 'Held in',
  paid_to: 'Paid to',
  categorized_as: 'Categorized as',
  loan_on: 'Loan on',
  stream_on_account: 'Stream on account',
  has_video: 'Has video',
  has_segment: 'Has segment',
  tagged_topic: 'Tagged topic',
}

const SOURCE_LABELS = {
  SYNTHETIC_DEMO: 'Synthetic demo',
  HOUSEHOLD_LEDGER: 'Household ledger',
  HOUSEHOLD_HEALTH: 'Household health',
  AGENTIC_WORKFORCE: 'Agentic workforce',
  MOONSHOTS: 'Moonshots',
  CONTROL: 'Control',
  AUDIT: 'Audit',
}

const DOMAIN_LABELS = {
  SYNTHETIC_DEMO: 'Synthetic catalog',
  HOUSEHOLD_LEDGER: 'Ledger',
  HOUSEHOLD_HEALTH: 'Health',
  AGENTIC_WORKFORCE: 'Workforce',
  MOONSHOTS: 'Moonshots',
  CONTROL: 'Control',
  AUDIT: 'Audit',
}

const STEP_LABELS = {
  retrieved_subgraph: 'Retrieved subgraph',
  generated_cypher: 'Generated Cypher',
  result_rows: 'Result rows',
  llm_answer: 'Model answer',
}

export function humanizeToken(value) {
  return String(value || '')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/_/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export function classLabel(value) {
  return CLASS_LABELS[value] || humanizeToken(value)
}

export function predicateLabel(value) {
  return PREDICATE_LABELS[value] || humanizeToken(value)
}

export function sourceLabel(value) {
  return SOURCE_LABELS[value] || humanizeToken(value)
}

export function domainLabel(value) {
  return DOMAIN_LABELS[value] || sourceLabel(value)
}

export function stepLabel(value) {
  return STEP_LABELS[value] || humanizeToken(value)
}

export function displayGlossaryText(value) {
  let text = String(value || '').replace(/Finance & Ledger/g, 'Ledger').replace(/CONTROL\.ONTOLOGY/g, 'Control ontology')
  for (const [raw, label] of Object.entries(CLASS_LABELS)) text = text.replaceAll(raw, label)
  for (const [raw, label] of Object.entries(SOURCE_LABELS)) text = text.replaceAll(raw, label)
  return text
    .replace(/\bINTERNAL\b/g, 'internal')
    .replace(/\bFINANCIAL\b/g, 'financial')
    .replace(/[A-Za-z][A-Za-z0-9_.]*_[A-Za-z0-9_.]*/g, (token) => humanizeToken(token.replaceAll('.', '_')))
}

export const PUBLIC_DOMAINS = ['Synthetic catalog']
export const LIVE_DOMAINS = ['Ledger', 'Health', 'Workforce', 'Moonshots', 'Control', 'Audit']
