const SOURCE_LABELS = {
  SYNTHETIC_DEMO: 'Synthetic demo',
  HOUSEHOLD_LEDGER: 'Household ledger',
  MOONSHOTS: 'Moonshots',
  AGENTIC_WORKFORCE: 'Agentic workforce',
  CONTROL: 'Control',
  HOUSEHOLD_HEALTH: 'Household health',
  AUDIT: 'Audit',
}

const PREDICATE_LABELS = {
  example_hosts: 'Hosts',
  example_tagged: 'Tagged',
  held_at: 'Held at',
  posted_to: 'Posted to',
  categorized_as: 'Categorized as',
  paid_to: 'Paid to',
  held_in: 'Held in',
  loan_on: 'Loan on',
  owns_document: 'Owns document',
  document_obligates: 'Document obligates',
  stream_on_account: 'Stream on account',
  has_video: 'Has video',
  has_segment: 'Has segment',
  tagged_topic: 'Tagged topic',
  embedded_as: 'Embedded as',
  segment_embedded_as: 'Segment embedded as',
  collaborates_with: 'Collaborates with',
  authored: 'Authored',
  chat_authored: 'Chat authored',
  conversation_has_message: 'Conversation has message',
  patient_has_encounter: 'Patient has encounter',
  patient_has_condition: 'Patient has condition',
  patient_has_observation: 'Patient has observation',
  patient_has_coverage: 'Patient has coverage',
  tested_in_pipeline: 'Tested in pipeline',
}

export function humanizeToken(value) {
  return String(value || '')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/_/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
}

export function sourceLabel(value) {
  return SOURCE_LABELS[value] || humanizeToken(value)
}

export function predicateLabel(value) {
  return PREDICATE_LABELS[value] || humanizeToken(value)
}

export function classLabel(value) {
  return humanizeToken(value)
}
