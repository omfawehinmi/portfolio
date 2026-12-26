export const STARTER_QUESTIONS = [
  'Which shows does Northwind Studio host, and what topics are they tagged with?',
  'Which topics appear most across the example catalog?',
  'How is Cedar Briefing connected to Northwind Studio?',
]

export const SYNTHETIC_ANSWER =
  'Northwind Studio hosts Harbor Notes and Cedar Briefing. Harbor Notes is tagged with Local Graphs, and Cedar Briefing with Eval Cards.'

export function syntheticTraceResult(question) {
  return {
    answer: SYNTHETIC_ANSWER,
    model: 'Local Qwen',
    synthetic: true,
    question,
    steps: [
      {
        step: 'retrieved_subgraph',
        ms: 3100,
        nodes: [
          { node_id: 'syn-studio-1', display_name: 'Northwind Studio', label: 'ExampleStudio' },
          { node_id: 'syn-show-1', display_name: 'Harbor Notes', label: 'ExampleShow' },
          { node_id: 'syn-show-2', display_name: 'Cedar Briefing', label: 'ExampleShow' },
        ],
      },
      {
        step: 'generated_cypher',
        ms: 200,
        cypher:
          'MATCH (s:Studio {name: $name})-[:HOSTS]->(sh:Show)-[:TAGGED_WITH]->(t:Topic) RETURN s, sh, t',
        params: { name: 'Northwind Studio' },
      },
      {
        step: 'result_rows',
        ms: 400,
        rows: [
          { node_id: 'syn-show-1', display_name: 'Harbor Notes', label: 'ExampleShow' },
          { node_id: 'syn-show-2', display_name: 'Cedar Briefing', label: 'ExampleShow' },
        ],
      },
      {
        step: 'llm_answer',
        ms: 74900,
        answer: SYNTHETIC_ANSWER,
        model: 'Local Qwen',
      },
    ],
  }
}
