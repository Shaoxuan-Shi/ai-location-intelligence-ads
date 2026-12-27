// Pure functions shared by the Worker. Each mirrors a Python function so the
// evaluator scores the same behaviour that is deployed; tests/test_worker.py
// runs both on the same inputs.

// Mirrors llm_router.parse_choice.
export function parseChoice(text, router) {
  const match = String(text).match(/\{[\s\S]*\}/);
  if (!match) throw new Error('Router reply contained no JSON object');
  let reply;
  try {
    reply = JSON.parse(match[0]);
  } catch (error) {
    throw new Error(`Router reply was not valid JSON: ${error.message}`);
  }
  const tool = String(reply.tool ?? '');
  if (!router.tools.includes(tool)) throw new Error(`Unknown tool: ${tool}`);
  const given = reply.args;
  const empty = given === undefined || given === null || given === false || given === 0 || given === '' ||
    (Array.isArray(given) && !given.length);
  if (!empty && (typeof given !== 'object' || Array.isArray(given))) throw new Error('Router args must be an object');
  const source = empty ? {} : given;
  const args = {};
  if (router.objectives.includes(source.objective)) args.objective = source.objective;
  if (router.policies.includes(source.evidence_policy)) args.evidence_policy = source.evidence_policy;
  const size = toInteger(source.size);
  if (size !== null && size >= 1 && size <= 8) args.size = size;
  if (typeof source.name === 'string' && source.name.trim()) args.name = source.name.trim();
  let fields = source.fields || [];
  if (typeof fields === 'string') fields = [fields];
  args.fields = Array.isArray(fields) ? fields.filter(field => router.fields.includes(field)) : [];
  if (tool === 'decline_unsupported' && !args.fields.length) throw new Error('decline_unsupported needs at least one known field');
  if (tool === 'evaluate_anchor' && !('name' in args)) throw new Error('evaluate_anchor needs a name');
  return {tool, args};
}

function toInteger(value) {
  if (typeof value === 'boolean') return Number(value);
  if (typeof value === 'number' && Number.isFinite(value)) return Math.trunc(value);
  if (typeof value === 'string' && /^\s*[+-]?\d+\s*$/.test(value)) return parseInt(value, 10);
  return null;
}

// Mirrors doc_qa.numbers_in.
export function numbersIn(text) {
  const found = new Set();
  for (const raw of String(text).match(/\d+(?:[.,]\d+)*/g) || []) {
    const value = /^\d{1,3}(?:,\d{3})+$/.test(raw) ? raw.replaceAll(',', '') : raw;
    found.add(value.replace(/\.+$/, ''));
  }
  return found;
}

// Mirrors doc_qa.grounding_check.
export function groundingCheck(answer, cited) {
  const allowed = new Set();
  for (const section of cited) for (const value of numbersIn(section.text)) allowed.add(value);
  const used = [...numbersIn(answer)].sort();
  const missing = used.filter(value => !allowed.has(value));
  return {passed: !missing.length, numbers_checked: used, unsupported_numbers: missing};
}

// Mirrors doc_qa.format_context.
export function formatContext(sections) {
  return sections.map(s => `<section label="${s.label}">\n${s.text}\n</section>`).join('\n\n');
}

// Mirrors doc_qa.excerpt.
export function excerpt(text, limit = 280) {
  const flat = String(text).replace(/\s+/g, ' ').trim();
  if (flat.length <= limit) return flat;
  const head = flat.slice(0, limit - 1);
  const cut = head.lastIndexOf(' ');
  return (cut >= 0 ? head.slice(0, cut) : head) + '…';
}

// Mirrors doc_qa.parse_reply.
export function parseDocReply(text) {
  const match = String(text).match(/\{[\s\S]*\}/);
  if (!match) throw new Error('Model reply contained no JSON object');
  let reply;
  try {
    reply = JSON.parse(match[0]);
  } catch (error) {
    throw new Error(`Model reply was not valid JSON: ${error.message}`);
  }
  return {
    answerable: Boolean(reply.answerable),
    answer: String(reply.answer || '').trim(),
    citations: (reply.citations || []).map(String),
  };
}

// Mirrors the checks at the end of doc_qa.answer_question for full-context answers.
// Withheld drafts are never returned: the browser only sees answers that passed.
export function checkDocAnswer(reply, sections) {
  const byLabel = new Map(sections.map(s => [s.label, s]));
  const cited = [...new Set(reply.citations)].filter(label => byLabel.has(label)).map(label => byLabel.get(label));
  if (!reply.answerable || !reply.answer) return {status: 'no_answer', reason: 'not_in_docs'};
  const grounding = groundingCheck(reply.answer, cited);
  if (!cited.length || !grounding.passed) return {status: 'no_answer', reason: 'ungrounded'};
  return {
    status: 'answered',
    answer: reply.answer,
    citations: cited.map(s => ({label: s.label, excerpt: excerpt(s.text)})),
  };
}

export function docContent(sections, question) {
  return [
    {type: 'text', text: `<documentation>\n${formatContext(sections)}\n</documentation>`, cache_control: {type: 'ephemeral'}},
    {type: 'text', text: `Question: ${question}`},
  ];
}
