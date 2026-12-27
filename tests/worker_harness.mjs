// Runs worker/src/index.js under Node with stubbed Cloudflare bindings and a fake
// network, so tests/test_worker.py can check the request flow without an account.
// Usage: node tests/worker_harness.mjs < scenario.json
import {cpSync, mkdtempSync, readFileSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const root = join(fileURLToPath(import.meta.url), '..', '..');
const work = mkdtempSync(join(tmpdir(), 'worker-'));
cpSync(join(root, 'worker', 'src'), work, {recursive: true});
// Wrangler bundles plain JSON imports; Node needs an import attribute.
const indexPath = join(work, 'index.js');
writeFileSync(indexPath, readFileSync(indexPath, 'utf8').replace("from './assets.json';", "from './assets.json' with {type: 'json'};"));
const worker = await import(pathToFileURL(indexPath).href);

const scenario = JSON.parse(readFileSync(0, 'utf8'));
const modelReplies = [...(scenario.model_replies || [])];
const calls = {turnstile: 0, model: 0, systems: []};

globalThis.fetch = async (url, init = {}) => {
  if (String(url).includes('turnstile')) {
    calls.turnstile += 1;
    return Response.json({success: scenario.turnstile_ok !== false});
  }
  calls.model += 1;
  calls.systems.push(JSON.parse(init.body).system.slice(0, 40));
  const next = modelReplies.shift();
  if (!next) throw new Error('no model reply left');
  if (next.status && next.status !== 200) return new Response('error', {status: next.status});
  return Response.json({stop_reason: 'end_turn', content: [{type: 'text', text: next.text}]});
};

const storage = new Map();
const budget = new worker.DailyBudget({storage: {get: async key => storage.get(key), put: async (key, value) => storage.set(key, value)}});
let rateCount = 0;
const env = {
  ALLOWED_ORIGINS: 'https://shaoxuan-shi.github.io',
  DAILY_LIMIT: String(scenario.daily_limit ?? 200),
  ANTHROPIC_API_KEY: 'test-key',
  TURNSTILE_SECRET: 'test-secret',
  RATE_LIMITER: {limit: async () => ({success: ++rateCount <= (scenario.rate_limit ?? 5)})},
  DAILY_BUDGET: {idFromName: () => 'site', get: () => ({fetch: url => budget.fetch(new Request(url))})},
};

const results = [];
for (const request of scenario.requests) {
  const response = await worker.default.fetch(
    new Request('https://zap-assistant.example.workers.dev' + (request.path || '/ask'), {
      method: request.method || 'POST',
      headers: {origin: request.origin ?? 'https://shaoxuan-shi.github.io', 'cf-connecting-ip': '203.0.113.7', 'content-type': 'application/json'},
      body: request.method === 'OPTIONS' ? undefined : JSON.stringify(request.body ?? {question: 'hello', token: 'tok'}),
    }),
    env,
  );
  const text = await response.text();
  results.push({status: response.status, cors: response.headers.get('access-control-allow-origin'), body: text ? JSON.parse(text) : null});
}
console.log(JSON.stringify({results, calls}));
