// Cloudflare Worker for the dashboard chat box.
//
// POST /ask {question, token} chooses one browser tool with Claude Haiku and,
// for documentation questions, returns a grounded answer with citations.
// Every location number is still computed by the dashboard itself.
//
// Limits, checked in this order before any model call:
//   1. the request comes from an allowed origin;
//   2. the question is at most MAX_QUESTION_CHARS long;
//   3. the Turnstile token is valid (bot check);
//   4. this IP has asked fewer than 5 questions in the last minute (RATE_LIMITER);
//   5. the site has answered fewer than DAILY_LIMIT questions today (DailyBudget).
// The Anthropic workspace spend limit is the final cap and is set in the Anthropic Console.
// Questions are not stored; the Durable Object keeps only today's count.

import assets from './assets.json';
import {checkDocAnswer, docContent, parseChoice, parseDocReply} from './logic.js';

const API_URL = 'https://api.anthropic.com/v1/messages';
const TURNSTILE_URL = 'https://challenges.cloudflare.com/turnstile/v0/siteverify';
const MAX_QUESTION_CHARS = 500;
const RETRY_STATUSES = new Set([429, 500, 502, 503, 504, 529]);

export class DailyBudget {
  constructor(ctx) {
    this.ctx = ctx;
  }

  async fetch(request) {
    const limit = Number(new URL(request.url).searchParams.get('limit'));
    const day = new Date().toISOString().slice(0, 10);
    let record = (await this.ctx.storage.get('usage')) || {day, count: 0};
    if (record.day !== day) record = {day, count: 0};
    if (record.count >= limit) return Response.json({allowed: false, count: record.count});
    record.count += 1;
    await this.ctx.storage.put('usage', record);
    return Response.json({allowed: true, count: record.count});
  }
}

function allowedOrigins(env) {
  return String(env.ALLOWED_ORIGINS || '').split(',').map(item => item.trim()).filter(Boolean);
}

function reply(body, status, origin) {
  const headers = {'content-type': 'application/json', vary: 'Origin'};
  if (origin) headers['access-control-allow-origin'] = origin;
  return new Response(JSON.stringify(body), {status, headers});
}

// `fallback: true` tells the dashboard to use its rule-based planner instead.
function refuse(reason, status, origin) {
  return reply({fallback: true, reason}, status, origin);
}

async function verifyTurnstile(token, ip, env) {
  if (!token) return false;
  const form = new FormData();
  form.append('secret', env.TURNSTILE_SECRET);
  form.append('response', token);
  if (ip) form.append('remoteip', ip);
  const response = await fetch(TURNSTILE_URL, {method: 'POST', body: form});
  const outcome = await response.json();
  return Boolean(outcome.success);
}

async function callModel(env, system, content) {
  const body = JSON.stringify({
    model: env.MODEL || assets.model,
    max_tokens: assets.max_tokens,
    system,
    messages: [{role: 'user', content}],
  });
  for (let attempt = 0; attempt < 2; attempt += 1) {
    let response;
    try {
      response = await fetch(API_URL, {
        method: 'POST',
        headers: {'x-api-key': env.ANTHROPIC_API_KEY, 'anthropic-version': '2023-06-01', 'content-type': 'application/json'},
        body,
        signal: AbortSignal.timeout(25000),
      });
    } catch (error) {
      if (attempt === 0) continue;
      throw new Error(`API unreachable: ${error.message}`);
    }
    if (response.ok) {
      const payload = await response.json();
      if (payload.stop_reason === 'max_tokens') throw new Error('Model reply was cut off at the token limit');
      return (payload.content || []).filter(block => block.type === 'text').map(block => block.text).join('');
    }
    if (attempt === 0 && RETRY_STATUSES.has(response.status)) continue;
    throw new Error(`API error ${response.status}`);
  }
  throw new Error('API unreachable');
}

async function chooseTool(env, question) {
  const content = [{type: 'text', text: `Request: ${question}`}];
  try {
    return parseChoice(await callModel(env, assets.router.system, content), assets.router);
  } catch (error) {
    if (String(error.message).startsWith('API')) throw error;
    return parseChoice(await callModel(env, assets.router.system, content), assets.router);
  }
}

async function answerFromDocs(env, question) {
  const content = docContent(assets.docs.sections, question);
  for (let attempt = 0; attempt < 2; attempt += 1) {
    try {
      return checkDocAnswer(parseDocReply(await callModel(env, assets.docs.system, content)), assets.docs.sections);
    } catch (error) {
      if (attempt === 1) return {status: 'no_answer', reason: 'api_error'};
    }
  }
  return {status: 'no_answer', reason: 'api_error'};
}

export default {
  async fetch(request, env) {
    const origin = request.headers.get('origin') || '';
    const allowed = allowedOrigins(env).includes(origin) ? origin : '';
    if (request.method === 'OPTIONS') {
      if (!allowed) return new Response(null, {status: 403});
      return new Response(null, {
        status: 204,
        headers: {
          'access-control-allow-origin': allowed,
          'access-control-allow-methods': 'POST',
          'access-control-allow-headers': 'content-type',
          'access-control-max-age': '86400',
          vary: 'Origin',
        },
      });
    }
    const url = new URL(request.url);
    if (request.method !== 'POST' || url.pathname !== '/ask') return refuse('not_found', 404, allowed);
    if (!allowed) return refuse('origin_not_allowed', 403, '');

    let input;
    try {
      input = await request.json();
    } catch {
      return refuse('bad_request', 400, allowed);
    }
    const question = String(input.question || '').trim();
    if (!question) return refuse('empty_question', 400, allowed);
    if (question.length > MAX_QUESTION_CHARS) return refuse('question_too_long', 413, allowed);

    const ip = request.headers.get('cf-connecting-ip') || '';
    if (!(await verifyTurnstile(input.token, ip, env))) return refuse('bot_check_failed', 403, allowed);
    const {success} = await env.RATE_LIMITER.limit({key: ip || 'unknown'});
    if (!success) return refuse('rate_limited', 429, allowed);
    const budget = env.DAILY_BUDGET.get(env.DAILY_BUDGET.idFromName('site'));
    const usage = await (await budget.fetch(`https://budget/?limit=${Number(env.DAILY_LIMIT || 200)}`)).json();
    if (!usage.allowed) return refuse('daily_limit', 429, allowed);

    try {
      const choice = await chooseTool(env, question);
      const body = {fallback: false, ...choice};
      if (choice.tool === 'answer_from_docs') body.doc = await answerFromDocs(env, question);
      return reply(body, 200, allowed);
    } catch {
      return refuse('model_error', 502, allowed);
    }
  },
};
