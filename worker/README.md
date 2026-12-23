# Dashboard assistant Worker

A Cloudflare Worker that lets the dashboard chat box use a language model without putting an API key in the page. For each question it asks Claude Haiku which browser tool to run, and for documentation questions it returns an answer that cites its sections and passes the same number check as the CLI. The dashboard still computes every estimate, ranking and shortlist itself.

If the Worker is not configured, unreachable, or over a limit, the chat box uses its built-in rule-based planner.

## Limits

Checked in this order before any model call:

| Check | Setting |
| --- | --- |
| Request comes from the dashboard's origin | `ALLOWED_ORIGINS` in `wrangler.toml` |
| Question length | at most 500 characters |
| Bot check | Cloudflare Turnstile token, verified with `TURNSTILE_SECRET` |
| Per visitor | 5 questions per minute per IP (`RATE_LIMITER`, counted per Cloudflare location) |
| Whole site | `DAILY_LIMIT` questions per UTC day (200), counted in one Durable Object |
| Spend | monthly limit on the Anthropic workspace that owns the key (set in the Anthropic Console) |

Questions are not stored. The Durable Object keeps only today's count.

## Setup

Done once, by the repository owner. Keys are entered only in the Cloudflare, Anthropic and GitHub websites; none is committed.

1. **Anthropic key.** In the Anthropic Console, create a workspace for the Worker, set its monthly spend limit (5 USD), and create a key in it. Use a different key from the one in your shell.
2. **Cloudflare API token.** In the Cloudflare dashboard, create an account API token with the **Edit Cloudflare Workers** permission, scoped to your account. Copy your account ID as well.
3. **GitHub secrets.** In the repository's Settings → Secrets and variables → Actions, add `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`. The next push to `main` that changes `worker/` deploys the Worker (or run the "Deploy assistant Worker" workflow by hand).
4. **Turnstile.** In Cloudflare Turnstile, add a widget for the hostname `shaoxuan-shi.github.io` in Managed mode. Its secret key goes to step 5; its site key is public.
5. **Worker secrets.** After the first deploy, open the `zap-assistant` Worker in Cloudflare → Settings → Variables and Secrets, and add two secrets: `ANTHROPIC_API_KEY` (step 1) and `TURNSTILE_SECRET` (step 4).
6. **Connect the dashboard.** Put the Worker URL (`https://zap-assistant.<your-subdomain>.workers.dev`) and the Turnstile site key in `worker/public_config.json`, then run `python3 src/generate_dashboard.py`.

## Development

`python3 src/build_worker_assets.py` regenerates `src/assets.json`, the prompts and documentation the Worker sends; `make verify` fails while it is stale. `tests/test_worker.py` runs the Worker under Node with stubbed Cloudflare bindings and checks that its JavaScript matches the Python the evaluator scores.
