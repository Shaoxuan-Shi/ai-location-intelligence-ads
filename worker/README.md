# Dashboard assistant Worker

A Cloudflare Worker that lets the dashboard chat box use a language model without putting an API key in the page. For each question it asks Claude Haiku which browser tool to run, and for documentation questions it returns an answer that cites its sections and passes the same number check as the CLI. The dashboard still computes every estimate, ranking and shortlist itself.

## Why a Worker

The dashboard is a static page, so any key placed in it would be public. The Worker keeps the key on the server and gives the model a narrow job: choose one tool from a fixed list, or answer from the documentation. It never produces an estimate, so a wrong choice can select the wrong tool but cannot change a number.

The chat also has to work without it. If the Worker is not configured, unreachable, or over a limit, the chat box uses its built-in rule-based planner and says so in the reply.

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

## Configuration

Nothing secret is committed. `public_config.json` holds only values that every visitor's browser can see.

| Setting | Used for | Kept in |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | Model calls, from a workspace used only by this Worker | Cloudflare Worker secret |
| `TURNSTILE_SECRET` | Verifying the bot check | Cloudflare Worker secret |
| `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` | Deploying the Worker | GitHub Actions secrets |
| Worker URL and Turnstile site key | Connecting the dashboard to the Worker | `public_config.json` |

A push to `main` that changes `worker/` deploys the Worker. After a change to `public_config.json`, `python3 src/generate_dashboard.py` rebuilds the page.

## Development

`python3 src/build_worker_assets.py` regenerates `src/assets.json`, the prompts and documentation the Worker sends; `make verify` fails while it is stale. `tests/test_worker.py` runs the Worker under Node with stubbed Cloudflare bindings and checks that its JavaScript matches the Python the evaluator scores.
