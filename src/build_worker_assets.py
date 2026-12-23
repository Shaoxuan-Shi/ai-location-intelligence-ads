"""Write the prompts and documentation the Cloudflare Worker needs.

The Worker has no Python, so this script renders everything it sends to the
model into ``worker/src/assets.json``. Tests fail when the file is stale, which
keeps the deployed prompts identical to the ones the evaluator scores.
"""

from __future__ import annotations

import json
from pathlib import Path

import dashboard_router
import doc_qa
import llm_router

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "worker" / "src" / "assets.json"


def build_assets() -> dict:
    return {
        "model": doc_qa.DEFAULT_MODEL,
        "max_tokens": doc_qa.MAX_ANSWER_TOKENS,
        "router": {
            "system": dashboard_router.system_prompt(),
            "tools": list(dashboard_router.TOOLS),
            "objectives": list(llm_router.OBJECTIVES),
            "policies": list(llm_router.POLICIES),
            "fields": list(llm_router.UNSUPPORTED_FIELDS),
        },
        "docs": {
            "system": doc_qa.SYSTEM_PROMPT,
            "sections": [{"label": s.label, "text": s.text} for s in doc_qa.index().sections],
        },
    }


def render() -> str:
    return json.dumps(build_assets(), ensure_ascii=False, indent=1) + "\n"


def main() -> None:
    ASSETS.parent.mkdir(parents=True, exist_ok=True)
    ASSETS.write_text(render(), encoding="utf-8")
    print(f"Wrote {ASSETS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
