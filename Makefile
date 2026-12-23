PYTHON ?= python3
PORT ?= 8767

.PHONY: serve check test verify fetch runtime rebuild pipeline eval eval-docs eval-router-dev eval-router-holdout worker-assets eval-dashboard-dev eval-dashboard-holdout

serve:
	$(PYTHON) -m http.server $(PORT) --bind 127.0.0.1 --directory app

check:
	$(PYTHON) -m py_compile src/*.py

test:
	$(PYTHON) -m unittest discover -s tests -v

verify: check test

eval:
	ZAP_DOC_QA_OFFLINE=1 $(PYTHON) src/assistant_eval.py --label routing
	ZAP_DOC_QA_OFFLINE=1 $(PYTHON) src/assistant_eval.py --label routing_holdout --fixture tests/fixtures/assistant_eval_holdout.json

eval-docs:
	$(PYTHON) src/assistant_eval.py --label docs_full --doc-mode full --judge --show none
	$(PYTHON) src/assistant_eval.py --label docs_rag --doc-mode rag --judge --show none
	$(PYTHON) src/assistant_eval.py --label docs_full_holdout --doc-mode full --judge --show none --fixture tests/fixtures/assistant_eval_holdout.json
	$(PYTHON) src/assistant_eval.py --label docs_rag_holdout --doc-mode rag --judge --show none --fixture tests/fixtures/assistant_eval_holdout.json
	ZAP_DOC_QA_OFFLINE=1 $(PYTHON) src/assistant_eval.py --label docs_none --show none
	ZAP_DOC_QA_OFFLINE=1 $(PYTHON) src/assistant_eval.py --label docs_none_holdout --show none --fixture tests/fixtures/assistant_eval_holdout.json
	$(PYTHON) src/assistant_eval.py --compare

# Step 2: tune the LLM router on the development set only; score the held-out set once, after the prompt is frozen.
eval-router-dev:
	$(PYTHON) src/assistant_eval.py --label router_llm --router llm --judge --show failures

eval-router-holdout:
	$(PYTHON) src/assistant_eval.py --label router_llm_holdout --router llm --judge --show failures --fixture tests/fixtures/assistant_eval_holdout.json
	$(PYTHON) src/assistant_eval.py --compare-routers

fetch:
	$(PYTHON) src/fetch_data.py

runtime:
	$(PYTHON) src/export_runtime_bundle.py

rebuild: check
	$(PYTHON) src/build_features.py
	$(PYTHON) src/target_model_experiments.py
	$(PYTHON) src/feature_experiments.py
	$(PYTHON) src/model_weekly_passers.py
	$(PYTHON) src/generate_dashboard.py

pipeline: fetch rebuild

# Step 3: prompts and documentation sent by the Cloudflare Worker (checked by make verify).
worker-assets:
	$(PYTHON) src/build_worker_assets.py

# Dashboard model router: tune on the development set only; score the held-out set once, after freezing.
eval-dashboard-dev:
	$(PYTHON) src/assistant_eval.py --label dashboard_llm --router llm --surfaces dashboard --show failures

eval-dashboard-holdout:
	$(PYTHON) src/assistant_eval.py --label dashboard_llm_holdout --router llm --surfaces dashboard --show failures --fixture tests/fixtures/assistant_eval_holdout.json
