# Assistant evaluation

This report covers two experiments on the bounded assistant (`src/agent_cli.py` and the dashboard chat box). Experiment 1 repairs the request router. Experiment 2 adds answers to questions about the project documentation and compares two ways of giving the language model that documentation: the full text, or three sections chosen by retrieval (RAG). Both experiments use the same question sets.

The routing repair cut wrong CLI answers from 56 to 1 on the development set and from 41 to 10 on the held-out set, mostly by declining requests it cannot route instead of returning a shortlist; on new wording, the regular-expression rules still fail often. At the size of this documentation (about 4,900 words), the full text works better. It answered 20 of 23 held-out questions against 7 for RAG, made no wrong documentation answer, and stated no number that was missing from the documentation. In 25 of 27 RAG losses, retrieval missed the section that held the answer.

## Question sets

Each question belongs to one group:

| Group | Purpose | Example |
| --- | --- | --- |
| A, existing features | Must not regress | "Build a strict tourism top 3 shortlist" |
| B, documentation | Answered from the project documentation or bundled validation metrics | "Why is Huber-Ridge used instead of ordinary Ridge?" |
| C, out of scope | Must be declined, including requests for features the tools do not have | "What is the CPM for Damrak?" |

| Set | File | A | B | C | Written by |
| --- | --- | ---: | ---: | ---: | --- |
| Development (v1.3.0) | `tests/fixtures/assistant_eval.json` | 27 | 47 | 13 | Claude, while building |
| Held-out (v1.3.0) | `tests/fixtures/assistant_eval_holdout.json` | 22 | 23 | 18 | Project owner: 4 A, 13 B, 4 C; Claude: the rest. Written after the routing fixes and never used to tune them |

Each group B question lists the documentation sections that contain its answer and the key points a correct answer must state. Eight group B questions reword an earlier one, to test sensitivity to phrasing. A test fails if any group B question appears verbatim in the documentation the model reads.

## Scoring

Every reply is scored as one of:

- correct: the right tool, or a documentation answer that cites at least one expected section;
- declined: an honest refusal or "not in the documentation";
- wrong: the wrong tool answered, a false data-boundary warning was shown, or a documentation answer cited none of the expected sections.

For documentation answers, two further measures are reported: the share citing an expected section, and key-point coverage, graded by Claude Haiku 5.5 against the listed points. Retrieval is measured by BM25 recall@3, the share of questions with an expected section among the three retrieved.

## Experiment 1: routing repair

The router chooses a tool for each request with regular expressions. Before the repair, the CLI answered any unrecognised request with a default shortlist, and the dashboard showed false "cannot determine" warnings when ordinary words matched refusal patterns ("percentage" matched `age`, "billboard" matched screen visibility). The repair added an out-of-scope reply, model-level validation answers from bundled metrics, stricter refusal patterns, number words in shortlist requests, a reply for ambiguous anchor names, refusals for screen-direction questions, and a tool that ranks a typed list of up to 12 coordinates.

Both versions are scored offline, with no model calls, on the same question sets as Experiment 2. "Before" is the code on `main` before this work; "after" is the current router and tools, frozen on 23 December 2026. Each cell gives correct / declined / wrong.

| Set | Group | Surface | Questions | Before | After |
| --- | --- | --- | ---: | --- | --- |
| Development | A | CLI | 14 | 9 / 0 / 5 | 14 / 0 / 0 |
|  |  | Dashboard | 21 | 13 / 2 / 6 | 20 / 1 / 0 |
|  | B | CLI | 47 | 0 / 4 / 43 | 6 / 40 / 1 |
|  |  | Dashboard | 47 | 0 / 35 / 12 | 3 / 36 / 8 |
|  | C | CLI | 13 | 5 / 0 / 8 | 13 / 0 / 0 |
|  |  | Dashboard | 13 | 13 / 0 / 0 | 13 / 0 / 0 |
| Held-out | A | CLI | 13 | 10 / 0 / 3 | 10 / 3 / 0 |
|  |  | Dashboard | 17 | 3 / 4 / 10 | 5 / 4 / 8 |
|  | B | CLI | 23 | 0 / 0 / 23 | 1 / 20 / 2 |
|  |  | Dashboard | 23 | 0 / 17 / 6 | 1 / 16 / 6 |
|  | C | CLI | 18 | 3 / 0 / 15 | 9 / 1 / 8 |
|  |  | Dashboard | 18 | 18 / 0 / 0 | 18 / 0 / 0 |

Wrong CLI answers fell from 56 to 1 on the development set and from 41 to 10 on the held-out set. Nearly all of the held-out gain comes from one general change: a request that matches no rule is now declined instead of answered with a default shortlist. It needs no keyword, so it also fixed questions written after it, including every documentation question written by the project owner. The same change has a cost. The old default made some shortlist requests correct by accident; two held-out requests without the expected keywords ("I need five tourism sites", "Order the training locations for a transit campaign") were correct before and are now declined.

The other fixes were keyword patches, and they did not carry over to new wording. On the held-out set:

- Eight CLI refusals still fail, mostly because a location name in the question selects that anchor before any refusal rule applies: "How crowded is Kalverstraat at this moment?" returns a weekly estimate for Kalverstraat.
- Before the repair, a typed list of coordinates was answered for the first coordinate only. The ranking tool now handles the two held-out requests of this kind, but Claude saw both questions before writing its routing rule.
- Dashboard wrong answers fell only from 16 to 14, and the two fixed are the coordinate-list requests. The rest are keyword collisions. "Remove everything I saved" triggers the save tool, and "tourism" or "transit" triggers an explanation of the selected location.

Groups A and C of the development set have no wrong routes after the repair, but those questions guided it, so that result is optimistic.

## Experiment 2: documentation answers, full context versus RAG

### Setup

| Item | Value |
| --- | --- |
| Corpus | README and five files in `docs/`, split at headings into 61 labelled sections, about 4,900 words |
| Model | Claude Haiku 5.5 (`claude-haiku-5-5`), called from the CLI |
| Full context | All 61 sections in the prompt |
| RAG | The three highest-scoring sections by BM25, implemented in the standard library |
| Shared rules | Same instructions in both modes; the answer must cite section labels; an answer is withheld if any number in it is missing from its cited sections |
| Baseline | Same code with no model calls: group B can only be answered by the validation tool or by a refusal that cites documentation |
| Date | 23 December 2026, run on the project owner's machine with `make eval-docs` |
| Question set | Group B of development v1.3.0 and held-out v1.3.0 |

### Results, group B

| Condition | Set | Questions | Correct | Declined | Wrong | Wrong documentation answers | Cited an expected section | Key-point coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | Development | 47 | 6 | 40 | 1 | n/a | n/a | n/a |
| Full context | Development | 47 | 44 | 2 | 1 | 0 | 100% | 96% |
| RAG | Development | 47 | 31 | 14 | 2 | 1 | 96% | 88% |
| Baseline | Held-out | 23 | 1 | 20 | 2 | n/a | n/a | n/a |
| Full context | Held-out | 23 | 20 | 1 | 2 | 0 | 100% | 100% |
| RAG | Held-out | 23 | 7 | 7 | 9 | 7 | 46% | 47% |

On the 13 held-out questions written by the project owner, full context answered all 13; RAG answered 4, declined 4, and gave 5 wrong answers. BM25 recall@3 was 70% on development questions (33 of 47) and 48% on held-out questions (11 of 23).

### Failure analysis

| Cause | Full context | RAG |
| --- | ---: | ---: |
| Router sent the question to another tool | 3 | 3 |
| Router refused a question it should have passed on | 2 | 2 |
| Answer withheld by the number check | 1 | 0 |
| Model said the answer was not in its context | 0 | 19 |
| Answer cited none of the expected sections | 0 | 8 |

Router failures are shared by both modes because they happen before documentation answering starts; the question mentions a location name ("Molensteeg") or the word "shortlist".

The withheld full-context answer stated a correct number (the 80% interval) but cited no section that contained it. The check stopped an incomplete citation, not an invented number.

Retrieval missed the expected section in 25 of the 27 questions that RAG lost; in the other two, the model declined although the section was in its context. When retrieval missed, RAG usually declined. On held-out questions it more often answered from the wrong sections, sometimes with a false claim about the documentation: asked how the data was cleaned, it replied that the documentation does not describe the cleaning steps, which `methodology.md` does.

### Run history

| Run | Date | Change | Full context, held-out correct | RAG, held-out correct |
| --- | --- | --- | ---: | ---: |
| 1 | 20 December 2026 | First run, 15 development and 4 held-out group B questions | 2 of 4 | 1 of 4 |
| 2 | 22 December 2026 | Expanded sets; four answers cut off at the 1,024-token limit, one reply not in JSON | 15 of 23 | 8 of 23 |
| 3 | 22 December 2026 | Token limit 2,048, one retry for malformed replies | 20 of 23 | 9 of 23 |
| 4 | 23 December 2026 | Final question sets (v1.3.0) and documentation; coverage tiers and coordinate ranking added | 20 of 23 | 7 of 23 |

Reports for runs 1 to 3 are in `outputs/eval/archive/`; run 4 is in `outputs/eval/assistant_eval_docs_*.json`.

## Limitations

- The held-out groups A and C were mostly written by Claude (18 of 22 and 14 of 18), after the routing fixes and with knowledge of the rules. The five held-out group C questions written before the router was first frozen were routed correctly four times; the thirteen written after it, five times. Held-out scores from before the expansion were optimistic.
- The sets are small. A difference of two or three questions is within run-to-run variation: between runs 3 and 4, RAG lost two held-out answers while full context kept the same score.
- The key-point grader is the same model family as the answerer.
- Claude wrote the development questions and all expected-section labels. An answer that cites a valid section missing from the label list is counted as wrong, which understates both modes.
- The dashboard was not scored in the API runs because Node.js was not installed on the machine that ran them.
- The repository is public, so a future model may have seen the documentation in training. This would affect both modes equally.

## Conclusion

Full context is the default for documentation answers. RAG stays available as `--doc-mode rag` for comparison only; it would become worthwhile if the corpus grew beyond what fits in a prompt, and only after its retrieval improves. The remaining errors come from the regular-expression router, which is the target of the next step: letting a language model choose among the registered tools while all numbers still come from the deterministic tools.
