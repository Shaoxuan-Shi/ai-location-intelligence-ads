"""Documentation question answering for the bounded assistant.

Two context strategies share one prompt so they can be compared fairly:

* ``full``: every documentation section is placed in the prompt.
* ``rag``: a BM25 retriever selects the top three sections first.

Guarantees, whatever the language model writes:

* Answers cite section labels such as ``model_card.md › Risks``; a citation
  that was not in the prompt is dropped.
* Every number in an answer must appear in the sections it cites, otherwise
  the answer is withheld and the related sections are returned instead.
* Without ``ANTHROPIC_API_KEY`` or when the API fails, nothing is generated;
  the caller receives the related sections only.

Numbers about locations never come from here: estimates and shortlists stay
with the deterministic tools in ``runtime_engine`` and ``shortlist``.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any, Callable
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DOC_FILES = [
    ROOT / "README.md",
    ROOT / "docs" / "architecture.md",
    ROOT / "docs" / "methodology.md",
    ROOT / "docs" / "model_card.md",
    ROOT / "docs" / "results_summary.md",
    ROOT / "docs" / "self_review.md",
]
# Sections about evaluating the assistant itself are not facts about the model; keeping them
# out stops the assistant's own scores from changing what it retrieves and answers.
EXCLUDED_H2 = {"Assistant Evaluation"}
DEFAULT_MODEL = "claude-haiku-5-5"
API_URL = "https://api.anthropic.com/v1/messages"
RAG_TOP_K = 3
MAX_ANSWER_TOKENS = 2048
RETRY_STATUSES = {429, 500, 502, 503, 504, 529}

STOPWORDS = set(
    """a an and are as at be been but by can could did do does for from has have how i if in into is it its
    me my no not of on or our should so than that the their them then there these this those to was we were
    what when where which who why will with would you your about after before also any each more most other
    some such use used using""".split()
)

SYSTEM_PROMPT = """You answer questions about the Amsterdam OOH Location Intelligence project using only the documentation sections provided.

Rules:
1. Use only facts stated in the sections. Do not add outside knowledge.
2. Every number you write must appear in a section you cite.
3. Cite the sections you used by their exact label.
4. If the sections do not answer the question, set "answerable" to false and leave "answer" empty.
5. Never estimate traffic, prices, ROI or other values yourself.
6. Write in English, at most 120 words, plain sentences. For a broad question, summarise the main points and leave out detail rather than going over the limit.

Return only a JSON object, with no text before or after it: {"answerable": true or false, "answer": "...", "citations": ["label", ...]}"""


@dataclass(frozen=True)
class Section:
    label: str
    heading: str
    text: str


class DocQAError(RuntimeError):
    """The language model could not be reached or returned an unusable reply."""


LLM = Callable[[str, list[dict[str, Any]]], str]


def _clean_heading(raw: str) -> str:
    heading = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", raw.strip("# ").strip())
    return heading.replace("→", "").strip()


def load_sections(files: list[Path] | None = None) -> list[Section]:
    """Split each Markdown file at its #, ## and ### headings."""
    sections: list[Section] = []
    for path in files or DOC_FILES:
        heading = path.stem
        h2 = ""
        lines: list[str] = []
        in_code = False

        def flush() -> None:
            text = "\n".join(line for line in lines if not line.startswith("![")).strip()
            if text and h2 not in EXCLUDED_H2:
                sections.append(Section(f"{path.name} › {heading}", heading, text))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("```"):
                in_code = not in_code
            if not in_code and re.match(r"#{1,3} ", line):
                flush()
                heading, lines = _clean_heading(line), []
                if not line.startswith("###"):
                    h2 = heading
            else:
                lines.append(line)
        flush()
    return sections


def tokenize(text: str) -> list[str]:
    tokens = []
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if token in STOPWORDS:
            continue
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


class BM25:
    """Okapi BM25 over sections; the heading is counted twice to reflect its weight."""

    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75) -> None:
        self.sections = sections
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(f"{s.heading} {s.heading} {s.text}")) for s in sections]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.avg_length = sum(self.lengths) / len(self.lengths)
        frequency = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        self.idf = {term: math.log(1 + (n - df + 0.5) / (df + 0.5)) for term, df in frequency.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for term in terms:
                tf = doc.get(term, 0)
                if tf:
                    norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_length)
                    score += self.idf[term] * tf * (self.k1 + 1) / norm
            out.append(score)
        return out

    def search(self, query: str, k: int = RAG_TOP_K) -> list[tuple[Section, float]]:
        ranked = sorted(zip(self.sections, self.scores(query)), key=lambda pair: pair[1], reverse=True)
        return [(section, score) for section, score in ranked[:k] if score > 0]


_INDEX: BM25 | None = None


def index() -> BM25:
    global _INDEX
    if _INDEX is None:
        _INDEX = BM25(load_sections())
    return _INDEX


def related_sections(question: str, k: int = RAG_TOP_K) -> list[dict[str, str]]:
    """Deterministic pointers used for refusals and fallbacks; no model call."""
    return [{"label": section.label, "excerpt": excerpt(section.text)} for section, _ in index().search(question, k)]


def excerpt(text: str, limit: int = 280) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[: limit - 1].rsplit(" ", 1)[0] + "…"


def format_context(sections: list[Section]) -> str:
    return "\n\n".join(f'<section label="{s.label}">\n{s.text}\n</section>' for s in sections)


def numbers_in(text: str) -> set[str]:
    found = set()
    for raw in re.findall(r"\d+(?:[.,]\d+)*", text):
        value = raw.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+", raw) else raw
        found.add(value.rstrip("."))
    return found


def grounding_check(answer: str, cited: list[Section]) -> dict[str, Any]:
    allowed = set().union(*(numbers_in(s.text) for s in cited)) if cited else set()
    used = sorted(numbers_in(answer))
    missing = [value for value in used if value not in allowed]
    return {"passed": not missing, "numbers_checked": used, "unsupported_numbers": missing}


def anthropic_llm(model: str | None = None, api_key: str | None = None, timeout: float = 45.0) -> LLM:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if os.environ.get("ZAP_DOC_QA_OFFLINE") == "1":
        raise DocQAError("ZAP_DOC_QA_OFFLINE=1 disables model calls")
    if not key:
        raise DocQAError("ANTHROPIC_API_KEY is not set")
    chosen = model or os.environ.get("ZAP_DOC_QA_MODEL", DEFAULT_MODEL)

    def call(system: str, content: list[dict[str, Any]]) -> str:
        body = {
            "model": chosen,
            "max_tokens": MAX_ANSWER_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": content}],
        }
        request = urllib.request.Request(
            API_URL,
            data=json.dumps(body).encode("utf-8"),
            headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            method="POST",
        )
        payload: dict[str, Any] = {}
        for attempt in range(2):  # one retry for overload, rate limit, or a dropped connection
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:300]
                if attempt == 0 and error.code in RETRY_STATUSES:
                    time.sleep(3)
                    continue
                raise DocQAError(f"API error {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == 0:
                    time.sleep(3)
                    continue
                raise DocQAError(f"API unreachable: {error}") from error
        if payload.get("stop_reason") == "max_tokens":
            raise DocQAError("Model reply was cut off at the token limit")
        return "".join(block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text")

    call.model = chosen  # type: ignore[attr-defined]
    return call


def parse_reply(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise DocQAError("Model reply contained no JSON object")
    try:
        reply = json.loads(match.group(0))
    except json.JSONDecodeError as error:
        raise DocQAError(f"Model reply was not valid JSON: {error}") from error
    return {
        "answerable": bool(reply.get("answerable")),
        "answer": str(reply.get("answer") or "").strip(),
        "citations": [str(label) for label in reply.get("citations") or []],
    }


def context_for(question: str, mode: str) -> list[Section]:
    if mode == "full":
        return index().sections
    if mode == "rag":
        return [section for section, _ in index().search(question, RAG_TOP_K)]
    raise ValueError(f"Unknown doc QA mode: {mode}")


def answer_question(question: str, mode: str = "full", llm: LLM | None = None) -> dict[str, Any]:
    """Return a doc_answer, or a no_answer result carrying related sections.

    no_answer reasons: no_api_key, api_error, not_in_docs, ungrounded.
    """
    related = related_sections(question)
    base = {"mode": mode, "related_sections": related}
    try:
        llm = llm or anthropic_llm()
    except DocQAError:
        return {"status": "no_answer", "reason": "no_api_key", **base}

    sections = context_for(question, mode)
    content: list[dict[str, Any]] = [{"type": "text", "text": f"<documentation>\n{format_context(sections)}\n</documentation>"}]
    if mode == "full":
        content[0]["cache_control"] = {"type": "ephemeral"}
    content.append({"type": "text", "text": f"Question: {question}"})
    reply = None
    for attempt in range(2):  # one retry when the reply is cut off or is not a JSON object
        try:
            reply = parse_reply(llm(SYSTEM_PROMPT, content))
            break
        except DocQAError as error:
            if attempt == 1:
                return {"status": "no_answer", "reason": "api_error", "detail": str(error), **base}

    by_label = {section.label: section for section in sections}
    cited = [by_label[label] for label in dict.fromkeys(reply["citations"]) if label in by_label]
    if not reply["answerable"] or not reply["answer"]:
        return {"status": "no_answer", "reason": "not_in_docs", **base}
    grounding = grounding_check(reply["answer"], cited)
    if not cited or not grounding["passed"]:
        # The failing numbers stay out of detail: detail reaches agents, and these numbers are unsupported.
        detail = "no valid citation" if not cited else "the draft used numbers not found in its cited sections"
        return {
            "status": "no_answer",
            "reason": "ungrounded",
            "detail": detail,
            "grounding": grounding,
            "draft": reply["answer"],
            "draft_citations": [s.label for s in cited],
            "unsupported_numbers": grounding["unsupported_numbers"],
            **base,
        }
    return {
        "status": "answered",
        "mode": mode,
        "model": getattr(llm, "model", "custom"),
        "answer": reply["answer"],
        "citations": [{"label": s.label, "excerpt": excerpt(s.text)} for s in cited],
        "context_labels": [s.label for s in sections] if mode == "rag" else "all",
        "grounding": grounding,
    }
