"""Scripted pipeline stubs shared by the graph, run-steps and run-view tests.

The real nodes run; only the models and the scholar are scripted, so the
rewrite scenario is exercised exactly as the plan describes it:

- EvidenceScholar: one tier-1 paper from OpenAlex (search_papers), one
  Wikipedia page, a missing cassette for every other tool (4 tool errors
  with one search term: Semantic Scholar, arXiv, Europe PMC, CORE).
- ScriptedDraftModel(draft_plan): plan and draft; draft call n cites the
  passage named by draft_plan[n] ("wiki" or "tier1").
- ScriptedVerifyModel(support_verdicts, final_check=None): plan (the
  plan runs on the verify model), claim split, support check (the verdicts are consumed in order, then "supported"),
  relevance (yes) and the final answer check (default: nothing
  contradicted, every concept covered, relevant; ``final_check`` replaces
  that reply: a dict sent as JSON, or a string sent as is).
"""

from __future__ import annotations

import json
import re

from qa_agent.models import BaseModel

TIER1_PAPER = {
    "title": "Attention Is All You Need",
    "abstract": (
        "The Transformer uses self-attention to weigh every token against every "
        "other token in the sequence. It needs no recurrence and no convolution."
    ),
    "authors": ["Ashish Vaswani", "Noam Shazeer"],
    "publication_year": 2017,
    "doi": "10.5555/attention",
    "source": "NeurIPS",
    "cited_by_count": 100000,
}
WIKI_PAGE = {
    "title": "Attention (machine learning)",
    "abstract": (
        "Attention is a machine learning method that weighs the importance of "
        "each part of an input sequence when producing the output."
    ),
    "url": "https://en.wikipedia.org/wiki/Attention_(machine_learning)",
    "source": "wikipedia",
}
E2E_QUESTION = "what does attention do in a transformer"


class EvidenceScholar:
    """Stub scholar: one tier-1 paper from OpenAlex, one Wikipedia page,
    a missing cassette for every other tool."""

    mode = "replay"

    def __init__(self):
        self.calls: list[str] = []

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append(name)
        if name == "search_papers":
            return [dict(TIER1_PAPER)]
        if name == "search_wikipedia":
            return [dict(WIKI_PAGE)]
        raise FileNotFoundError(f"No cassette found for {name}({arguments})")


_LABEL_TIERS = {"peer": "1", "textbook": "1", "fact": "2", "preprint": "3", "background": "0"}


def _passage_ids_by_tier(user_message: str) -> dict[str, str]:
    """Map tier -> passage id from the draft prompt's passage headers.

    Accepts both header styles the draft node has used:
    "[Passage id=<id>] (Tier n, Label)" and "[Passage id=<id>] Label | Title".
    """
    out: dict[str, str] = {}
    for pid, tier in re.findall(r"\[Passage id=([a-f0-9]+)\] \(Tier (\d),", user_message):
        out[tier] = pid
    for pid, label in re.findall(r"\[Passage id=([a-f0-9]+)\] ([^|\n]+?) \|", user_message):
        key = label.strip().lower().split()[0].split("-")[0]
        tier = _LABEL_TIERS.get(key)
        if tier is not None:
            out.setdefault(tier, pid)
    return out


class ScriptedDraftModel(BaseModel):
    """Plan and draft. Each draft call cites the passage named in
    ``draft_plan`` ("wiki" or "tier1"), in order; "prunable" writes four
    tier-1 sentences, the last about unicorns (see PruningVerifyModel)."""

    def __init__(self, draft_plan: list[str]):
        self.draft_plan = list(draft_plan)
        self.calls = 0
        self.draft_messages: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        s = system.lower()
        if "research planner" in s:
            return json.dumps({"search_terms": ["transformer attention"]})
        if "research writer" in s:
            ids = _passage_ids_by_tier(user)
            target = self.draft_plan[len(self.draft_messages)]
            self.draft_messages.append(user)
            if target == "wiki":
                return f"Attention weighs the importance of each part of an input [{ids['0']}]."
            if target == "prunable":
                t1 = ids["1"]
                return (f"The Transformer uses self-attention to weigh every token [{t1}]. "
                        f"Self-attention compares every token with every other token [{t1}]. "
                        f"The Transformer needs no recurrence and no convolution [{t1}]. "
                        f"Unicorns first proposed attention in 1850 [{t1}].")
            return (
                "The Transformer uses self-attention to weigh every token against "
                f"every other token [{ids['1']}]."
            )
        raise AssertionError(f"draft model got an unexpected prompt: {system[:60]!r}")

    def name(self) -> str:
        return "scripted-draft"


class ScriptedVerifyModel(BaseModel):
    """Claim split (one fact claim per cited sentence), support check and
    relevance (yes). ``support_verdicts`` are consumed one per support
    check, then every later check is "supported" with a real span, so a
    test can make the first draft fail and the rewrite pass."""

    def __init__(self, support_verdicts: list[str] | None = None, final_check: dict | str | None = None):
        self.calls = 0
        self.support_verdicts = list(support_verdicts or [])
        self.final_check = final_check
        self.final_check_messages: list[str] = []

    def generate(self, system: str, user: str) -> str:
        self.calls += 1
        s = system.lower()
        if "research planner" in s:
            return json.dumps({"search_terms": ["transformer attention"]})
        if "final answer judge" in s:
            self.final_check_messages.append(user)
            if self.final_check is not None:
                return self.final_check if isinstance(self.final_check, str) else json.dumps(self.final_check)
            concepts = re.findall(r"(?m)^C(\d+)\. ", user)
            return json.dumps({"contradictions": [],
                               "coverage": [{"concept": int(n), "covered": True} for n in concepts],
                               "relevant": True, "relevance_score": 0.9})
        if "claim splitter" in s:
            if "[" not in user:  # a text without markers: one claim
                return json.dumps({"claims": [{"claim": user.strip(), "passage_ids": [], "kind": "fact"}]})
            sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", user) if x.strip()]
            return json.dumps({"claims": [
                {"claim": x, "passage_ids": re.findall(r"\[([a-f0-9]+)\]", x), "kind": "fact"}
                for x in sentences
            ]})
        if "verification judge" in s:
            passage = user.split("Passage:", 1)[1].strip()
            verdict = self.support_verdicts.pop(0) if self.support_verdicts else "supported"
            span = " ".join(passage.split()[:6]) if verdict == "supported" else ""
            return json.dumps({"verdict": verdict, "span": span})
        if "relevance judge" in s:
            return json.dumps({"relevant": True, "score": 0.9})
        raise AssertionError(f"verify model got an unexpected prompt: {system[:60]!r}")

    def name(self) -> str:
        return "scripted-verify"


class PruningVerifyModel(ScriptedVerifyModel):
    """ScriptedVerifyModel whose support check (single or batched) finds
    every claim except one mentioning unicorns, so a "prunable" draft fails
    on one sentence that pruning can drop."""

    def generate(self, system: str, user: str) -> str:
        if "verification judge" not in system.lower():
            return super().generate(system, user)
        self.calls += 1
        head, passage = user.split("Passage:", 1)
        span = " ".join(passage.split()[:6])

        def verdict(claim: str) -> dict:
            bad = "unicorn" in claim.lower()
            return {"verdict": "not_found" if bad else "supported", "span": "" if bad else span}

        if head.startswith("Claims:"):
            numbered = re.findall(r"(?m)^(\d+)\. (.*)$", head)
            return json.dumps({"results": [dict(verdict(c), claim_index=int(n)) for n, c in numbered]})
        return json.dumps(verdict(head))


# The cassette-backed question that ends "answered" with MockModel in replay
# mode (tests/replay/cassettes).
REPLAY_QUESTION = "backpropagation gradient descent deep learning"


def record_replay_run(store, index, prompt_store, question: str = REPLAY_QUESTION,
                      model_name: str = "page-test") -> str:
    """One real iter_pipeline run with MockModel and the replay cassettes
    (no network); returns the run id. Page tests open it with ?run=."""
    from qa_agent.graph import iter_pipeline
    from qa_agent.harness.replay import ReplayableServer
    from qa_agent.models import MockModel
    from qa_agent.servers.scholar import server

    model = MockModel(model_name)
    final = None
    for event in iter_pipeline(question, model, ReplayableServer(server, mode="replay"), store, index,
                               prompt_store, verify_model=model):
        if event[0] == "final":
            final = event
    assert final is not None
    return final[1]["run_id"]


# --- an older prompt version for a test ---------------------------------------
#
# The code seeds only the current version of each prompt (prompts._DEFAULTS),
# and PromptStore.add_version only numbers upwards. A test of a mechanism
# that needs an older version (activate it, override to it, Langfuse serving
# it, the contract check) inserts one with insert_prompt_version, as an
# existing database would hold it.

# Routes MockModel to its plan handler ("search terms"); has no "safety"
# field, so it fails prompts.PROMPT_CONTRACTS["plan"].
OLD_PLAN_TEXT = (
    "You are a planner from an earlier version. Reply with JSON holding one "
    'key "search_terms": a list of 1-3 search terms for the question.'
)
# Routes MockModel to its draft handler ("research writer"); lacks the
# answer-first opening of prompts.PROMPT_CONTRACTS["draft"].
OLD_DRAFT_TEXT = (
    "You are a research writer from an earlier version. Draft a short answer "
    "from the passages and cite each one as [passage id]."
)


def insert_prompt_version(prompt_store, name: str, version: int, text: str) -> None:
    """Insert an inactive (name, version, text) row straight into the prompts
    table of a PromptStore (or of the store behind a PromptView)."""
    conn = getattr(prompt_store, "_store", prompt_store)._conn
    conn.execute(
        "INSERT INTO prompts (name, version, text, active) VALUES (?, ?, ?, 0)",
        (name, version, text),
    )
    conn.commit()
