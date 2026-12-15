"""Onboarding exam — does an agent really know the documents it was given?

An agent's owner gives it documents (agent_preset: its knowledge/ folder,
read for rules and skills, or only kept to search). The exam checks what it
does with them, as its users would find out:

- **writing** — sections of its documents (all, or the ones picked) are
  sampled, never the whole of them: every document gets a share, each from
  the parts the setup read and the parts it didn't, leaning to sections that
  tell it what to do (agent_preset_select.instructive) and to a focus when
  one is given. The agent's own model writes one question per section with
  the answer the section gives: an ``ask`` ("what's our refund window?")
  or, from the sections with rules, a ``situation`` ("a customer wants a
  refund on day 40 — what do you reply?"), which only goes right when the
  rule reaches it without being told to look;
- **asking** — each question goes to the agent through its real chat, a
  fresh private session each, which keeps nothing in its memory and can't
  send or change anything; what it looked up on the way is kept with its
  answer;
- **grading** — each answer is judged against its section, and a wrong one
  gets a cause from what the agent did: it didn't look, it looked in the
  wrong place, it found the section and still got it wrong, or it made
  things up.

An exam is kept per agent (``exams/`` in its folder, outside its workspace)
and can be run again — the same questions, the model it has now — so a new
document, a fact taught, or a model switch shows in the score. Each answer
the exam wanted can be taught to it: the answer as a fact from that section.
A finished exam leaves its numbers in the agent's progress log
(agent_exam_progress), and exams can run one after another, taught between
them (agent_exam_loop).

    GET    /fd/agent-exam/{slug}                 its exams, the running one, what one costs
    POST   /fd/agent-exam/{slug}                 start one (size, focus, docs) or run one again (again)
    GET    /fd/agent-exam/{slug}/{id}            one exam, with its questions
    DELETE /fd/agent-exam/{slug}/{id}            stop it, or forget it
    POST   /fd/agent-exam/{slug}/{id}/continue   go on with one a restart stopped
    POST   /fd/agent-exam/{slug}/{id}/teach      teach it a question's answer, as a fact
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import random
import re
import secrets
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from captain_claw.flight_deck import agent_exam_progress as progress
from captain_claw.flight_deck import agent_idle, agent_lessons, usage_quota
from captain_claw.flight_deck import agent_knowledge as ak
from captain_claw.flight_deck import agent_preset as ap
from captain_claw.flight_deck import agent_preset_docs as pdocs
from captain_claw.flight_deck import agent_preset_outline as poutline
from captain_claw.flight_deck import agent_preset_select as psel
from captain_claw.flight_deck.auth import get_managed_user
from captain_claw.flight_deck.file_library import reply_json
from captain_claw.logging import get_logger

log = get_logger(__name__)

router = APIRouter(prefix="/fd/agent-exam", tags=["agent-exam"])

_QUESTIONS_PROMPT = Path(__file__).parent.parent / "instructions" / "agent_exam_questions_prompt.md"
_GRADE_PROMPT = Path(__file__).parent.parent / "instructions" / "agent_exam_grade_prompt.md"

# How many questions an exam asks: the person picks one.
SIZES = {"quick": 10, "standard": 25, "deep": 60, "marathon": 120}
DEFAULT_SIZE = "quick"
MAX_COUNT = SIZES["marathon"]   # the most questions an exam asks, when the person names a number
KINDS = ("ask", "situation")
VERDICTS = ("right", "partly", "wrong", "no_answer")
CAUSES = ("didnt_look", "wrong_place", "got_wrong", "made_up")
_MIN_SECTION_CHARS = 400   # a section with less has nothing to ask about
_SECTION_CHARS = 6000      # of a section, what the writer and the grader see
_WRITE_BATCH = 4           # sections one writing call takes
_GRADE_BATCH = 3           # answers one grading call takes
_SPARE = 0.2               # sections sampled over the size: the writer leaves some out
_READ_SHARE = 0.3          # a document read in part: at least this share of its questions from each side
_SITUATIONS = 0.4          # about this share are situations, from the sections with the most rules
_RULE_MIN = 2.0            # a section this instructive, at least, has a rule to apply
_NEAR = 0.4                # a section next to one picked is this much less likely to be picked too
_ASKED = 0.15              # a section an earlier exam asked about is this much less likely (avoid)
_ANSWER_CHARS = 6000       # of the agent's reply, what is kept and graded
_LOOKUP_CHARS = 1200       # of a lookup's result, what is kept to show
_MAX_TOKENS = 10_000       # a writing or grading call's answer, thinking included
_ASK_TIMEOUT = 300.0       # a question unanswered this long is stopped
_DRAIN_S = 60.0            # a stopped question: how long its turn is waited out
_KEEP = 40                 # exams kept whole per agent (their numbers stay in the progress log)
_DETAILS_MAX = 8           # details of one reply the grader lists as not in its passage
_DETAIL_NEAR = 3500        # … found elsewhere when its figures and names are this close (an exhibit and its text)
_DERIVED_NEAR = 0.01       # a reply's figure this close to a product or quotient of the question's is its arithmetic
_LISTING_PROSE = 0.2       # a section with less of its text than this outside its links is a list of them (an index)
_LISTING_LETTERS = 200     # … and one with fewer letters than this outside them (a page's menu, its footer)
_DETAIL_TRIES = 400        # places a detail's rarest part is looked at, per text
_TOP_UPS = 2               # more sections sampled, this many times, while the exam is short of its questions
# Tokens one question costs, about, before the agent's own exams say: the writer's share, the
# agent's turn (its instructions, tools and what it looks up), the grader's share.
_COST = {"writing": 1600, "asking": 30000, "grading": 2500}
_POINTS = {"right": 1.0, "partly": 0.5}
_RANK = {"right": 2, "partly": 1, "wrong": 0, "no_answer": 0}   # better or worse than last time


# ── Sampling ──────────────────────────────────────────────────────────


@dataclass
class Source:
    """A document of the agent's knowledge, as the exam samples it."""
    file: str
    title: str
    text: str
    name: str = ""                                # the name a setup gave it under ("" when none did)
    read: set[str] = field(default_factory=set)   # the keys of its sections a setup read
    all_read: bool = False
    known: bool = False                           # read tracking says which sections were read
    kb: str = ""                                  # the knowledge base it is in ("": the agent's own)


def candidates(src: Source) -> list[dict]:
    """The sections of *src* worth a question, in order: each with how much
    it tells an agent to do (``score``) and whether a setup read it (None:
    not known). A long one — a whole chapter, as a PDF's often are — is
    offered in windows of what the writer and the grader see (``at``: where
    in the section), so a question can come from any part of it, not only
    its start. Named as the outline names them (``tidy_path``)."""
    out: list[dict] = []
    for s in psel.spans(src.text):
        body = src.text[s["start"]:s["end"]].strip()
        if len(body) < _MIN_SECTION_CHARS or psel._BOILERPLATE_TITLE.search(s["title"].strip()):
            continue
        path, title = poutline.tidy_path(s["path"], s["title"])
        pieces = (psel._cuts(src.text, s["start"], s["end"], _SECTION_CHARS) if len(body) > _SECTION_CHARS
                  else [(s["start"], s["end"])])
        for a, b in pieces:
            text = src.text[a:b].strip()
            if len(text) < _MIN_SECTION_CHARS or listing(text):
                continue
            out.append({"doc": src.file, "doc_title": src.title, "doc_name": src.name, "key": s["key"],
                        **({"kb": src.kb} if src.kb else {}),
                        "title": title, "path": path, "start": a, "end": b,
                        "score": psel.instructive(text, s["title"]),
                        "read": (src.all_read or s["key"] in src.read) if src.known else None,
                        **({"at": [a - s["start"], b - s["start"]]} if len(pieces) > 1 else {})})
    return out


_IMAGE = re.compile(r"!\[[^\]]*\]\((?:<[^>]*>|[^)]*)\)")
_LINK = re.compile(r"\[([^\[\]]*)\]\((?:<[^>]*>|[^)]*)\)")


def listing(text: str) -> bool:
    """Whether *text* is a list of links — an index of articles, a reading
    list, a web page's menu or footer — rather than what the document says:
    three links or more, and nearly all a reader sees in it is their own
    text, or little but them is left. A question on one asks what a title
    or a blurb says (its word count, its date), which the agent rightly
    answers from the article itself, and is then marked as looking in the
    wrong place. A section with figures and their sources isn't one."""
    seen = _IMAGE.sub(" ", text)
    if len(_LINK.findall(seen)) < 3:
        return False
    shown = sum(ch.isalnum() for ch in _LINK.sub(lambda m: m[1], seen))
    outside = sum(ch.isalnum() for ch in _LINK.sub(" ", seen))
    return outside < max(_LISTING_LETTERS, _LISTING_PROSE * shown)


def shares(counts: list[int], n: int, weights: list[float] | None = None,
           rng: random.Random | None = None) -> list[int]:
    """*n* questions shared among documents with *counts* sections to ask
    about: by the square root of their size — a long document gets more, not
    all of them — and each one at least, while there are enough. With more
    documents than questions, which of them get one is drawn (*rng*) by
    *weights* (their size's square root when not given), not the longest
    every time: over a knowledge base of hundreds of documents, exams one
    after another would ask about the same dozen."""
    got = [0] * len(counts)
    sizes = [math.sqrt(c) for c in counts]
    total = sum(sizes) or 1.0
    left = min(n, sum(counts))
    have = [i for i, c in enumerate(counts) if c]
    if rng is not None and len(have) > left:
        draw = {i: max(0.0, (weights or sizes)[i]) for i in have}
        for _ in range(left):
            pool = [i for i in have if not got[i]]
            mass = sum(draw[i] for i in pool)
            pick = pool[0]
            if mass > 0:
                r = rng.random() * mass
                for i in pool:
                    r -= draw[i]
                    if r <= 0 and draw[i] > 0:
                        pick = i
                        break
            got[pick] = 1
        return got
    for i in sorted(range(len(counts)), key=lambda j: -sizes[j]):
        if left and counts[i]:
            got[i] += 1
            left -= 1
    while left:
        i = max((j for j in range(len(counts)) if got[j] < counts[j]),
                key=lambda j: n * sizes[j] / total - got[j])
        got[i] += 1
        left -= 1
    return got


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    for r, i in enumerate(order):
        out[i] = r / (len(values) - 1) if len(values) > 1 else 1.0
    return out


def _draw(cands: list[dict], k: int, rng: random.Random) -> list[dict]:
    """*k* of *cands* by their weight (``w``), a picked one's neighbours made
    less likely, so the questions spread over the document."""
    w = [c["w"] for c in cands]
    picked: list[int] = []
    for _ in range(min(k, len(cands))):
        total = sum(w)
        if total <= 0:
            break
        r = rng.random() * total
        i = 0
        for i, x in enumerate(w):
            r -= x
            if r <= 0 and x > 0:
                break
        picked.append(i)
        w[i] = 0.0
        for j in (i - 1, i + 1):
            if 0 <= j < len(w):
                w[j] *= _NEAR
    return [cands[i] for i in sorted(picked)]


def _pick_in(cands: list[dict], k: int, rng: random.Random) -> list[dict]:
    """*k* sections of one document: from the read and the unread parts
    both, when it was read in part, each side at least ``_READ_SHARE``."""
    read = [c for c in cands if c["read"] is True]
    unread = [c for c in cands if c["read"] is False]
    if k < 2 or not read or not unread:
        return _draw(cands, k, rng)
    least = math.ceil(k * _READ_SHARE)
    k_read = min(len(read), max(least, min(k - least, round(k * len(read) / (len(read) + len(unread))))))
    k_unread = min(len(unread), k - k_read)
    k_read = min(len(read), k - k_unread)
    return sorted(_draw(read, k_read, rng) + _draw(unread, k_unread, rng), key=lambda c: c["start"])


def sample(sources: list[Source], n: int, focus: str = "", seed: int = 0, avoid: set[str] | None = None) -> list[dict]:
    """About *n* sections to ask about (a few more: the writer leaves some
    out), every document getting a share — each weighted by how much it
    tells the agent to do and, with a *focus*, how close it is to it — and
    the most instructive of them marked ``situation``. A section in *avoid*
    (progress.section_id: asked about before) is less likely, so exams one
    after another spread over the documents."""
    rng = random.Random(seed)
    per_doc = [candidates(s) for s in sources]
    if focus.strip():
        flat = [c for cs in per_doc for c in cs]
        texts = [sources[[s.file for s in sources].index(c["doc"])].text[c["start"]:c["start"] + 800]
                 for c in flat]
        for c, f in zip(flat, psel.focus_scores(texts, focus), strict=True):
            c["focus"] = f
    for cs in per_doc:
        ranks = _ranks([c["score"] for c in cs])
        focus_ranks = _ranks([c.get("focus", 0.0) for c in cs]) if focus.strip() else None
        for i, c in enumerate(cs):
            w = 0.25 + ranks[i]
            if focus_ranks is not None:
                w = (1 - psel.FOCUS_WEIGHT) * w + psel.FOCUS_WEIGHT * (0.1 + 1.5 * focus_ranks[i])
            if avoid and progress.section_id(c) in avoid:
                w *= _ASKED
            c["w"] = w
    want = n + max(1, math.ceil(n * _SPARE))
    # A document's weight: what its sections weigh — those asked about before less (avoid).
    weights = [math.sqrt(sum(c["w"] for c in cs)) for cs in per_doc]
    picks = [p for cs, k in zip(per_doc, shares([len(cs) for cs in per_doc], want, weights, rng), strict=True)
             for p in _pick_in(cs, k, rng)]
    ranked = sorted(picks, key=lambda c: -c["score"])
    room = round(len(picks) * _SITUATIONS)
    for c in picks:
        c["kind"] = "ask"
    for c in ranked[:room]:
        if c["score"] >= _RULE_MIN:
            c["kind"] = "situation"
    for c in picks:
        c.pop("w", None)
        c.pop("focus", None)
    return picks


def _excerpt(text: str, limit: int = _SECTION_CHARS) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit].rsplit("\n", 1)[0] + "\n[…]"


def where(q: dict) -> str:
    """A question's section, as a reader finds it: document › parents › section
    (a document whose first heading is its title says it once)."""
    parts = [q["doc_title"], *q.get("path", []), q["title"]]
    return " › ".join(p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1])


def hit_place(q: dict) -> str:
    """A question's section as the knowledge tool's search names a hit's (``Doc › parents › section``)."""
    return " › ".join([q["doc_title"], *q.get("path", []), q["title"]])


# ── Writing the questions ─────────────────────────────────────────────


def writing_prompt(batch: list[dict], text_of: dict[str, str]) -> str:
    blocks = []
    for n, p in enumerate(batch, 1):
        blocks.append(f"## Section {n} — kind: {p['kind']}\nDocument: {p['doc_title']}\nWhere: {where(p)}\n\n"
                      f"{_excerpt(text_of[p['doc']][p['start']:p['end']])}")
    return "\n\n".join(blocks)


def _clean(value: Any, limit: int) -> str:
    return " ".join(str(value or "").split())[:limit]


# An answer that points at its section instead of giving it ("the three areas named in the section").
_POINTS_AT = re.compile(r"\b(?:in|from|by) the (?:section|passage|excerpt)\b|\bas (?:given|listed|named|stated|shown) "
                        r"(?:in|by)\b|\bthe exam expects\b", re.IGNORECASE)
# An answer that says its section can't be read (a picture's bytes, a garbled table): nothing to ask, and never to teach.
_UNREADABLE = re.compile(
    r"\b(?:section|passage|excerpt|text|content|material|data)\b[^.!?]{0,80}\b(?:unreadable|not readable|illegible|"
    r"garbled|corrupt(?:ed)?|encoded|base64|unavailable|not available)\b"
    r"|\b(?:unreadable|garbled|corrupt(?:ed)?|encoded|base64)[^.!?]{0,40}\b(?:section|passage|excerpt|text|content|data)\b"
    r"|\bno (?:substantive |readable |meaningful )?(?:answer|information|content) (?:can|could) be "
    r"(?:extracted|given|provided|found)\b", re.IGNORECASE)
# The name of the language a question was written in, as the writer gives it ("English", "Brazilian Portuguese").
_LANGUAGE = re.compile(r"[^\W\d_](?:[^\W\d_]|[ ()'’-]){0,39}")


def parse_questions(content: str, batch: list[dict]) -> list[dict]:
    """The writer's questions, each on its section; a section it left out,
    or answered with something unusable — nothing, an answer that only
    points at the section, which no reply can be graded against, or one
    that says the section can't be read — has none."""
    try:
        raw = reply_json(content).get("questions")
    except (ValueError, json.JSONDecodeError):
        return []
    out: list[dict] = []
    taken: set[int] = set()
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            n = int(item.get("section"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= len(batch) or n in taken:
            continue
        question, answer = _clean(item.get("question"), 1200), _clean(item.get("answer"), 2000)
        if len(question) < 8 or not answer:
            continue
        points = [p for p in (_clean(x, 200) for x in item.get("points") or [] if isinstance(x, (str, int, float)))
                  if p][:4]
        if any(_POINTS_AT.search(x) for x in (*points, answer)) or _UNREADABLE.search(answer):
            continue
        kind = str(item.get("kind") or "").strip().lower()
        language = _clean(item.get("language"), 100)   # a name, whole (_LANGUAGE): never one cut short
        p = batch[n - 1]
        taken.add(n)
        out.append({**{k: p[k] for k in ("doc", "doc_title", "doc_name", "kb", "key", "title", "path", "read", "at")
                       if k in p},
                    "kind": kind if kind in KINDS else p["kind"],
                    "question": question, "expected": answer, "points": points or [answer[:200]],
                    **({"language": language} if _LANGUAGE.fullmatch(language) else {})})
    return out


# ── Grading ───────────────────────────────────────────────────────────


def grading_prompt(batch: list[dict], text_of: dict[str, str | None]) -> str:
    blocks = []
    for n, q in enumerate(batch, 1):
        passage = text_of.get(q["id"]) or "(The section is no longer in the agent's knowledge.)"
        blocks.append(
            f"## Item {n}\nQuestion: {q['question']}\n\nPassage ({where(q)}):\n{_excerpt(passage)}\n\n"
            f"Expected answer: {q['expected']}\nPoints:\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(q["points"], 1))
            + f"\n\nReply:\n{_excerpt(q.get('answer') or '(no reply)', _ANSWER_CHARS)}")
    return "\n\n".join([*blocks, why_language(batch)])


def why_language(batch: list[dict]) -> str:
    """The grading call's last line: the language each ``why`` is written
    in — its question's, as the writer named it — said outright, since
    "the question's language" alone lets a grader drift into another. A
    question written before the writer named it (an earlier exam asked
    again) is left to its own language."""
    names = [str(q.get("language") or "").strip() for q in batch]
    if not any(names):
        return "Write each `why` in the language its question is written in."
    if all(names) and len({n.casefold() for n in names}) == 1:
        return f"Write every `why` in {names[0]}."
    return "Write each `why` in its question's language: " + "; ".join(
        f"item {n} in {name or 'the language its question is written in'}" for n, name in enumerate(names, 1)) + "."


def _texts(value: Any, limit: int, most: int) -> list[str]:
    return [t for t in (_clean(x, limit) for x in value or [] if isinstance(x, (str, int, float))) if t][:most]


def _normal(text: str) -> str:
    """*text* as quotes are compared: case, markdown, quote marks and dashes aside."""
    text = text.casefold().translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "—": "-", "–": "-",
                                                    "\u2011": "-", "\u00a0": " ", "\u2060": ""}))
    return " ".join(re.sub(r"[*_`>#]|\\(?=\W)", " ", text).split())


def in_passage(quote: str, passage: str) -> bool:
    """Whether *quote* is the passage's own words: each of its pieces (what
    "…" leaves out between them) there as written, or — three words or more
    — nearly all its words there in a row, as a grader quoting loosely
    writes them. Case, markdown, quote marks and dashes aside."""
    text = _normal(passage)
    words = re.findall(r"\w+", text)
    pieces = [p.strip(" \"'.,;:()") for p in re.split(r"\.{3}|…", _normal(quote))]
    pieces = [p for p in pieces if len(p) > 1]
    if not pieces:
        return False
    for piece in pieces:
        if piece in text:
            continue
        want = re.findall(r"\w+", piece)
        if len(want) < 3:
            return False
        need, m = Counter(want), len(want)
        if not any(sum((Counter(words[i:i + m]) & need).values()) >= 0.8 * m for i in range(max(1, len(words) - m + 1))):
            return False
    return True


_QUOTED = re.compile(r"[“\"]([^”\"]{3,})[”\"]|(?<![\w])['‘]([^'’]{3,}?)['’](?![\w])")


def _contradictions(value: Any, passage: str | None) -> list[str]:
    """What the reply says that the passage says otherwise, each as "<the
    reply's words> — the passage: “<its words>”". Given the *passage*, only
    those that show words of it (in_passage): a grader naming what the reply
    adds, or noting that a point is fine after all, has none to show. One
    written as plain text counts when a phrase of three words or more it
    quotes is the passage's."""
    out: list[str] = []
    for x in value or []:
        if isinstance(x, dict):
            said, against = _clean(x.get("reply"), 160), _clean(x.get("passage"), 200)
            if passage is not None and not (against and in_passage(against, passage)):
                continue
            text = f"{said} — the passage: “{against}”" if said and against else said or against
        elif isinstance(x, (str, int, float)):
            text = _clean(x, 200)
            if passage is not None and not any(len(q.split()) >= 3 and in_passage(q, passage)
                                               for m in _QUOTED.finditer(text) for q in m.groups() if q):
                continue
        else:
            continue
        if text:
            out.append(text)
    return out[:4]


def parse_grades(content: str, batch: list[dict], passages: list[str | None] | None = None) -> dict[int, dict]:
    """The grader's grades by item number (1-based); an item it left out has
    none. The grader marks each of a question's points covered or not and
    names what the reply contradicts; the verdict is worked out from that —
    every point and nothing contradicted is right, none is wrong, the rest
    partly — so its view of extra detail, or what it writes about a point,
    never decides it. A grader that gives a verdict instead is taken at it.
    Given each item's passage (*passages*), a contradiction counts only with
    the passage's words to show for it (_contradictions)."""
    try:
        raw = reply_json(content).get("grades")
    except (ValueError, json.JSONDecodeError):
        return {}
    out: dict[int, dict] = {}
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        try:
            n = int(item.get("item"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= len(batch):
            continue
        points = list(batch[n - 1].get("points") or [])
        verdict = str(item.get("verdict") or "").strip().lower().replace(" ", "_").replace("-", "_")
        covered = item.get("covered")
        contradicts = _contradictions(item.get("contradicts"), passages[n - 1] if passages else None)
        if item.get("answered") is False or verdict == "no_answer":
            verdict, missing, contradicts = "no_answer", points, []
        elif isinstance(covered, list) and covered:
            marks = [c is True or str(c).strip().lower() in ("true", "yes") for c in covered][:len(points)]
            marks += [False] * (len(points) - len(marks))   # a point it didn't mark wasn't found
            missing = [p for p, on in zip(points, marks, strict=True) if not on]
            verdict = "wrong" if not any(marks) else "right" if all(marks) and not contradicts else "partly"
        elif verdict in VERDICTS:
            missing = _texts(item.get("missing"), 200, 4)
        else:
            continue
        unsupported = _texts(item.get("unsupported"), 200, _DETAILS_MAX)
        # Made up is what its details say (settle); the grader's word only when it names none.
        out[n] = {"verdict": verdict, "made_up": item.get("made_up") is True and not unsupported,
                  "unsupported": unsupported, "missing": missing, "contradicts": contradicts,
                  "why": _clean(item.get("why"), 400)}
    return out


# ── Made up, or from elsewhere in its documents ───────────────────────

# What groups a figure's thousands: 1,850 · 1.850 · 1 850 (a space, a no-break or a thin one) · 1'850.
_GROUP_SEP = ",.\u00a0\u2009\u202f '’"
# A figure: grouped by spaces or apostrophes (1 850, 1'850; the reply's tidied text has a plain space
# where it had a no-break one), or digits with points and commas between them.
_FIGURE = re.compile(r"(?<!\d)\d{1,3}(?:[\u00a0\u2009\u202f '’]\d{3})+(?!\d)(?:[.,]\d+)*|\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W\d_][\w’'-]*")
_YEARS = re.compile(r"\b(1[89]|20)(\d\d)(s?)\s*([–—-])\s*(\d\d)(s?)\b")   # 2005–07, 1980s–90s
_COMMON = frozenset("""a an the and or but nor of in on at to for from by with as is are was were be been its it this
that these those their there than then per each about around roughly approximately over under more less most
least into onto out up down after before between during when while which who whom whose what how why""".split())


_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=(?:\d{1,2}|\d{4,})(?!\d))")
_FRACTIONS = {"½": ".5", "¼": ".25", "¾": ".75"}


def _decimals(text: str) -> str:
    """Decimals written one way: a decimal comma as a point (0,28 is 0.28 —
    a comma before three digits stays a thousands one: 3,143) and a fraction
    sign as its decimal (6½ is 6.5)."""
    text = _DECIMAL_COMMA.sub(".", text)
    return re.sub(r"(\d?)([½¼¾])", lambda m: (m[1] or "0") + _FRACTIONS[m[2]], text)


# A place in a document a reply points to — "Exhibits 27.4–27.6", "Ch. 33", "pp. 12–15" — and its numbers.
_REFERENCE = re.compile(
    r"\b(?:exhibits?|ch(?:apters?)?\.?|figs?\.|figures?|tables?|appendi(?:x|ces)|sections?|pp?\.)\s*"
    r"(\d+(?:\.\d+)?(?:\s*(?:[–—-]|,|and|&)\s*\d+(?:\.\d+)?)*)", re.IGNORECASE)


def _detail_parts(detail: str) -> tuple[list[str], list[str], list[str]]:
    """What a detail is found by: its figures (a year range's short end in
    full — 2005–07 is 2005 and 2007; decimals as _decimals writes them), its
    names (capitalised words but the first, without a possessive; not a
    short acronym, plural or not, which a reply shortens on its own: USD,
    COGS, CRPs) and its references (the numbers of the exhibits, chapters
    and pages it names). The rest is the reply's own wording."""
    refs = [n for m in _REFERENCE.finditer(detail) for n in re.findall(r"\d+(?:\.\d+)?", m[1])]
    detail = _REFERENCE.sub(" ", detail)
    detail = _decimals(_YEARS.sub(lambda m: f"{m[1]}{m[2]}{m[3]}{m[4]}{m[1]}{m[5]}{m[6]}", detail))
    figures = [f.strip(".,") for f in _FIGURE.findall(detail)]
    names = []
    for word in _WORD.findall(detail)[1:]:
        for part in re.sub(r"[’']s?$", "", word).split("-"):
            core = part[:-1] if part.endswith("s") and part[:-1].isupper() else part
            if (len(part) > 2 and part.isalpha() and part[0].isupper() and part.casefold() not in _COMMON
                    and "LATIN" in unicodedata.name(part[0], "") and not (core.isupper() and len(core) <= 4)):
                names.append(part.casefold())
    return figures, names, refs


_NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_GROUPED = re.compile(rf"([1-9]\d{{0,2}})([{_GROUP_SEP}])(\d{{3}}(?:\2\d{{3}})*)(\.\d+)?")


def _plain(figure: str) -> str:
    """A figure without its thousands separators — 1,850, 1.850, 1 850 and
    1'850 are 1850; 1,850.50 is 1850.50 (as _decimals writes 1.850,50 and
    1 850,50 too). A decimal stays one: 1.5, 0.40, 300.0."""
    m = _GROUPED.fullmatch(figure)
    return m[1] + m[3].replace(m[2], "") + (m[4] or "") if m else figure


def _part_pattern(part: str, figure: bool) -> re.Pattern:
    """A figure as itself, however a text groups its thousands (1850 as
    1,850, 1.850, 1 850 or 1'850 too — one separator all through it), 300.0
    as 300 too, and up to twelve as its word too ("from six years to four");
    or a name at the start of a word (Pepsi in PepsiCo)."""
    if not figure:
        return re.compile(rf"(?<![^\W\d_]){re.escape(part)}")
    whole = re.sub(r"\.0+$", "", _plain(part))
    digits, point, decimals = whole.partition(".")
    body = re.escape(whole)
    if digits.isdigit() and len(digits) > 3 and digits[0] != "0":
        head = len(digits) % 3 or 3
        groups = [digits[i:i + 3] for i in range(head, len(digits), 3)]
        body = (digits[:head] + f"(?P<sep>[{_GROUP_SEP}]?)" + groups[0] + "".join(f"(?P=sep){g}" for g in groups[1:])
                + re.escape(point + decimals))
    ways = [rf"(?<![\d.,]){body}(?:\.0+)?(?!\d|[.,]\d)"]
    if whole.isdigit() and int(whole) < len(_NUMBER_WORDS):
        ways.append(rf"\b{_NUMBER_WORDS[int(whole)]}\b")
    return re.compile("|".join(ways))


def found_in(detail: str, texts: list[str]) -> bool:
    """Whether *detail* (a figure or a name the grader quoted from a reply,
    with a few words of what it is about) is in one of *texts*
    (casefolded): all its figures and names within _DETAIL_NEAR characters
    of each other — an exhibit's title and its table are that far apart —
    and the exhibits and chapters it names anywhere in it (two exhibits it
    cites together can be pages apart). A detail with none of them has
    nothing to find it by. Figures a space keeps apart are one figure (1 850)
    or several ("rooms 101 102"): found either way."""
    figures, names, refs = _detail_parts(detail)
    apart = [p for f in figures for p in f.split()]
    return _found(figures, names, refs, texts) or (apart != figures and _found(apart, names, refs, texts))


def _found(figures: list[str], names: list[str], refs: list[str], texts: list[str]) -> bool:
    patterns = [_part_pattern(f, True) for f in figures] + [_part_pattern(n, False) for n in names]
    places = [_part_pattern(r, True) for r in refs]
    if not patterns and not places:
        return False
    for text in texts:
        if not all(p.search(text) for p in patterns + places):
            continue
        if not patterns:
            return True
        rarest = min(patterns, key=lambda p: len(p.findall(text)))
        for n, m in enumerate(rarest.finditer(text)):
            if n >= _DETAIL_TRIES:
                break
            window = text[max(0, m.start() - _DETAIL_NEAR):m.end() + _DETAIL_NEAR]
            if all(p.search(window) for p in patterns):
                return True
    return False


# Arithmetic: an operator between two figures ("0.40 × 4,314", "(100 + 216)"), or a chain of "=".
_CALCULATION = re.compile(r"\d\s*(?:[×*÷+−^/]|\s[-–]\s)\s*[$€£(]?\s*\d")


def checkable(detail: str) -> bool:
    """Whether *detail* has a figure, a name or a reference to check it by —
    and isn't the reply's own arithmetic ("PV = 0.40 × 4,314 = $1,725.6M"),
    which it works out rather than finds."""
    calculation = bool(_CALCULATION.search(detail)) or detail.count("=") >= 2
    return any(_detail_parts(detail)) and not calculation


_CLAUSE = re.compile(r"\s[—–]\s|;\s|\.{3}|…")   # "16% a year — double the 6½% long-run average"


def _without_given(clause: str, asked: str) -> str:
    """*clause* without the figures the question itself gives (*asked*, as
    _checked writes it): a reply working with the question's own numbers
    ("a fee of EUR 60,000", asked about €60,000) finds nothing in them."""
    if not asked:
        return clause
    for f in _detail_parts(clause)[0]:
        if _part_pattern(f, True).search(asked):
            clause = re.sub(rf"(?<![\d.,]){re.escape(f)}(?!\d|[.,]\d)", " ", clause)
    return clause


_VALUE = re.compile(r"([$€£]?)\s?(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s?"
                    r"(%|k\b|thousand\b|mn\b|m\b|million\b|bn\b|b\b|billion\b)?")
_OPERANDS = (2.0, 12.0, 100.0)   # halving or doubling, months in a year, per cent


def _values(text: str) -> list[float]:
    """The amounts in *text*: 7% as 0.07, $2k as 2000, $1.5M as 1500000."""
    out = []
    for currency, number, unit in _VALUE.findall(text.casefold()):
        v = float(number.replace(",", ""))
        if unit == "%":
            v /= 100
        elif unit in ("k", "thousand"):
            v *= 1e3
        elif unit in ("million", "mn") or (unit == "m" and currency):
            v *= 1e6
        elif unit in ("billion", "bn") or (unit == "b" and currency):
            v *= 1e9
        out.append(v)
    return out


def worked_out(clause: str, asked: str) -> bool:
    """Whether every figure *clause* adds to the question's (*asked*) is the
    reply's arithmetic on them: a product or a quotient of two of them, of
    figures it worked out so, or of 2, 12 and 100 — within _DERIVED_NEAR.
    Asked about $3k of new revenue a month at 6% cancellation, "about $100k
    at 3%" is 6% ÷ 2 and $3k ÷ 3%. A figure worked out no such way is
    checked as a fact."""
    known = set(_values(asked)) if asked else set()
    todo = [v for v in _values(clause) if v not in known]
    if not known or not todo:
        return False
    known |= set(_OPERANDS)
    grew = True
    while todo and grew:
        grew = False
        for v in list(todo):
            if any(abs(x - v) <= _DERIVED_NEAR * abs(v) for a in known for b in known for x in (a * b, a / b if b else 0)):
                known.add(v)
                todo.remove(v)
                grew = True
    return not todo


def said_in(detail: str, reply: str) -> bool:
    """Whether the reply (*reply*, as _checked writes it) says *detail* —
    one of its figures or names is in it. A detail the grader lists that the
    reply doesn't have (its own words, the example its instructions give)
    is nothing the reply made up. One with nothing to tell it by is."""
    figures, names, refs = _detail_parts(detail)
    patterns = [_part_pattern(f, True) for f in figures + refs] + [_part_pattern(n, False) for n in names]
    return not patterns or any(p.search(reply) for p in patterns)


_BUNDLE = re.compile(r",\s|\s*[()]\s*|\sand\s")


def _found_where(clause: str, corpus: dict[str, list[str]]) -> str:
    """Where *clause* is (check_details) — a list of three facts or more in
    one ("his background (20 years on X, a 30-hour first build, 30 paying
    customers)") found when each of them is, wherever: one document seldom
    holds them all."""
    where = next((w for w, texts in corpus.items() if found_in(clause, texts)), "")
    parts = [p for p in _BUNDLE.split(clause) if p.strip() and checkable(p)]
    if where or len(parts) < 3:
        return where
    wheres = [next((w for w, texts in corpus.items() if found_in(p, texts)), "") for p in parts]
    return wheres[0] if all(wheres) else ""


def check_details(details: list[str], corpus: dict[str, list[str]], asked: str = "",
                  said: str = "") -> list[dict]:
    """Each detail the grader found outside the question's passage, with
    where else it is: ``documents`` (anywhere in them), ``lessons`` (a fact
    or rule it was taught), ``looked_up`` (what its lookups returned) — or
    "" when nowhere: made up. One that joins facts (" — ", "; ", "…") is
    found when each of them is, wherever (and one listing three or more,
    _found_where). One with nothing to check it by (the reply putting what
    it read its own way, or its own arithmetic: written out, or worked from
    the question's figures) is left out — and so are the figures the
    question gives (*asked*): only what the reply adds to them is checked.
    Given the reply (*said*), so is a detail it doesn't say (said_in)."""
    out = []
    for d in details:
        if said and not said_in(d, said):
            continue
        # Its arithmetic is told by its operators while the question's figures are still in it.
        clauses = [g for c in _CLAUSE.split(d)
                   if checkable(c) and not worked_out(c, asked) and checkable(g := _without_given(c, asked))]
        if not clauses:
            continue
        wheres = [_found_where(c, corpus) for c in clauses]
        out.append({"text": d, "found": wheres[0] if all(wheres) else ""})
    return out


def _checked(text: str) -> str:
    # A converted PDF's decimal point can come out as "300 _._ 0", and 6½ as "6 [1] /2".
    text = re.sub(r"(?<=\d) _\._ (?=\d)", ".", text.casefold())
    return _decimals(re.sub(r"(?<=\d) ?\[1\] ?/ ?2\b", ".5", text))


def _corpus(srcs: list[Source], lessons: list[str], q: dict) -> dict[str, list[str]]:
    return {"documents": [_checked(s.text) for s in srcs], "lessons": [_checked(x) for x in lessons],
            "looked_up": [_checked(str(c.get("result") or "")) for c in q.get("lookups") or []]}


def _lesson_texts(slug: str) -> list[str]:
    """What the agent was taught (agent_lessons): its rules, when-to-ask and facts."""
    from captain_claw.flight_deck import server as srv

    try:
        record = json.loads((srv.DATA_DIR / slug / agent_lessons._RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [x["text"] for x in agent_lessons.from_record(record)] if isinstance(record, dict) else []


# What it looked up: the knowledge tool, or its files read some other way.
_LOOKUP_TOOLS = {"knowledge", "read", "read_file", "grep", "glob", "list_files", "search_files", "memory",
                 "semantic_search", "file_search"}


def _norm(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.casefold()).strip()


def _marks(body: str) -> list[str]:
    """A few lines of a section, distinctive enough that a result holding
    one of them holds the section."""
    lines = [ln.strip() for ln in body.splitlines()]
    lines = [ln for ln in lines if len(re.sub(r"\W", "", ln)) >= 25]
    lines.sort(key=lambda ln: -len(re.findall(r"[^\W\d_]", ln)))
    return [_norm(ln)[:80] for ln in lines[:4]]


def looked(lookups: list[dict]) -> bool:
    """Whether the agent looked anything up in its knowledge before answering."""
    for c in lookups:
        name = str(c.get("tool") or "")
        args = json.dumps(c.get("args") or {}, ensure_ascii=False)
        if name == "knowledge" or (name in _LOOKUP_TOOLS and "knowledge" in args):
            return True
    return False


def reached(q: dict, lookups: list[dict], body: str | None) -> bool:
    """Whether one of the agent's lookups got to the question's section: a
    search hit placed in it, the section opened by its title, or a result
    holding a line of it."""
    place = _norm(hit_place(q))
    marks = _marks(body or "")
    for c in lookups:
        args = c.get("args") or {}
        result = _norm(str(c.get("result") or ""))
        if place and place in result:
            return True
        asked, title = _norm(str(args.get("section") or "").split("›")[-1]), _norm(q["title"])
        if (c.get("tool") == "knowledge" and args.get("action") == "section"
                and asked and (asked == title or title.endswith(asked) or asked.endswith(title))
                and _norm(_in_doc(q, str(args.get("doc") or ""))) in (_norm(q["doc_title"]), _norm(Path(q["doc"]).stem))):
            return True
        if any(m and m in result for m in marks):
            return True
    return False


def _in_doc(q: dict, doc: str) -> str:
    """The document a lookup named, without its knowledge base ("<base>/<document>"): the question's
    base, or — for a question from the agent's own document since moved into one (kb_from_agent) — any."""
    lead = f"{q.get('kb') or ''}/"
    if q.get("kb"):
        return doc[len(lead):] if doc.casefold().startswith(lead.casefold()) else doc
    return doc.rsplit("/", 1)[-1] if "/" in doc else doc


def settle(grade: dict, details: list[dict]) -> dict:
    """A grade with its details checked (``check_details``): made up only
    when one is found nowhere — the grader sees one passage, and a figure
    from another chapter, or a fact the agent was taught, is its owner's
    too. A right answer that makes something up is only partly right; a
    partly right one with no point missing, nothing contradicted and nothing
    made up is right — the grader marked it down for detail it was told not
    to."""
    out = {**grade, "details": details}
    if details:
        out["made_up"] = any(not d["found"] for d in details)
    if out["verdict"] == "partly" and not out["missing"] and not out.get("contradicts") and not out["made_up"]:
        out["verdict"] = "right"
    if out["made_up"] and out["verdict"] == "right":
        out["verdict"] = "partly"
    return out


def cause(q: dict) -> str:
    """Why a question went wrong, from what the agent did — whether it
    ``looked`` and whether that ``found`` its section ("" when it went right)."""
    if q.get("verdict") in (None, "right"):
        return ""
    if q.get("made_up"):
        return "made_up"
    if not q.get("looked"):
        return "didnt_look"
    if not q.get("found"):
        return "wrong_place"
    return "got_wrong"


def summary(questions: list[dict]) -> dict:
    """The score — right 1, partly ½ — overall, by document, kind and
    whether the section was read, and what went wrong how often."""
    graded = [q for q in questions if q.get("verdict")]

    def score(qs: list[dict]) -> dict:
        got = sum(_POINTS.get(q["verdict"], 0.0) for q in qs)
        return {"questions": len(qs), "points": got, "pct": round(100 * got / len(qs)) if qs else None,
                "right": sum(1 for q in qs if q["verdict"] == "right")}

    by_doc: dict[str, list[dict]] = {}
    for q in graded:
        by_doc.setdefault(q["doc"], []).append(q)
    return {
        **score(graded),
        "docs": [{"doc": d, "title": qs[0]["doc_title"], **score(qs)} for d, qs in by_doc.items()],
        "kinds": {k: score([q for q in graded if q["kind"] == k]) for k in KINDS},
        "read": {"read": score([q for q in graded if q.get("read") is True]),
                 "unread": score([q for q in graded if q.get("read") is False])},
        "causes": {c: sum(1 for q in graded if q.get("cause") == c) for c in CAUSES},
        "made_up": sum(1 for q in graded if q.get("made_up")),
        # Asked again: how many went better or worse than last time.
        "changed": {"better": sum(1 for q in graded if q.get("before") in _RANK
                                  and _RANK[q["verdict"]] > _RANK[q["before"]]),
                    "worse": sum(1 for q in graded if q.get("before") in _RANK
                                 and _RANK[q["verdict"]] < _RANK[q["before"]]),
                    "compared": sum(1 for q in graded if q.get("before") in _RANK)},
    }


# ── An exam ───────────────────────────────────────────────────────────


@dataclass
class ExamJob:
    """One exam of one agent: kept in its folder (``exams/<id>.json``) after
    every question, so a restart stops it where it was — ``continue`` goes on."""
    id: str
    agent: str
    owner_id: str = ""
    owner: str = ""                 # owner_key (ap._call paces a person's calls by it)
    pause: int | None = None        # seconds between its writing and grading calls, as the person chose (ap.pause_of)
    agent_name: str = ""
    size: str = DEFAULT_SIZE
    focus: str = ""
    docs: list[str] = field(default_factory=list)   # the documents (files) it is examined on; [] — all of them
    count: int = 0                  # how many questions, when the person named a number (else its size's)
    again: str = ""                 # the exam whose questions it asks again
    loop: str = ""                  # the exam loop it is a round of (agent_exam_loop)
    round: int = 0                  # … which round
    state: str = "running"          # running | done | stopped | error
    phase: str = "writing"          # writing | asking | grading
    step: int = 0
    steps: int = 0
    model: str = ""                 # who writes, grades and answers: the agent's own model
    via: str = ""                   # agent | tiers (who wrote and graded, when the agent couldn't)
    tokens: int = 0
    cpt: float = pdocs.CHARS_PER_TOKEN
    started: float = field(default_factory=time.time)
    finished: float | None = None
    error: str = ""
    notes: list[str] = field(default_factory=list)
    waiting: dict | None = None
    questions: list[dict] = field(default_factory=list)
    summary: dict | None = None
    task: asyncio.Task | None = None
    avoid: set[str] = field(default_factory=set)   # sections asked about before, less likely now (not kept)

    _KEPT = ("id", "agent", "owner_id", "owner", "agent_name", "size", "focus", "docs", "count", "again", "loop",
             "round", "pause", "state", "phase", "step", "steps", "model", "via", "tokens", "started", "finished", "error",
             "notes", "questions", "summary")

    def view(self, questions: bool = False) -> dict:
        out = {k: getattr(self, k) for k in self._KEPT if k not in ("questions", "owner_id", "owner")}
        out["waiting"] = self.waiting
        if questions:
            out["questions"] = self.questions
        return out

    def data(self) -> dict:
        return {k: getattr(self, k) for k in self._KEPT}


_RUNNING: dict[str, ExamJob] = {}   # agent slug → its exam under way


def _folder(slug: str) -> Path:
    from captain_claw.flight_deck import server as srv
    return srv.DATA_DIR / slug / "exams"


def save(job: ExamJob) -> None:
    folder = _folder(job.agent)
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{job.id}.json.tmp"
    tmp.write_text(json.dumps(job.data(), ensure_ascii=False), encoding="utf-8")
    tmp.replace(folder / f"{job.id}.json")


def _load(slug: str, exam_id: str) -> ExamJob | None:
    if not re.fullmatch(r"[a-z0-9]{6,32}", exam_id or ""):
        return None
    try:
        data = json.loads((_folder(slug) / f"{exam_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    job = ExamJob(id=exam_id, agent=slug)
    for k in ExamJob._KEPT:
        if k in data and k not in ("id", "agent"):
            setattr(job, k, data[k])
    if job.state == "running" and _RUNNING.get(slug) is None:
        job.state = "stopped"   # Flight Deck restarted under it
    return job


def history(slug: str) -> list[ExamJob]:
    """The agent's exams, newest first."""
    folder = _folder(slug)
    jobs = [j for p in folder.glob("*.json") if (j := _load(slug, p.stem)) is not None] if folder.is_dir() else []
    return sorted(jobs, key=lambda j: -float(j.started or 0))


def _prune(slug: str) -> None:
    for old in history(slug)[_KEEP:]:
        (_folder(slug) / f"{old.id}.json").unlink(missing_ok=True)


KB_FILE = "kb:"   # a knowledge base's document, as a question names it: "kb:<id>/<file>"


async def _bases(slug: str, owner_id: str) -> list[dict]:
    """The knowledge bases attached to the agent — its owner's and those
    shared with them — (none without its owner)."""
    if not owner_id:
        return []
    from captain_claw.flight_deck import knowledge_bases as kbs

    try:
        return await kbs.attached_to(slug, owner_id)
    except Exception:
        log.warning("agent exam: couldn't read its knowledge bases", agent=slug, exc_info=True)
        return []


async def _read_sources(folder: Path, tool: Any, docs: list, by_file: dict[str, dict], prefix: str = "",
                        kb: str = "") -> list[Source]:
    out: list[Source] = []
    for d in docs:
        await asyncio.to_thread(tool.load, folder, d)
        entry = by_file.get(d.file, {})
        known, keys, everything = ak._read_marks(entry)
        if d.text.strip():
            out.append(Source(file=prefix + d.file, title=d.title, text=d.text, name=str(entry.get("doc") or ""),
                              read=keys, all_read=everything, known=known, kb=kb))
    return out


async def sources(slug: str, workspace: Path, owner_id: str = "") -> list[Source]:
    """The agent's documents with their text, and what a setup read of them —
    and, given its *owner_id*, those of the knowledge bases attached to it
    (named ``kb:<id>/<file>``), as it searches them too."""
    from captain_claw.flight_deck import knowledge_bases as kbs
    from captain_claw.flight_deck import server as srv

    folder, tool, docs = await ak._docs(workspace)
    by_file, _ = await asyncio.to_thread(ak._entries, srv.DATA_DIR / slug, workspace)
    out = await _read_sources(folder, tool, docs, by_file)
    for b in await _bases(slug, owner_id):
        kb_dir = kbs.folder_of(b["id"])
        folder, tool, docs = await ak._docs(kb_dir)
        by_file, _ = ak._record_entries(await asyncio.to_thread(kbs.read_record, kb_dir))
        out += await _read_sources(folder, tool, docs, by_file, f"{KB_FILE}{b['id']}/", b["name"])
    return out


async def exam_files(slug: str, workspace: Path, owner_id: str) -> set[str]:
    """The files an exam can be on, as ``sources`` names them (without reading them)."""
    from captain_claw.flight_deck import knowledge_bases as kbs

    _, _, docs = await ak._docs(workspace)
    files = {d.file for d in docs}
    for b in await _bases(slug, owner_id):
        _, _, docs = await ak._docs(kbs.folder_of(b["id"]))
        files |= {f"{KB_FILE}{b['id']}/{d.file}" for d in docs}
    return files


def section_text(srcs: list[Source], q: dict) -> str | None:
    """A question's section (its window, ``at``, of a long one) as the
    agent's knowledge has it now — None when the document or the section is
    gone."""
    src = next((s for s in srcs if s.file == q["doc"]), None)
    if src is None and not q.get("kb"):
        # From the agent's own document since moved into a knowledge base (kb_from_agent): the same file there.
        src = next((s for s in srcs if s.kb and s.file.endswith(f"/{q['doc']}")), None)
    if src is None:
        return None
    s = next((s for s in psel.spans(src.text) if s["key"] == q["key"]), None)
    if s is None:
        return None
    at = q.get("at")
    a, b = (int(at[0]), int(at[1])) if isinstance(at, list) and len(at) == 2 else (0, s["end"] - s["start"])
    return src.text[s["start"] + a:min(s["end"], s["start"] + b)].strip()


def cost(n: int, per_question: int = 0) -> int:
    """About what an exam of *n* questions costs, in tokens: as the agent's
    last exam spent a question (*per_question*), else as one usually does."""
    return n * (per_question or sum(_COST.values()))


def spent_per_question(jobs: list[ExamJob]) -> int:
    """What a question cost in the agent's last finished exam (0: none yet)."""
    done = next((j for j in jobs if j.state == "done" and j.questions and j.tokens), None)
    return round(done.tokens / len(done.questions)) if done else 0


# ── Running it ────────────────────────────────────────────────────────


def questions_of(job: ExamJob) -> int:
    """How many questions *job* asks: the number named, else its size's."""
    count = int(job.count or 0)
    return min(MAX_COUNT, count) if count > 0 else SIZES.get(job.size, SIZES[DEFAULT_SIZE])


def size_for(count: int) -> str:
    """The size a number of questions falls in (the smallest that holds it)."""
    return next((k for k, n in SIZES.items() if count <= n), "marathon")


def _is_json(content: str) -> bool:
    try:
        reply_json(content)
    except (ValueError, json.JSONDecodeError):
        return False
    return True


async def _write_batch(job: ExamJob, reader: dict, system: str, batch: list[dict],
                       text_of: dict[str, str]) -> list[dict]:
    """One writing call's questions. A reply that isn't the JSON asked for
    (cut short, or prose) is asked for once more; one that is, and leaves
    every section out, is the writer's answer."""
    got: list[dict] = []
    for attempt in (1, 2):
        reply = await ap._call(reader, system, writing_prompt(batch, text_of), job.owner_id, job, _MAX_TOKENS)
        got = parse_questions(reply.text, batch)
        if got or _is_json(reply.text):
            break
        log.info("agent exam: a writing call's reply couldn't be read", agent=job.agent, chars=len(reply.text),
                 attempt=attempt)
    if not got:
        log.info("agent exam: a writing call gave no questions", agent=job.agent, sections=len(batch))
    return got


async def _write(job: ExamJob, reader: dict, srcs: list[Source]) -> None:
    """The questions: sampled sections, a writing call for each few — and
    more sections sampled while it is short of them (``_TOP_UPS``)."""
    n = questions_of(job)
    seed = int(job.id[:8], 16) if re.fullmatch(r"[0-9a-f]{8}.*", job.id) else 0
    if job.docs:
        srcs = [s for s in srcs if s.file in job.docs]
        if not srcs:
            raise _ExamError("The documents picked for this exam aren't in its knowledge any more.")
    picks = await asyncio.to_thread(sample, srcs, n, job.focus, seed, job.avoid)
    if not picks:
        raise _ExamError("Its documents have no sections long enough to ask about.")
    text_of = {s.file: s.text for s in srcs}
    system = _QUESTIONS_PROMPT.read_text(encoding="utf-8")
    job.phase, job.step, job.steps = "writing", 0, 0
    written: list[dict] = []
    used: set[str] = set()
    for more in range(_TOP_UPS + 1):
        if more:
            # Short of its questions — the writer left sections out, or a call's reply couldn't be
            # read: other sections, as many as are missing (and the spare).
            again = await asyncio.to_thread(sample, srcs, n - len(written), job.focus, seed + more, job.avoid)
            picks = [p for p in again if progress.section_id(p) not in used]
            if not picks:
                break
        used |= {progress.section_id(p) for p in picks}
        batches = [picks[i:i + _WRITE_BATCH] for i in range(0, len(picks), _WRITE_BATCH)]
        job.steps += len(batches)
        for batch in batches:
            got = await _write_batch(job, reader, system, batch, text_of)
            # The same question twice (repeated text in the documents): asked once.
            seen = {_norm(q["question"]) for q in written} | {_norm(q["expected"]) for q in written}
            for q in got:
                if _norm(q["question"]) not in seen and _norm(q["expected"]) not in seen:
                    written.append(q)
                    seen |= {_norm(q["question"]), _norm(q["expected"])}
            job.step += 1
        if len(written) >= n:
            break
    if not written:
        raise _ExamError(f"{job.model or 'Its model'} couldn't write questions from its documents.")
    # The spares sampled for sections left out: drop what's over, evenly.
    rng = random.Random(len(written))
    while len(written) > n:
        written.pop(rng.randrange(len(written)))
    job.questions = [{"id": f"q{i}", **q} for i, q in enumerate(written, 1)]
    save(job)


async def _grade(job: ExamJob, reader: dict, srcs: list[Source]) -> None:
    todo = [q for q in job.questions if "answer" in q and not q.get("verdict")]
    job.phase, job.step, job.steps = "grading", 0, math.ceil(len(todo) / _GRADE_BATCH)
    system = _GRADE_PROMPT.read_text(encoding="utf-8")
    # No reply at all needs no grader: it didn't answer.
    for q in [q for q in todo if not q.get("answer")]:
        q.update(verdict="no_answer", made_up=False, missing=list(q["points"]),
                 why=q.get("error") or "It gave no answer.")
        q["cause"] = cause(q)
    todo = [q for q in todo if q.get("answer")]
    job.steps = math.ceil(len(todo) / _GRADE_BATCH)
    lessons = await asyncio.to_thread(_lesson_texts, job.agent)

    async def grade(batch: list[dict]) -> list[dict]:
        """Grade *batch* in one call; the answers it left ungraded."""
        bodies = {q["id"]: section_text(srcs, q) for q in batch}
        reply = await ap._call(reader, system, grading_prompt(batch, bodies), job.owner_id, job, _MAX_TOKENS)
        grades = parse_grades(reply.text, batch, [bodies[q["id"]] for q in batch])
        left: list[dict] = []
        for n, q in enumerate(batch, 1):
            g = grades.get(n)
            if g is None:
                left.append(q)
                continue
            q.update(settle(g, await asyncio.to_thread(check_details, g.pop("unsupported"), _corpus(srcs, lessons, q),
                                                          _checked(q["question"]), _checked(q.get("answer") or ""))))
            q["cause"] = cause(q)
        return left

    for i in range(0, len(todo), _GRADE_BATCH):
        # An answer the call left out, or a reply that couldn't be read: each graded once more, on its own.
        for q in await grade(todo[i:i + _GRADE_BATCH]):
            if await grade([q]):
                log.info("agent exam: an answer couldn't be graded", agent=job.agent, question=q.get("id"))
        job.step += 1
        save(job)


async def ask(job: ExamJob, q: dict) -> dict:
    """Ask the agent one question through its real chat — on its exam lane,
    in a fresh session that is deleted after (exam_turn: read-only, keeping
    nothing) — and return what it replied, what it looked up, its tokens
    and how long it took; ``error`` when it didn't answer."""
    import websockets

    from captain_claw import exam_turn
    from captain_claw.flight_deck import server as srv

    slug = job.agent
    if not await ap._agent_up({"agent": slug, "name": job.agent_name}, job):
        raise _ExamError(f"{job.agent_name or slug} isn't running. Switch it on and continue the exam.")
    entry = srv._load_process_registry().get(slug) or {}
    port, token = int(entry.get("web_port") or 0), str(entry.get("web_auth") or "")
    params = f"?lane={exam_turn.LANE}" + (f"&token={token}" if token else "")
    frame = {"type": "chat", "content": q["question"], "no_flow": True, "no_next_steps": True,
             "no_rephrase": True,
             "automation": {"kind": exam_turn.KIND, "mail_write": "deny", "fd_delivers": True,
                            "task": {"id": f"exam-{job.id}-{q['id']}", "name": "Onboarding exam",
                                     "mirror": False}}}
    started = time.monotonic()
    agent_idle.touch(slug)
    try:
        async with websockets.connect(f"ws://127.0.0.1:{port}/ws{params}", open_timeout=10, close_timeout=5,
                                      max_size=None) as ws:
            while True:  # its welcome, and the lane's replay, before the question
                msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=30))
                if msg.get("type") in ("replay_done", "error"):
                    break
            await ws.send(json.dumps(frame))
            try:
                reply = await asyncio.wait_for(_reply(ws), timeout=_ASK_TIMEOUT)
            except TimeoutError:
                # Stopped, and waited out: the next question must not get this one's reply.
                await ws.send(json.dumps({"type": "cancel"}))
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(_reply(ws), timeout=_DRAIN_S)
                return {"answer": "", "lookups": [], "seconds": round(time.monotonic() - started),
                        "error": f"No answer in {int(_ASK_TIMEOUT // 60)} minutes."}
    except (OSError, websockets.WebSocketException) as exc:
        raise _ExamError(f"{job.agent_name or slug} stopped answering ({exc}). Continue the exam when it's up.") from exc
    finally:
        agent_idle.touch(slug)
    if reply.get("type") != "chat_message":
        return {"answer": "", "lookups": [], "seconds": round(time.monotonic() - started),
                "error": str(reply.get("message") or "It ended its turn without a reply.")[:500]}
    report = reply.get("exam") if isinstance(reply.get("exam"), dict) else {}
    usage = report.get("usage") if isinstance(report.get("usage"), dict) else {}
    tokens = int(usage.get("total_tokens") or 0) or (
        int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0))
    lookups = [{"tool": str(c.get("tool") or ""), "args": c.get("args") if isinstance(c.get("args"), dict) else {},
                "ok": c.get("ok") is not False, "result": str(c.get("result") or "")}
               for c in report.get("lookups") or [] if isinstance(c, dict)]
    return {"answer": str(reply.get("content") or "")[:_ANSWER_CHARS], "lookups": lookups, "tokens": tokens,
            "usage": usage, "seconds": round(time.monotonic() - started)}


async def _reply(ws: Any) -> dict:
    """The turn's end on the agent's socket: its reply, the error that ended
    it, or its "ready" when it ended with neither."""
    while True:
        msg = json.loads(await ws.recv())
        kind = msg.get("type")
        if (kind == "chat_message" and msg.get("role") == "assistant") or kind == "error" or (
                kind == "status" and msg.get("status") == "ready"):
            return msg


def _kept(lookups: list[dict]) -> list[dict]:
    """The lookups as an exam keeps them: each result's start."""
    return [{**c, "result": c["result"][:_LOOKUP_CHARS]} for c in lookups]


async def _asking(job: ExamJob, srcs: list[Source]) -> None:
    todo = [q for q in job.questions if "answer" not in q]
    job.phase, job.step, job.steps = "asking", len(job.questions) - len(todo), len(job.questions)
    for q in todo:
        got = await ask(job, q)
        job.tokens += int(got.get("tokens") or 0)   # the agent's own turn (it counts it to the owner's day)
        lookups = got.pop("lookups", [])
        # Whether it looked, and found the section, is judged on what it got back
        # in full; the exam keeps each result's start.
        q.update(got, looked=looked(lookups), found=reached(q, lookups, section_text(srcs, q)),
                 lookups=_kept(lookups))
        job.step += 1
        save(job)


async def can_take_exams(job: ExamJob) -> bool:
    """Whether the agent (woken if asleep) knows an exam's turn — one started
    before it could would answer as an ordinary automated turn and keep it."""
    from captain_claw import exam_turn

    if not await ap._agent_up({"agent": job.agent, "name": job.agent_name}, job):
        raise _ExamError(f"{job.agent_name or job.agent} isn't running. Switch it on and try again.")
    caps = await agent_lessons.capabilities(job.agent)
    return caps is not None and exam_turn.CAPABILITY in caps


async def run_exam(job: ExamJob, reader: dict, workspace: Path) -> None:
    """Write the questions (unless it asks an earlier exam's again), ask
    them, grade the answers — saving as it goes."""
    try:
        srcs = await sources(job.agent, workspace, job.owner_id)
        if not srcs:
            raise _ExamError("It has no documents to be examined on. Give it some in Way of working.")
        if not await can_take_exams(job):
            raise _ExamError(f"Restart {job.agent_name or job.agent} first: it was started before it could take "
                             "an exam. Then continue the exam.")
        if not job.questions:
            await _write(job, reader, srcs)
        await _asking(job, srcs)
        await _grade(job, reader, srcs)
        ungraded = sum(1 for q in job.questions if not q.get("verdict"))
        if ungraded:
            job.notes.append(f"{ungraded} answer{'s' if ungraded != 1 else ''} couldn't be graded.")
        job.summary = summary(job.questions)
        job.state = "done"
    except asyncio.CancelledError:
        job.state = "stopped"
        raise
    except _ExamError as exc:
        job.state, job.error = "error", str(exc)
    except ap._BusyError:
        job.state, job.error = "error", (f"{job.model or 'Its model'} stayed busy for minutes (a rate limit, or "
                                         "overloaded). What's done is kept: continue it later.")
    except ap._UnreadableError as exc:
        job.state, job.error = "error", str(exc)
    except Exception as exc:
        log.warning("agent exam failed", agent=job.agent, exc_info=True)
        job.state, job.error = "error", f"The exam stopped: {exc}"
    finally:
        job.finished = time.time()
        job.waiting = None
        if job.questions and job.state != "done":
            job.summary = summary(job.questions)
        try:
            save(job)
            _prune(job.agent)
        except OSError:
            log.warning("agent exam: couldn't keep the exam", agent=job.agent, exc_info=True)
        if job.state == "done":
            try:
                await asyncio.to_thread(progress.record, job)
            except Exception:
                log.warning("agent exam: couldn't keep its progress", agent=job.agent, exc_info=True)
        if _RUNNING.get(job.agent) is job:
            _RUNNING.pop(job.agent, None)
        await _tell(job)


class _ExamError(Exception):
    """Why an exam can't go on, for the person."""


async def _tell(job: ExamJob) -> None:
    """The bell when an exam ends — not for a loop's rounds: the loop rings
    once, when it ends. Never raises."""
    if job.state not in ("done", "error") or job.loop:
        return
    name = job.agent_name or job.agent
    s = job.summary or {}
    if job.state == "done":
        kind, title = "success", f"{name}'s onboarding exam: {s.get('pct')}%"
        body = (f"{s.get('right', 0)} of {s.get('questions', 0)} answers right. "
                "Open it to see what it got wrong and why.")
    else:
        kind, title, body = "error", f"{name}'s onboarding exam stopped", job.error
    try:
        from captain_claw.flight_deck.auth import get_db
        from captain_claw.flight_deck.autonomy import _norm_user

        await get_db().add_notification(_norm_user(job.owner_id), kind, title[:200], body[:2000],
                                        ref_type="agent_exam", ref_id=job.agent)
    except Exception:
        log.debug("agent exam: bell notification failed", exc_info=True)


# ── Routes ────────────────────────────────────────────────────────────


def _place(slug: str, user: dict) -> tuple[str, dict, Path]:
    """The caller's own agent: its owner id, registry entry and workspace (404 for anyone else's)."""
    owner_id = ap._owner(user)
    entry, _, workspace = ak._place(slug, user)
    return owner_id, entry, workspace


async def _reader(owner_id: str, slug: str, entry: dict) -> dict:
    """Who writes and grades: the agent's own model — the agent answers, so
    it must be on (asleep is fine: it's woken)."""
    reader, _ = await ap.choose_reader(owner_id, slug)
    if not reader or not reader.get("agent"):
        raise HTTPException(409, f"{entry.get('name') or slug} is switched off. Switch it on first: "
                                 "it answers the exam itself.")
    return reader


def _exam(slug: str, exam_id: str) -> ExamJob:
    running = _RUNNING.get(slug)
    if running is not None and running.id == exam_id:
        return running
    job = _load(slug, exam_id)
    if job is None:
        raise HTTPException(404, "That exam isn't here any more.")
    return job


@router.get("/{slug}")
async def overview(slug: str, user: dict = Depends(get_managed_user)) -> dict:
    """The agent's exams (newest first, without their questions), the one
    under way, and what it would be examined on and what that costs."""
    from captain_claw.flight_deck import agent_exam_loop

    owner_id, entry, workspace = _place(slug, user)
    srcs = await sources(slug, workspace, owner_id)
    sections = sum(len(candidates(s)) for s in srcs)
    reader = ap.agent_reader(slug, entry) or {}
    running = _RUNNING.get(slug)
    loop = agent_exam_loop._RUNNING.get(slug)
    jobs = await asyncio.to_thread(history, slug)
    per_question = spent_per_question(jobs)
    return {
        "agent": slug, "name": str(entry.get("name") or slug),
        "exams": [j.view() for j in jobs if not running or j.id != running.id],
        "running": running.view() if running else None,
        "docs": len(srcs), "sections": sections, "model": str(reader.get("model") or ""),
        "sizes": SIZES, "cost": {k: cost(min(n, sections) or n, per_question) for k, n in SIZES.items()},
        # Each document it can be examined on, to pick from; what one question costs, for the picked.
        "materials": [{"file": s.file, "title": s.title, "sections": len(candidates(s)), **({"kb": s.kb} if s.kb else {})}
                      for s in srcs],
        "per_question": cost(1, per_question),
        # The exam loop under way (its exam is ``running`` while it asks).
        "loop": {"id": loop.id, "round": loop.round, "rounds": loop.rounds, "stage": loop.stage} if loop else None,
        "max_count": MAX_COUNT,
        # The seconds an exam waits between its writing and grading calls unless the person picks another.
        "pause": ap.default_pause(reader), "pauses": list(ap.PAUSES),
    }


class StartBody(BaseModel):
    size: str = Field(DEFAULT_SIZE, max_length=20)
    count: int = Field(0, ge=0, le=MAX_COUNT)    # how many questions, instead of a size's (0: the size's)
    focus: str = Field("", max_length=300)
    docs: list[str] = Field(default_factory=list, max_length=500)   # the files to be examined on; [] — all
    again: str = Field("", max_length=40)    # an earlier exam's id: its questions again
    # Seconds to wait between the calls that write and grade (ap.PAUSES; 0: none).
    # Not given: an earlier exam's when it is asked again, else the model's own (ap.default_pause).
    pause: Literal[0, 1, 3, 5, 10, 20] | None = None


@router.post("/{slug}")
async def start(slug: str, body: StartBody, user: dict = Depends(get_managed_user)) -> dict:
    """Start an exam in the background — new questions, or an earlier
    exam's again — and return it; ``GET /{slug}/{id}`` follows it."""
    owner_id, entry, workspace = _place(slug, user)
    _refuse_if_busy(slug)
    if await ap._training_spent(owner_id, slug):
        raise HTTPException(429, f"{await usage_quota.training_spent_lead(owner_id)}. Try the exam again tomorrow.")
    reader = await _reader(owner_id, slug, entry)
    size = size_for(body.count) if body.count else body.size if body.size in SIZES else DEFAULT_SIZE
    picked: list[str] = []
    if body.docs and not body.again:
        files = await exam_files(slug, workspace, owner_id)
        picked = [f for f in dict.fromkeys(body.docs) if f in files]
        if not picked:
            raise HTTPException(400, "None of the documents picked are in its knowledge. Pick again.")
        if len(picked) == len(files):
            picked = []   # every one of them: all, as an exam without a pick is
    job = ExamJob(id=secrets.token_hex(8), agent=slug, owner_id=owner_id, owner=ap.owner_key(owner_id),
                  agent_name=str(entry.get("name") or slug), size=size, focus=body.focus.strip(), docs=picked,
                  count=body.count, model=str(reader.get("model") or ""), via="agent", pause=body.pause)
    if body.again:
        earlier = _exam(slug, body.again)
        if not earlier.questions:
            raise HTTPException(409, "That exam has no questions to ask again.")
        job.size, job.focus, job.docs, job.count = earlier.size, earlier.focus, list(earlier.docs or []), earlier.count
        if job.pause is None:
            job.pause = earlier.pause
        job.again = earlier.again or earlier.id
        job.questions = again_questions(earlier)
    _RUNNING[slug] = job
    save(job)
    job.task = asyncio.get_running_loop().create_task(usage_quota.as_training(slug, run_exam(job, reader, workspace)))
    return job.view()


@router.get("/{slug}/{exam_id}")
async def get_exam(slug: str, exam_id: str, user: dict = Depends(get_managed_user)) -> dict:
    _place(slug, user)
    return _exam(slug, exam_id).view(questions=True)


@router.delete("/{slug}/{exam_id}")
async def stop_or_forget(slug: str, exam_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Stop the exam under way (what's done is kept), or forget an earlier one."""
    _place(slug, user)
    job = _exam(slug, exam_id)
    if _RUNNING.get(slug) is job and job.task is not None and not job.task.done():
        job.task.cancel()
        return {"ok": True, "stopped": True}
    if _RUNNING.get(slug) is job:
        raise HTTPException(409, "That exam is a round of the exam loop under way: stop the loop instead.")
    (_folder(slug) / f"{job.id}.json").unlink(missing_ok=True)
    await asyncio.to_thread(progress.forget, slug, job.id)
    return {"ok": True, "stopped": False}


@router.post("/{slug}/{exam_id}/continue")
async def resume(slug: str, exam_id: str, user: dict = Depends(get_managed_user)) -> dict:
    """Go on with an exam that stopped (a restart, a stop, the model busy):
    the questions not asked yet, then the answers not graded."""
    owner_id, entry, workspace = _place(slug, user)
    _refuse_if_busy(slug)
    job = _exam(slug, exam_id)
    if job.state == "done" or not job.questions:
        raise HTTPException(409, "There's nothing left to do in that exam. Run it again instead.")
    if await ap._training_spent(owner_id, slug):
        raise HTTPException(429, f"{await usage_quota.training_spent_lead(owner_id)}. Go on with the exam tomorrow.")
    reader = await _reader(owner_id, slug, entry)
    if job.state == "ready":
        # Passed on with its archetype (agent_package): asked for the first time now, by its own model.
        job.started, job.model, job.via = time.time(), str(reader.get("model") or ""), "agent"
    job.state, job.error, job.finished, job.owner_id = "running", "", None, owner_id
    job.owner = ap.owner_key(owner_id)
    _RUNNING[slug] = job
    save(job)
    job.task = asyncio.get_running_loop().create_task(usage_quota.as_training(slug, run_exam(job, reader, workspace)))
    return job.view()


class TeachBody(BaseModel):
    question: str = Field(..., max_length=20)


@router.post("/{slug}/{exam_id}/teach")
async def teach(slug: str, exam_id: str, body: TeachBody, user: dict = Depends(get_managed_user)) -> dict:
    """Teach the agent the answer a question wanted: a lesson from that
    section (agent_lessons), which reaches it with the messages it bears on
    — from its next one, running or not."""
    _, _, workspace = _place(slug, user)
    job = _exam(slug, exam_id)
    if not any(q.get("id") == body.question for q in job.questions):
        raise HTTPException(404, "That question isn't in the exam.")
    added = await asyncio.to_thread(teach_questions, job, workspace, {body.question})
    if _RUNNING.get(slug) is not job:
        save(job)
    return {"ok": True, "taught": bool(added)}


def taught_doc(q: dict) -> str:
    """The document a question's answer is taught from, as the agent reads
    it: a knowledge base's as "<base>/<document>" — the base the question
    names, or, for one written before questions kept it, the base its file is
    in (one since deleted: as the question has it)."""
    base = str(q.get("kb") or "")
    if not base and str(q.get("doc") or "").startswith(KB_FILE):
        base = agent_lessons.kb_name(q["doc"][len(KB_FILE):].split("/", 1)[0])
    return f"{base}/{q.get('doc_name') or q['doc_title']}" if base else q["doc"]


def teach_questions(job: ExamJob, workspace: Path, qids: set[str]) -> int:
    """Teach the agent the answers the questions *qids* of *job* wanted —
    each a lesson from its section (agent_lessons) — marking them taught,
    in the exam and in its progress entry; how many lessons are new (one it
    already has isn't added twice)."""
    from captain_claw.flight_deck import server as srv

    agent_dir = srv.DATA_DIR / job.agent
    # An agent set up before setups kept a record: its record from its files, so nothing of it is lost.
    record = ap.earlier_setup(agent_dir, workspace)
    # Answers its earlier exams taught, from before a lesson kept its question: given theirs.
    earlier = {agent_lessons.lesson_text_id("fact", q["expected"]): str(q.get("question") or "")
               for e in history(job.agent) for q in e.questions if q.get("taught") and q.get("expected")}
    record, gained = agent_lessons.with_asked(record, earlier)
    # Lessons taught from a knowledge base by its id, before questions kept their base: named as the agent reads it.
    record, renamed = agent_lessons.kb_named(record)
    added = 0
    marked: set[str] = set()
    for q in job.questions:
        if q.get("id") not in qids:
            continue
        record, new = agent_lessons.taught(record, "fact", q["expected"], {"doc": taught_doc(q), "section": q["title"]},
                                           taught_by="exam", asked=q.get("question") or "")
        added += new
        q["taught"] = True
        marked.add(q["id"])
    if added or gained or renamed:
        (agent_dir / ap._RECORD).write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        agent_lessons.write(agent_dir, record)
    if marked:
        progress.mark_taught(job.agent, job.id, marked)
    return added


def again_questions(earlier: ExamJob, only: set[str] | None = None) -> list[dict]:
    """*earlier*'s questions to ask again (with *only*, those of them): each
    with how it went last time (``before``) and whether its answer was
    taught since (``taught_before``) — for better or worse now, and for what
    the teaching baked in."""
    keep = ("id", "kind", "question", "expected", "points", "doc", "doc_title", "doc_name", "kb", "title", "path",
            "key", "at", "read", "language")
    return [{**{k: q[k] for k in keep if k in q}, **({"before": q["verdict"]} if q.get("verdict") else {}),
             **({"taught_before": True} if q.get("taught") else {})}
            for q in earlier.questions if only is None or q.get("id") in only]


def _refuse_if_busy(slug: str) -> None:
    """409 while an exam, or an exam loop, is under way for the agent."""
    from captain_claw.flight_deck import agent_exam_loop

    if slug in agent_exam_loop._RUNNING:
        raise HTTPException(409, "An exam loop is under way for this agent. Stop it first, or wait for it to end.")
    if slug in _RUNNING:
        raise HTTPException(409, "An exam is already under way for this agent.")
