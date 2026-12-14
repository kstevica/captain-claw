"""How an agent's exams go over time — read like a model's training curves.

Every exam that finishes leaves an entry here (``exams/progress/log.json`` in the
agent's folder): its scores and, for each question, how it went. The entry
stays when the exam itself is pruned, so the curves reach back past the
exams an agent keeps whole.

- **accuracy** — the exam's score: right 1, partly ½ (agent_exam.summary);
- **loss** — each answer's loss is ``-ln p``, *p* being how close it came to
  what its documents say (``credit``, kept off 0 and 1 by ``EPS``): a wrong
  answer costs far more than a partly right one gains back, as a model's
  cross-entropy does; an exam's loss is its answers' mean;
- **perplexity** — ``e^loss``: about 1 when the agent knows its material,
  up to 1/EPS when it knows none of it;
- **fresh and re-asked** — new questions measure what it knows (a held-out
  set); questions asked again after it was taught their answers measure
  what the teaching left it with (its training set). Teaching that only
  fixes the questions taught shows as the two curves pulling apart;
- **baked** — of the answers taught, how many it got right asked again; and,
  for comparison, of the wrong ones not taught, how many it got right by
  itself (``control``) and of the right ones how many it lost (``held``);
- **topics** — each question's document and its chapter (the section's first
  parent, or the section): getting better or worse is their later answers
  against their earlier ones;
- **coverage** — of the sections worth a question now, how many any exam has
  asked about (one epoch: all of them).
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path
from typing import Any

EPS = 0.05             # an answer's p never reaches 0 or 1: a wrong one costs -ln(0.05) ≈ 3.0
_KEEP = 500            # entries kept per agent, the oldest dropped first
_TOPIC_MIN = 4         # questions a topic needs before it is said to get better or worse
_TREND_PTS = 10        # … and by this many points (of 100) between its earlier and later answers
_LIST_MOST = 8         # topics listed as getting better, and as getting worse
_ALL_MOST = 80         # topics listed in all
_POINTS = {"right": 1.0, "partly": 0.5}
_CAUSES = ("didnt_look", "wrong_place", "got_wrong", "made_up")
_LOCK = threading.Lock()


# ── One answer ────────────────────────────────────────────────────────


def section_id(q: dict) -> str:
    """A question's section as the sample names it: document, section and
    — for a long one asked about in windows — where in it the window starts."""
    at = q.get("at")
    start = int(at[0]) if isinstance(at, list) and len(at) == 2 else 0
    return f"{q.get('doc') or ''}#{q.get('key') or ''}#{start}"


def topic(q: dict) -> tuple[str, str]:
    """A question's topic — its document and chapter (the section's first
    parent; the section itself when it has none) — as an id and a label."""
    path = [str(p) for p in q.get("path") or [] if str(p).strip()]
    chapter = (path[0] if path else str(q.get("title") or "")).replace("**", "").strip()
    doc = str(q.get("doc_title") or q.get("doc") or "")
    if chapter and chapter.casefold() == doc.casefold() and len(path) > 1:
        chapter = path[1].replace("**", "").strip()
    label = doc if not chapter or chapter.casefold() == doc.casefold() else f"{doc} › {chapter}"
    return f"{q.get('doc') or ''}›{chapter.casefold()}", label


def credit(q: dict) -> float | None:
    """How close an answer came to what its documents say, 0–1 (None: not
    graded): right 1; wrong or none 0; partly by the share of the points it
    covered, held to ⅕–⅘, and at most ½ when it also contradicts its documents
    or makes something up."""
    v = q.get("verdict")
    if v == "right":
        return 1.0
    if v in ("wrong", "no_answer"):
        return 0.0
    if v != "partly":
        return None
    points = list(q.get("points") or [])
    missing = set(q.get("missing") or [])
    share = (sum(1 for p in points if p not in missing) / len(points)) if points else 0.5
    c = min(0.8, max(0.2, share))
    if q.get("made_up") or q.get("contradicts"):
        c = min(c, 0.5)
    return c


def nll(c: float) -> float:
    """An answer's loss: ``-ln p``, its credit kept off 0 and 1."""
    return -math.log(EPS + (1 - 2 * EPS) * max(0.0, min(1.0, c)))


def _score(credits: list[float], verdicts: list[str]) -> dict:
    if not credits:
        return {"n": 0, "pct": None, "loss": None, "ppl": None}
    loss = sum(nll(c) for c in credits) / len(credits)
    pts = sum(_POINTS.get(v, 0.0) for v in verdicts)
    return {"n": len(credits), "pct": round(100 * pts / len(verdicts)), "loss": round(loss, 4),
            "ppl": round(math.exp(loss), 3)}


def _of(qs: list[dict]) -> dict:
    return _score([credit(q) for q in qs], [q["verdict"] for q in qs])  # type: ignore[misc]


def metrics(questions: list[dict]) -> dict:
    """An exam's numbers: accuracy, loss and perplexity — overall, by kind and
    by whether its setup read the part — what went wrong how often, and, for
    questions asked again, what the teaching left (``baked``, ``control``,
    ``held``)."""
    graded = [q for q in questions if q.get("verdict") and credit(q) is not None]
    again = [q for q in graded if q.get("before")]
    taught_before = [q for q in again if q.get("taught_before")]
    wrong_before = [q for q in again if q.get("before") != "right" and not q.get("taught_before")]
    right_before = [q for q in again if q.get("before") == "right" and not q.get("taught_before")]
    return {
        **_of(graded),
        "kinds": {k: _of([q for q in graded if q.get("kind") == k]) for k in ("ask", "situation")},
        "read": {"read": _of([q for q in graded if q.get("read") is True]),
                 "unread": _of([q for q in graded if q.get("read") is False])},
        "causes": {c: sum(1 for q in graded if q.get("cause") == c) for c in _CAUSES},
        "made_up": sum(1 for q in graded if q.get("made_up")),
        "taught": sum(1 for q in questions if q.get("taught")),
        "baked": {"n": len(taught_before), "right": sum(1 for q in taught_before if q["verdict"] == "right"),
                  "partly": sum(1 for q in taught_before if q["verdict"] == "partly")},
        "control": {"n": len(wrong_before), "right": sum(1 for q in wrong_before if q["verdict"] == "right")},
        "held": {"n": len(right_before), "right": sum(1 for q in right_before if q["verdict"] == "right")},
    }


# ── The log ───────────────────────────────────────────────────────────


def kind_of(job: Any) -> str:
    """fresh: new questions · retest: a loop's asking again after teaching · again: asked again by hand."""
    if not getattr(job, "again", ""):
        return "fresh"
    return "retest" if getattr(job, "loop", "") else "again"


def entry(job: Any) -> dict:
    """What the log keeps of a finished exam."""
    qs = []
    for q in job.questions:
        c = credit(q) if q.get("verdict") else None
        if c is None:
            continue
        tid, label = topic(q)
        qs.append({"id": q.get("id"), "s": section_id(q), "d": q.get("doc"), "dt": q.get("doc_title"),
                   "tp": tid, "tl": label, "k": q.get("kind"), "r": q.get("read"), "v": q.get("verdict"),
                   "c": round(c, 3), "x": q.get("cause") or "", "b": q.get("before") or "",
                   "tb": bool(q.get("taught_before")), "t": bool(q.get("taught"))})
    return {"id": job.id, "at": float(job.started or 0), "finished": float(job.finished or 0) or None,
            "kind": kind_of(job), "loop": getattr(job, "loop", "") or "", "round": int(getattr(job, "round", 0) or 0),
            "again": job.again or "", "model": job.model or "", "tokens": int(job.tokens or 0),
            "docs": list(job.docs or []), "focus": job.focus or "", "m": metrics(job.questions), "q": qs}


def _path(slug: str) -> Path:
    from captain_claw.flight_deck import server as srv
    # A folder of its own: the exam list reads every *.json beside the exams.
    return srv.DATA_DIR / slug / "exams" / "progress" / "log.json"


def _read(slug: str) -> list[dict]:
    try:
        data = json.loads(_path(slug).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("entries") if isinstance(data, dict) else None
    return [e for e in rows if isinstance(e, dict) and e.get("id")] if isinstance(rows, list) else []


def _write(slug: str, entries: list[dict]) -> None:
    path = _path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = sorted(entries, key=lambda e: float(e.get("at") or 0))[-_KEEP:]
    tmp = path.with_name(".log.json.tmp")
    tmp.write_text(json.dumps({"v": 1, "entries": entries}, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def record(job: Any) -> None:
    """Keep a finished exam's entry (one already kept for it is replaced)."""
    with _LOCK:
        rows = [e for e in _read(job.agent) if e["id"] != job.id]
        _write(job.agent, [*rows, entry(job)])


def mark_taught(slug: str, exam_id: str, qids: set[str] | list[str]) -> None:
    """Its questions *qids* taught, in an exam's entry."""
    qids = set(qids)
    with _LOCK:
        rows = _read(slug)
        hit = next((e for e in rows if e["id"] == exam_id), None)
        if hit is None:
            return
        for q in hit.get("q") or []:
            if q.get("id") in qids:
                q["t"] = True
        hit.setdefault("m", {})["taught"] = sum(1 for q in hit.get("q") or [] if q.get("t"))
        _write(slug, rows)


def untaught(slug: str) -> None:
    """No answer of its exams is taught any more (its lessons were reset)."""
    with _LOCK:
        rows = _read(slug)
        changed = False
        for e in rows:
            for q in e.get("q") or []:
                if q.get("t"):
                    q["t"] = False
                    changed = True
            if (e.get("m") or {}).get("taught"):
                e["m"]["taught"] = 0
                changed = True
        if changed:
            _write(slug, rows)


def forget(slug: str, exam_id: str) -> None:
    with _LOCK:
        rows = _read(slug)
        if any(e["id"] == exam_id for e in rows):
            _write(slug, [e for e in rows if e["id"] != exam_id])


def clear(slug: str) -> None:
    """Start the curves over (the exams themselves stay)."""
    with _LOCK:
        path = _path(slug)
        path.unlink(missing_ok=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_name("from.json").write_text(json.dumps({"after": time.time()}), encoding="utf-8")


def _cleared_after(slug: str) -> float:
    try:
        return float(json.loads(_path(slug).with_name("from.json").read_text(encoding="utf-8"))["after"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0


def load(slug: str, jobs: list[Any]) -> list[dict]:
    """The agent's entries, oldest first — with any finished exam of *jobs*
    (its exams kept whole) the log hasn't got yet: exams from before it, or
    finished while it couldn't be written. Exams from before the curves were
    started over stay out."""
    after = _cleared_after(slug)
    with _LOCK:
        rows = _read(slug)
        have = {e["id"] for e in rows}
        new = [entry(j) for j in jobs
               if j.id not in have and j.state == "done" and j.questions and float(j.started or 0) > after]
        if new:
            rows = [*rows, *new]
            _write(slug, rows)
    return sorted(rows, key=lambda e: float(e.get("at") or 0))


def asked(entries: list[dict]) -> set[str]:
    """The sections any of *entries* asked about."""
    return {q["s"] for e in entries for q in e.get("q") or [] if q.get("s")}


# ── Reading the curves ────────────────────────────────────────────────


def _mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def trends(entries: list[dict], fresh_only: bool = False) -> dict:
    """Each topic's answers over time: its sparkline (the mean credit in each
    exam it was asked in), its earlier and later halves, and the change
    between them — with the topics getting better and worse the most. Also
    the same by document."""
    def group(key_of) -> list[dict]:
        topics: dict[str, dict] = {}
        for i, e in enumerate(entries):
            if fresh_only and e.get("kind") != "fresh":
                continue
            for q in e.get("q") or []:
                key, label = key_of(q)
                t = topics.setdefault(key, {"id": key, "label": label, "doc": q.get("d") or "", "points": []})
                t["points"].append((i, float(q.get("c") or 0.0), q.get("k")))
        out = []
        for t in topics.values():
            pts = t.pop("points")
            n = len(pts)
            half = n // 2
            early = _mean([c for _, c, _ in pts[:half]]) if n >= _TOPIC_MIN else None
            late = _mean([c for _, c, _ in pts[n - half:]]) if n >= _TOPIC_MIN else None
            by_exam: dict[int, list[float]] = {}
            for i, c, _ in pts:
                by_exam.setdefault(i, []).append(c)
            t.update(n=n, mean=round(100 * (_mean([c for _, c, _ in pts]) or 0)),
                     latest=round(100 * (_mean(by_exam[max(by_exam)]) or 0)),
                     early=None if early is None else round(100 * early),
                     late=None if late is None else round(100 * late),
                     delta=None if early is None or late is None else round(100 * (late - early)),
                     situations=sum(1 for *_, k in pts if k == "situation"),
                     spark=[{"i": i, "v": round(100 * (_mean(cs) or 0))} for i, cs in sorted(by_exam.items())])
            out.append(t)
        return out

    topics = group(lambda q: (q.get("tp") or q.get("d") or "", q.get("tl") or q.get("dt") or ""))
    docs = group(lambda q: (q.get("d") or "", q.get("dt") or q.get("d") or ""))
    moved = [t for t in topics if t["delta"] is not None and abs(t["delta"]) >= _TREND_PTS]
    return {
        "better": sorted([t for t in moved if t["delta"] > 0], key=lambda t: -t["delta"])[:_LIST_MOST],
        "worse": sorted([t for t in moved if t["delta"] < 0], key=lambda t: t["delta"])[:_LIST_MOST],
        "all": sorted(topics, key=lambda t: (-t["n"], t["label"]))[:_ALL_MOST],
        "docs": sorted(docs, key=lambda t: (-t["n"], t["label"])),
        "count": len(topics),
    }


def _point(e: dict, i: int) -> dict:
    m = e.get("m") or {}
    return {"i": i, "id": e["id"], "at": e.get("at"), "kind": e.get("kind"), "loop": e.get("loop") or "",
            "round": e.get("round") or 0, "model": e.get("model") or "", "tokens": e.get("tokens") or 0,
            **{k: m.get(k) for k in ("n", "pct", "loss", "ppl", "kinds", "read", "causes", "made_up", "taught",
                                     "baked", "control", "held")}}


def report(entries: list[dict], sections_now: set[str] | None = None) -> dict:
    """The progress view: each exam's numbers in order, the topics and
    documents getting better or worse (fresh questions only, and all), and
    where it stands — first and latest fresh exam, what teaching baked in,
    how much of its documents the exams have covered."""
    points = [_point(e, i) for i, e in enumerate(entries)]
    fresh = [p for p in points if p["kind"] == "fresh" and p["n"]]
    again = [p for p in points if p["kind"] != "fresh" and p["n"]]

    def total(key: str, part: str) -> int:
        return sum(int((p.get(key) or {}).get(part) or 0) for p in again)

    asked_now = asked(entries) if sections_now is None else asked(entries) & sections_now
    return {
        "exams": points,
        "topics": {"fresh": trends(entries, fresh_only=True), "all": trends(entries)},
        "summary": {
            "exams": len(points), "fresh": len(fresh), "again": len(again),
            "questions": sum(p["n"] or 0 for p in points),
            "tokens": sum(p["tokens"] or 0 for p in points),
            "taught": sum(int(p.get("taught") or 0) for p in points),
            "first": {k: fresh[0][k] for k in ("pct", "loss", "ppl", "at")} if fresh else None,
            "latest": {k: fresh[-1][k] for k in ("pct", "loss", "ppl", "at")} if fresh else None,
            "best": max((p["pct"] for p in fresh if p["pct"] is not None), default=None),
            "baked": {"n": total("baked", "n"), "right": total("baked", "right"), "partly": total("baked", "partly")},
            "control": {"n": total("control", "n"), "right": total("control", "right")},
            "held": {"n": total("held", "n"), "right": total("held", "right")},
            "coverage": {"asked": len(asked_now), "sections": len(sections_now) if sections_now is not None else None},
        },
    }
