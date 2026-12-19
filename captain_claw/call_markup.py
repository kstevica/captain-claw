"""A tool call written into a reply's text, in the tags of the model's own chat template.

A model served through an OpenAI-shaped endpoint sometimes answers with its
template's call markup as plain content: the server's own reader didn't take
it (after a long stretch of thinking, or in an answer recovered from the
reasoning), so no structured tool call arrives. Two shapes are common::

    (Making the call.)<tool_call> <function=read> <parameter=path> notes.md </parameter> </function> </tool_call>

    <tool_call>
    {"name": "read", "arguments": {"path": "notes.md"}}
    </tool_call>

Left as it was, the reply ended the turn: words that announce a call, and
nothing run. :func:`markup_calls` reads the calls so the agent can run them,
:func:`has_call_markup` says the markup is there (also when no call could be
read from it), and :func:`strip_call_markup` takes it out of what is shown and
kept.

The same rules as for DeepSeek's markup (``dsml.py``): the tags are walked in
order, since closers get left out; a call runs when a tag ends it; one still
open when the text ends (cut off) does not run. Markup inside a code fence or
backticks is somebody showing markup, not a call, and is left alone.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

# <tool_call>, </tool_call>, <function=name>, </function>, <parameter=key>, </parameter>.
# The name may be quoted, or given as name="…".
_TAG_RE = re.compile(
    r"<\s*(/)?\s*(tool_call|function|parameter)\b"
    r"(?:\s*(?:=|\s+name\s*=)\s*[\"']?([\w.\-:]+)[\"']?)?\s*>",
    re.IGNORECASE,
)
# A tag the text ends inside ("<parameter=pa").
_CUT_TAG_RE = re.compile(r"<\s*/?\s*(?:tool_call|function|parameter)\b[^>]*\Z", re.IGNORECASE)
_FENCE_RE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]+`", re.DOTALL)
_NAME_KEYS = ("name", "tool", "function")
_ARGS_KEYS = ("arguments", "args", "parameters", "input")


def _mask_code(text: str) -> str:
    """*text* with code fences and backticked spans blanked, place for place."""
    return _FENCE_RE.sub(lambda m: " " * len(m.group(0)), text)


@dataclass
class MarkupCall:
    """One call read from markup. *raw* names the arguments that came as bare
    text between tags (to be typed by the tool's own schema); the others came
    as JSON and already have their types."""
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: frozenset[str] = frozenset()

    def typed(self, properties: dict[str, Any] | None = None) -> dict[str, Any]:
        """The arguments with the bare-text ones typed: text stays text where
        the tool says it is text; anything else is read as JSON when it is JSON
        ("3", "true", "[1, 2]"), and stays text when it isn't."""
        props = properties if isinstance(properties, dict) else {}
        out: dict[str, Any] = {}
        for key, value in self.arguments.items():
            if key not in self.raw or not isinstance(value, str):
                out[key] = value
                continue
            spec = props.get(key)
            kind = spec.get("type") if isinstance(spec, dict) else None
            if kind == "string":
                out[key] = value
                continue
            try:
                out[key] = json.loads(value.strip())
            except (TypeError, ValueError):
                out[key] = value
        return out


def _text_value(raw: str) -> str:
    """What stands between a parameter's tags: a template's own line breaks
    around a block are not part of it; a short value is trimmed."""
    if raw.startswith("\n") and raw.endswith("\n") and len(raw) >= 2:
        return raw[1:-1]
    return raw.strip()


def _json_call(body: str) -> MarkupCall | None:
    """``{"name": …, "arguments": {…}}`` as a call; None when it isn't one."""
    text = body.strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    inner = data.get("function")
    if isinstance(inner, dict):                       # {"function": {"name": …, "arguments": …}}
        data = inner
    name = next((data[k] for k in _NAME_KEYS if isinstance(data.get(k), str) and data[k].strip()), "")
    args = next((data[k] for k in _ARGS_KEYS if k in data), {})
    if isinstance(args, str):                         # arguments as a JSON string
        try:
            args = json.loads(args)
        except (TypeError, ValueError):
            return None
    if not name or not isinstance(args, dict):
        return None
    return MarkupCall(name.strip(), dict(args))


@dataclass
class _Walk:
    calls: list[MarkupCall] = field(default_factory=list)
    spans: list[tuple[int, int]] = field(default_factory=list)

    @property
    def found(self) -> bool:
        """Markup is there, whether or not a call could be read from it."""
        return bool(self.spans)


def _walk(text: str) -> _Walk:
    """Read the calls and the spans of markup in *text*, tag by tag."""
    out = _Walk()
    masked = _mask_code(text)
    region: int | None = None                           # start of the markup being read
    wrapper: int | None = None                          # where an open <tool_call>'s body starts
    func: tuple[str, dict[str, str]] | None = None
    seen_func = False                                   # the open wrapper held a <function=…>
    param: tuple[str, int] | None = None                # key, where its value starts
    tags = 0                                            # tags read in the open region
    prev_end = 0

    def close_param(at: int) -> None:
        nonlocal param
        if param is not None and func is not None:
            func[1][param[0]] = _text_value(text[param[1]:at])
        param = None

    def end_func(at: int) -> None:
        nonlocal func
        close_param(at)
        if func is not None and func[0]:
            out.calls.append(MarkupCall(func[0], dict(func[1]), frozenset(func[1])))
        func = None

    def named_in_passing() -> bool:
        """The region is one function opener and then words ("use <function=read>
        for that"): somebody naming the tag, not a call."""
        return tags == 1 and func is not None and not func[1] and param is None

    def close_region(at: int, keep: bool = True) -> None:
        nonlocal region, wrapper, func, param, seen_func, tags
        if region is not None and keep:
            out.spans.append((region, at))
        region, wrapper, func, param, seen_func, tags = None, None, None, None, False, 0

    for tag in _TAG_RE.finditer(masked):
        closing = bool(tag.group(1))
        kind = tag.group(2).lower()
        name = (tag.group(3) or "").strip()
        if not closing and kind != "tool_call" and not name:
            continue                                    # <function> or <parameter> with no name: not this markup
        gap = masked[prev_end:tag.start()]
        if region is not None and func is not None and param is None and gap.strip():
            # Prose between a call's tags: the markup ended at the previous tag,
            # and a call no tag ended doesn't run.
            close_region(prev_end, keep=not named_in_passing())
        if region is None:
            # Outside a call only the start of one counts: a function's opener, a
            # wrapper with a call behind it, or a wrapper's closer left behind a
            # call. A tag named in passing ("it writes a <tool_call> tag") is words.
            if kind == "tool_call" and not closing:
                after = masked[tag.end():].lstrip()
                if after and not after.startswith(("{", "<")):
                    continue
            elif kind == "tool_call":
                if not masked[:tag.start()].rstrip().endswith(("}", ">")):
                    continue
            elif closing or kind == "parameter":
                continue
            region = tag.start()
        tags += 1
        if kind == "parameter":
            if closing:
                close_param(tag.start())
            elif func is not None:
                close_param(tag.start())
                param = (name, tag.end())
        elif kind == "function":
            end_func(tag.start())
            if not closing:
                func, seen_func = (name, {}), True
        else:                                           # tool_call, opening or closing: either ends a call
            end_func(tag.start())
            if wrapper is not None and not seen_func:
                call = _json_call(text[wrapper:tag.start()])
                if call is not None:
                    out.calls.append(call)
            if closing:
                close_region(tag.end())
                prev_end = tag.end()
                continue
            wrapper, seen_func = tag.end(), False
        prev_end = tag.end()

    if region is not None:
        tail = text[prev_end:]
        if wrapper is not None and not seen_func and func is None:
            # <tool_call>{…} with its closer left out: whole JSON is a whole call.
            call = _json_call(tail)
            if call is not None:
                out.calls.append(call)
                out.spans.append((region, len(text)))
                return out
        cut_json = wrapper is not None and not seen_func and tail.lstrip().startswith("{")
        if tail.strip() and not _CUT_TAG_RE.search(tail) and named_in_passing():
            pass
        elif param is not None or cut_json or not tail.strip() or _CUT_TAG_RE.search(tail):
            # Cut off mid-call (or nothing after it): all of it is markup, and
            # the unfinished call doesn't run.
            out.spans.append((region, len(text)))
        else:
            # An opening tag and then words: only the tag goes.
            out.spans.append((region, prev_end))
    else:
        cut = _CUT_TAG_RE.search(masked)
        if cut is not None and out.spans and cut.start() >= out.spans[-1][1]:
            out.spans.append((cut.start(), len(text)))
    return out


def has_call_markup(text: str) -> bool:
    """Is there call markup in *text* (outside code), read as a call or not?"""
    if not text or "<" not in text:
        return False
    return _walk(text).found


def markup_calls(text: str) -> list[MarkupCall]:
    """Every call in *text* that a tag ended (or whose JSON is whole)."""
    if not text or "<" not in text:
        return []
    return _walk(text).calls


def strip_call_markup(text: str) -> str:
    """*text* without its call markup; markup shown as code stays."""
    if not text or "<" not in text:
        return text
    walk = _walk(text)
    if not walk.found:
        return text
    parts: list[str] = []
    pos = 0
    for start, end in walk.spans:
        if start < pos:
            continue
        parts.append(text[pos:start])
        pos = end
    parts.append(text[pos:])
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()
