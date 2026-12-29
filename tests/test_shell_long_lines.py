"""A command may print a line of any length.

The shell tool read a command's output with asyncio's ``readline()``, which
gives up on a line longer than 64 KB: minified JSON, a base64 blob, a one-line
``curl`` answer ended the call with "Separator is found, but chunk is longer
than limit", and all the command had printed was lost.

Now it reads whatever has come and cuts the lines itself. Any output restarts
the silence count, also when its line has no end yet, and of a very long output
only the start and the end are held.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

from captain_claw.tools import shell as shell_mod
from captain_claw.tools.shell import ShellTool, _Held, clip_output

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the commands are written for a Unix shell")

PY = sys.executable
LONG = 200_000


async def _run(tmp_path, code: str, **kwargs):
    """Run a script; its result and what whoever watches got to see."""
    script = tmp_path / "prints.py"
    script.write_text("import sys, time\n" + code, encoding="utf-8")
    seen: list[str] = []
    result = await ShellTool().execute(
        command=f"{PY} {script}", timeout=20, _stream_callback=seen.append, **kwargs)
    return result, seen


# ── a line longer than 64 KB ─────────────────────────────────────────


@pytest.mark.parametrize("end", ["\\n", ""], ids=["ended", "no newline at the end"])
@pytest.mark.parametrize("length", [65_536, 70_000, LONG])
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
async def test_a_long_line_comes_back(tmp_path, stream, length, end):
    result, seen = await _run(
        tmp_path, f"sys.{stream}.write('[' + 'x' * {length - 2} + ']{end}')")
    assert result.success, result.error
    start = "[stderr] [xxx" if stream == "stderr" else "[xxx"
    assert result.content.lstrip().startswith(start)
    assert result.content.endswith("xxx]")
    assert "characters left out here" in result.content
    # Whoever watches got all of it, in the order printed.
    assert "".join(seen).rstrip("\n") == "[" + "x" * (length - 2) + "]"


async def test_the_lines_around_a_long_one_are_kept_and_a_part_of_it(tmp_path):
    result, seen = await _run(
        tmp_path, f"print('before'); print('x' * {LONG}); print('after 1'); print('after 2')")
    assert result.success, result.error
    assert result.content.startswith("before\nxxx")
    assert result.content.endswith("xxx\nafter 1\nafter 2")
    assert len(result.content) < shell_mod._MAX_OUTPUT_CHARS + 200
    # Live, the normal lines are lines of their own.
    assert seen[0] == "before\n" and seen[-2:] == ["after 1\n", "after 2\n"]
    assert "".join(seen[1:-2]) == "x" * LONG + "\n"


async def test_a_long_line_on_both_outputs_at_once(tmp_path):
    result, _ = await _run(
        tmp_path, f"print('o' * {LONG}); print('e' * {LONG}, file=sys.stderr)")
    assert result.success, result.error
    assert result.content.startswith("ooo") and result.content.endswith("eee")
    assert f"of {2 * LONG + len(chr(10) + '[stderr] '):,} characters" in result.content


# ── characters and lines cut by a read ───────────────────────────────


async def test_a_character_split_between_two_reads_is_read_right(tmp_path, monkeypatch):
    monkeypatch.setattr(shell_mod, "_READ_BYTES", 7)      # č is 2 bytes, 😀 is 4
    result, seen = await _run(tmp_path, "sys.stdout.buffer.write(('ač😀' * 200 + '\\n').encode())")
    assert result.success, result.error
    assert result.content == "ač😀" * 200
    assert "".join(seen) == "ač😀" * 200 + "\n"


async def test_bytes_that_are_no_text_do_not_break_it(tmp_path):
    result, _ = await _run(tmp_path, "sys.stdout.buffer.write(b'a\\xffb\\nend \\xf0\\x9f')")
    assert result.success, result.error
    assert result.content == "a\ufffdb\nend \ufffd"


async def test_a_line_printed_in_two_steps_is_shown_once_whole(tmp_path):
    result, seen = await _run(
        tmp_path,
        "for part in ('do', 'ne 1/2\\nlast'):\n"
        "    sys.stdout.write(part); sys.stdout.flush(); time.sleep(0.3)\n")
    assert result.content == "done 1/2\nlast"
    assert seen == ["done 1/2\n", "last"]       # the last line has no newline


# ── any output restarts the silence count ────────────────────────────


async def test_output_without_a_line_end_keeps_the_command_running(monkeypatch):
    monkeypatch.setattr(shell_mod, "_LIVE_LINE_SECONDS", 0.5)
    seen: list[str] = []
    started = time.monotonic()
    result = await ShellTool().execute(
        command="for i in 1 2 3 4 5 6; do printf .; sleep 0.4; done", timeout=1,
        _stream_callback=seen.append)
    assert result.success, result.error
    assert time.monotonic() - started > 2
    assert result.content == "......"
    # Shown while it ran, not only once it had ended.
    assert "".join(seen) == "......" and len(seen) > 1


async def test_a_stopped_command_hands_back_the_line_it_was_in():
    result = await ShellTool().execute(
        command="printf 'Continue? [y/N] '; sleep 30", timeout=1)
    assert not result.success and "of inactivity" in result.error
    assert result.error.endswith("Continue? [y/N]")


# ── a very long output is not held ───────────────────────────────────


def test_only_the_start_and_the_end_are_held():
    held = _Held()
    assert not held
    pieces = [f"{i:06d}" * 5_000 for i in range(200)]     # 6 million characters
    for piece in pieces:
        held.append(piece)
    kept, everything = "".join(held), "".join(pieces)
    assert held and len(kept) < 3 * shell_mod._HELD_CHARS
    assert len(kept) + held.let_go == len(everything)
    n = shell_mod._HELD_CHARS
    assert kept[:n] == everything[:n] and kept[-n:] == everything[-n:]


def test_a_short_output_is_held_whole():
    held = _Held()
    for piece in ("a\n", "", "b" * 70_000, "\nc"):
        held.append(piece)
    assert "".join(held) == "a\n" + "b" * 70_000 + "\nc" and held.let_go == 0


async def test_the_answer_counts_what_was_not_held(tmp_path):
    result, _ = await _run(tmp_path, "for i in range(100_000): print('line %06d' % i)")
    assert result.success, result.error
    assert result.content.startswith("line 000000\nline 000001\n")
    assert result.content.endswith("\nline 099998\nline 099999")
    assert f"of {100_000 * 12 - 1:,} characters left out here" in result.content
    for line in result.content.split("\n"):
        assert len(line) == 11 or line.startswith("... ["), line     # no line is cut


def test_what_is_kept_never_overlaps():
    """Blank space at the end of what is held is stripped: little is left of
    it, though much was let go."""
    clipped = clip_output("x" * 3_000, let_go=500_000)
    assert clipped.count("x") == 3_000
    assert "[500,000 of 503,000 characters left out here" in clipped
