"""The Scale micro-loop never takes over in Drive's extra-work step.

An agent's unasked extra step listed a folder of files; the list made Scale
start its per-item loop, whose reads and writes spent the step's few tool
calls on the first items and failed the rest ("The tool calls allowed for
extra work are used up"). With the step on, Scale is not ready."""

from __future__ import annotations

from types import SimpleNamespace

from captain_claw.agent_scale_loop_mixin import AgentScaleLoopMixin


class _Stub(AgentScaleLoopMixin):
    def __init__(self, extra=None):
        self._extra_work = extra
        self.tools = SimpleNamespace(has_tool=lambda name: False)
        self._scale_progress = {
            "items": ["notes/a.md", "notes/b.md", "notes/c.md"],
            "_output_strategy": "single_file",
            "_output_file": "saved/summary.md",
            "_output_files": {"saved/summary.md"},
            "done_items": {"notes/a.md"},
            "completed": 1,
        }

    @staticmethod
    def _items_are_source_urls_only(items):      # another mixin's check
        return False


def test_ready_outside_the_step():
    stub = _Stub()
    assert stub._in_extra_work() is False
    assert stub._scale_loop_ready() is True


def test_not_ready_while_the_extra_step_is_on():
    stub = _Stub({"active": True, "calls": 0, "limit": 10})
    assert stub._in_extra_work() is True
    assert stub._scale_loop_ready() is False


def test_a_finished_step_does_not_block_it():
    assert _Stub({"active": False})._scale_loop_ready() is True
