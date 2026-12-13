"""The large-scale task's soft write reminder ("⚠️ REMINDER: You have processed
content from TWO items…") is for reading a NEW item before writing the last
one's result, not for paging through one file: an agent reading a long
chunk in three reads got it twice and took it for an injected instruction."""

from __future__ import annotations

from captain_claw.agent_tool_loop_mixin import extract_target, same_item, scale_write_hint_due

CHUNK = "/srv/fd-data/kid/data/workspace/saved/tmp/s1/work/chunk_003.txt"


def _after(tool: str, **args) -> dict:
    """Progress after a successful read, as the tool loop leaves it."""
    return {"_last_action": "extract", "_last_target": extract_target(tool, args)}


class TestSameFile:
    def test_the_next_page_of_one_file_is_no_new_item(self):
        sp = _after("read", path=CHUNK)
        assert not scale_write_hint_due(sp, "read", {"path": CHUNK, "offset": 492, "limit": 450})
        assert not scale_write_hint_due(sp, "read", {"file_path": CHUNK, "offset": 942})

    def test_named_relative_then_in_full(self):
        sp = _after("read", path="saved/tmp/s1/work/chunk_003.txt")
        assert not scale_write_hint_due(sp, "read", {"path": CHUNK, "offset": 492})
        sp = _after("read", path=CHUNK)
        assert not scale_write_hint_due(sp, "read", {"path": "saved/tmp/s1/work/./chunk_003.txt"})

    def test_the_same_url(self):
        sp = _after("web_fetch", url="https://example.com/list?page=1")
        assert not scale_write_hint_due(sp, "web_fetch", {"url": "https://example.com/list?page=1"})
        assert scale_write_hint_due(sp, "web_fetch", {"url": "https://example.com/list?page=2"})


class TestNewItem:
    def test_another_file_before_writing(self):
        sp = _after("read", path=CHUNK)
        assert scale_write_hint_due(sp, "read", {"path": CHUNK.replace("003", "004")})
        assert scale_write_hint_due(sp, "pdf_extract", {"path": "/srv/report.pdf"})

    def test_a_file_whose_name_only_ends_the_same(self):
        sp = _after("read", path="/a/notes.txt")
        assert scale_write_hint_due(sp, "read", {"path": "/b/old_notes.txt"})

    def test_after_a_write_or_with_no_task(self):
        assert not scale_write_hint_due({"_last_action": "write", "_last_target": CHUNK}, "read", {"path": "/x.txt"})
        assert not scale_write_hint_due(None, "read", {"path": "/x.txt"})
        assert not scale_write_hint_due(_after("read", path=CHUNK), "write", {"path": "/x.txt"})

    def test_an_older_progress_without_a_target_still_reminds(self):
        assert scale_write_hint_due({"_last_action": "extract"}, "read", {"path": CHUNK})


def test_same_item():
    assert same_item("/a/b/c.txt", "b/c.txt") and same_item("b/c.txt", "/a/b/c.txt")
    assert not same_item("/a/bc.txt", "c.txt") and not same_item("", "") and not same_item("/a.txt", "")
    assert not same_item("https://x.test/a", "/a")
