"""malloc_tune: glibc hands freed memory back (arenas capped, big blocks
mapped on their own, a periodic malloc_trim). No-op off glibc."""

import sys
import threading
import time

import pytest

from captain_claw import malloc_tune


class FakeLibc:
    def __init__(self):
        self.mallopt_calls = []
        self.trims = 0
        self.trimmed = threading.Event()

    def mallopt(self, param, value):
        self.mallopt_calls.append((param, value))
        return 1

    def malloc_trim(self, pad):
        self.trims += 1
        self.trimmed.set()
        return 1


@pytest.fixture
def fake(monkeypatch):
    lib = FakeLibc()
    monkeypatch.setattr(malloc_tune, "_glibc", lambda: lib)
    for name in ("CAPTAIN_MALLOC_TUNE", "MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_"):
        monkeypatch.delenv(name, raising=False)
    malloc_tune.stop()
    yield lib
    malloc_tune.stop()


def test_install_caps_arenas_and_fixes_the_mmap_threshold_once(fake):
    assert malloc_tune.install(trim_every=0) is True
    assert malloc_tune.install(trim_every=0) is True
    assert fake.mallopt_calls == [(malloc_tune.M_ARENA_MAX, 2),
                                  (malloc_tune.M_MMAP_THRESHOLD, 128 * 1024)]


def test_trim_thread_trims_until_stopped(fake):
    assert malloc_tune.install(trim_every=0.01) is True
    assert fake.trimmed.wait(2)
    malloc_tune.stop()
    after = fake.trims
    time.sleep(0.05)
    assert fake.trims == after


def test_operator_env_wins(fake, monkeypatch):
    monkeypatch.setenv("MALLOC_ARENA_MAX", "4")
    monkeypatch.setenv("MALLOC_MMAP_THRESHOLD_", "65536")
    assert malloc_tune.install(trim_every=0) is True
    assert fake.mallopt_calls == []


def test_switched_off(fake, monkeypatch):
    monkeypatch.setenv("CAPTAIN_MALLOC_TUNE", "off")
    assert malloc_tune.install(trim_every=0.01) is False
    time.sleep(0.05)
    assert fake.mallopt_calls == [] and fake.trims == 0


def test_without_glibc_nothing_happens(monkeypatch):
    monkeypatch.setattr(malloc_tune, "_glibc", lambda: None)
    malloc_tune.stop()
    assert malloc_tune.install() is False
    assert malloc_tune.trim() is False


def test_no_glibc_lookup_off_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    assert malloc_tune._glibc() is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc only")
def test_real_glibc():
    if malloc_tune._glibc() is None:
        pytest.skip("not glibc (musl?)")
    malloc_tune.stop()
    try:
        assert malloc_tune.install(trim_every=0) is True
        assert malloc_tune.trim() is True
    finally:
        malloc_tune.stop()
