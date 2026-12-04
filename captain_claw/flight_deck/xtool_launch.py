"""Start one program under limits and, on Linux, in a sandbox: a custom-tool
program (see ``external_tools.py``), or on a serving deck a served user's
process (see ``serving_deck.py``).

Run by Flight Deck as a script, never imported::

    python -E -s xtool_launch.py --mem <mb> --cpu <seconds>
        [--ro <path>]... [--rw <path>]... [--no-net] [--require-sandbox]
        [--connect <port>]... [--bind <port>]... [--no-unix] [--strict]
        -- <program> [args...]
    python -E -s xtool_launch.py --probe     # prints what this host offers, as JSON

It sets the limits and the sandbox on itself and then becomes the program
(``execv``), so the program inherits both and Flight Deck's pipes. Standard
library only: it runs with an environment built from nothing, and must not
import Captain.

Limits:

- ``RLIMIT_AS``: address space, the nearest thing to a memory cap. macOS often
  refuses it; the tool then runs without one.
- ``RLIMIT_CPU``: CPU seconds; Flight Deck's own wall-clock timeout covers the rest.
- ``RLIMIT_CORE`` = 0: a crash leaves no core file with the caller's data in it.
- Not ``RLIMIT_NPROC``: it counts every process of this OS user, Flight Deck's
  included, so any useful value would stop the tool from starting.

The sandbox is Landlock (Linux 5.13+, no root needed; docs/agent-os-sandbox-plan.md):

- Files: read and run only what ``--ro`` names (the tool's version folder, the
  Python it runs on, the system's own folders), read and write only what
  ``--rw`` names (the call's folder) and a few devices. Everything else, other
  users' folders and Flight Deck's database included, is refused by the kernel.
  ``/proc/self`` is the tool's own: /proc of other processes (Flight Deck's
  environment) is out of reach.
- Network (Landlock ABI 4+): with ``--no-net``, no TCP connect or bind at all.
  With ``--connect`` / ``--bind``, TCP connect and bind only on those ports
  (any host: a port rule doesn't name one).
- Signals and abstract sockets (ABI 6+): the tool can't signal or reach
  processes outside its sandbox.
- UNIX sockets (``--no-unix``, a seccomp filter): ``socket(AF_UNIX, ...)`` and
  io_uring fail with EACCES, and a call through another architecture's syscall
  table kills the process. Landlock doesn't rule connecting to a UNIX socket
  by its path, and the host's own (tmux, systemd, Docker) are each a way out.
  ``socketpair()`` still works: asyncio needs it, and it reaches nothing.

Without Landlock (macOS, Windows, an old or locked-down kernel) the tool runs
without a sandbox, unless ``--require-sandbox``: then it doesn't run (exit 126).
``--strict`` asks more: every rule given must hold, or nothing runs (exit 126):
files, ports (Landlock ABI 4+) and the UNIX-socket filter (Linux on x86_64 or
aarch64).

Windows has no limits either: there it runs the program and passes its exit code on.
"""

from __future__ import annotations

import json
import os
import platform
import stat
import subprocess
import sys

# ── Landlock (include/uapi/linux/landlock.h) ─────────────────────────────

_SYS_CREATE, _SYS_ADD_RULE, _SYS_RESTRICT = 444, 445, 446  # the same number on every architecture
_CREATE_VERSION = 1
_RULE_PATH_BENEATH = 1
_RULE_NET_PORT = 2        # ABI 4
_PR_SET_NO_NEW_PRIVS = 38

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13        # ABI 2
FS_TRUNCATE = 1 << 14     # ABI 3
FS_IOCTL_DEV = 1 << 15    # ABI 5
NET_BIND_TCP = 1 << 0     # ABI 4
NET_CONNECT_TCP = 1 << 1  # ABI 4
SCOPE_ABSTRACT_UNIX = 1 << 0  # ABI 6
SCOPE_SIGNAL = 1 << 1         # ABI 6

READ_ONLY = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
# What a rule on a file (not a folder) may grant.
FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE | FS_IOCTL_DEV
# Devices a program reasonably needs, read and write.
DEVICES = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/full")


class SandboxError(Exception):
    pass


def _libc():
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    libc.prctl.restype = ctypes.c_int
    return ctypes, libc


def landlock_abi() -> int:
    """The Landlock ABI this kernel offers, 0 when none (or not Linux)."""
    if not sys.platform.startswith("linux"):
        return 0
    try:
        ctypes, libc = _libc()
        abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_VERSION))
    except Exception:  # noqa: BLE001
        return 0
    return int(abi) if abi > 0 else 0


def probe() -> dict:
    abi = landlock_abi()
    return {"os": platform.system().lower(), "landlock": abi, "files": abi >= 1, "network": abi >= 4,
            "signals": abi >= 6, "unix_filter": unix_filter_machine() in _ARCHES}


def sandbox(ro: list[str], rw: list[str], *, no_net: bool, connect: list[int] | None = None,
            bind: list[int] | None = None) -> int:
    """Restrict this process (and what it becomes) to *ro* and *rw*, and with
    ABI 4+ TCP to the *connect* and *bind* ports (none at all with *no_net*).
    Returns the ABI used; raises :class:`SandboxError` when Landlock is there
    but fails."""
    abi = landlock_abi()
    if abi < 1:
        return 0
    ctypes, libc = _libc()

    class RulesetAttr(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                    ("scoped", ctypes.c_uint64)]

    class PathBeneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

    class NetPort(ctypes.Structure):
        _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]

    fs_all = (1 << 13) - 1
    if abi >= 2:
        fs_all |= FS_REFER
    if abi >= 3:
        fs_all |= FS_TRUNCATE
    if abi >= 5:
        fs_all |= FS_IOCTL_DEV
    net = (NET_BIND_TCP | NET_CONNECT_TCP) if ((no_net or connect or bind) and abi >= 4) else 0
    scoped = (SCOPE_ABSTRACT_UNIX | SCOPE_SIGNAL) if abi >= 6 else 0
    attr = RulesetAttr(fs_all, net, scoped)
    # Only as much of the struct as this kernel knows: a newer field it doesn't is refused.
    size = 24 if abi >= 6 else 16 if abi >= 4 else 8
    ruleset = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        raise SandboxError(f"landlock_create_ruleset: {os.strerror(ctypes.get_errno())}")
    try:
        def allow(path: str, access: int) -> None:
            try:
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            except OSError:
                return  # not on this host: nothing to allow
            try:
                if not stat.S_ISDIR(os.fstat(fd).st_mode):
                    access &= FILE_RIGHTS
                rule = PathBeneath(access & fs_all, fd)
                if libc.syscall(_SYS_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                                ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                    raise SandboxError(f"landlock_add_rule {path}: {os.strerror(ctypes.get_errno())}")
            finally:
                os.close(fd)

        for path in ro:
            allow(path, READ_ONLY)
        for path in DEVICES:
            allow(path, FS_READ_FILE | FS_WRITE_FILE)
        for path in rw:
            allow(path, fs_all)

        def allow_port(port: int, access: int) -> None:
            rule = NetPort(access, int(port))
            if libc.syscall(_SYS_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_NET_PORT),
                            ctypes.byref(rule), ctypes.c_uint32(0)) < 0:
                raise SandboxError(f"landlock_add_rule port {port}: {os.strerror(ctypes.get_errno())}")

        if net and not no_net:
            for port in connect or ():
                allow_port(port, NET_CONNECT_TCP)
            for port in bind or ():
                allow_port(port, NET_BIND_TCP)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise SandboxError(f"prctl(NO_NEW_PRIVS): {os.strerror(ctypes.get_errno())}")
        if libc.syscall(_SYS_RESTRICT, ctypes.c_int(ruleset), ctypes.c_uint32(0)) < 0:
            raise SandboxError(f"landlock_restrict_self: {os.strerror(ctypes.get_errno())}")
    finally:
        os.close(ruleset)
    return abi


# ── The UNIX-socket filter (seccomp, include/uapi/linux/seccomp.h) ────────

_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
RET_KILL_PROCESS = 0x80000000
RET_ERRNO = 0x00050000
RET_ALLOW = 0x7FFF0000
EACCES = 13
AF_UNIX = 1
_X32_BIT = 0x40000000     # x86_64's x32 calls: the same arch, numbers with this bit set
# Per architecture: its audit arch and the number of socket(2). io_uring's three
# calls (setup, enter, register) are 425-427 on both.
_ARCHES = {"x86_64": (0xC000003E, 41), "aarch64": (0xC00000B7, 198)}
_IO_URING = (425, 426, 427)
# Classic BPF: load a word of struct seccomp_data, compare, return.
BPF_LD_W_ABS, BPF_JEQ_K, BPF_JGE_K, BPF_RET_K = 0x20, 0x15, 0x35, 0x06
DATA_NR, DATA_ARCH, DATA_ARG0 = 0, 4, 16   # offsets in struct seccomp_data (arg0's low word)


def unix_filter_machine() -> str:
    """This host's architecture as the filter names it ("" off Linux)."""
    if not sys.platform.startswith("linux"):
        return ""
    machine = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine)


def unix_filter_program(machine: str) -> list[tuple[int, int, int, int]]:
    """The seccomp program, as classic BPF ``(code, jt, jf, k)``: socket(AF_UNIX)
    and io_uring answer EACCES; a call through another architecture's table
    (x32, or 32-bit compat) kills the process; everything else is allowed."""
    arch, socket_nr = _ARCHES[machine]
    code: list[tuple[int, str | None, str | None, int]] = []
    labels: dict[str, int] = {}

    def op(c: int, k: int, jt: str | None = None, jf: str | None = None) -> None:
        code.append((c, jt, jf, k))

    op(BPF_LD_W_ABS, DATA_ARCH)
    op(BPF_JEQ_K, arch, jf="kill")
    op(BPF_LD_W_ABS, DATA_NR)
    op(BPF_JGE_K, _X32_BIT, jt="kill")
    op(BPF_JEQ_K, socket_nr, jt="socket")
    for nr in _IO_URING:
        op(BPF_JEQ_K, nr, jt="deny")
    op(BPF_RET_K, RET_ALLOW)
    labels["socket"] = len(code)
    op(BPF_LD_W_ABS, DATA_ARG0)   # the family: socket(2) takes an int, so the low word is all of it
    op(BPF_JEQ_K, AF_UNIX, jt="deny")
    op(BPF_RET_K, RET_ALLOW)
    labels["deny"] = len(code)
    op(BPF_RET_K, RET_ERRNO | EACCES)
    labels["kill"] = len(code)
    op(BPF_RET_K, RET_KILL_PROCESS)

    def jump(at: int, label: str | None) -> int:
        return 0 if label is None else labels[label] - at - 1

    return [(c, jump(i, jt), jump(i, jf), k) for i, (c, jt, jf, k) in enumerate(code)]


def no_unix() -> None:
    """Install :func:`unix_filter_program` on this process (and what it becomes).
    Raises :class:`SandboxError` where it can't be."""
    machine = unix_filter_machine()
    if machine not in _ARCHES:
        raise SandboxError(f"no UNIX-socket filter for this host ({platform.system()} {platform.machine()})")
    ctypes, libc = _libc()

    class SockFilter(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8),
                    ("k", ctypes.c_uint32)]

    class SockFprog(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.POINTER(SockFilter))]

    program = unix_filter_program(machine)
    filters = (SockFilter * len(program))(*(SockFilter(*ins) for ins in program))
    fprog = SockFprog(len(program), ctypes.cast(filters, ctypes.POINTER(SockFilter)))
    zero = ctypes.c_ulong(0)
    if libc.prctl(ctypes.c_int(_PR_SET_NO_NEW_PRIVS), ctypes.c_ulong(1), zero, zero, zero) != 0:
        raise SandboxError(f"prctl(NO_NEW_PRIVS): {os.strerror(ctypes.get_errno())}")
    if libc.prctl(ctypes.c_int(_PR_SET_SECCOMP), ctypes.c_ulong(_SECCOMP_MODE_FILTER), ctypes.byref(fprog),
                  zero, zero) != 0:
        raise SandboxError(f"prctl(SECCOMP): {os.strerror(ctypes.get_errno())}")


# ── Limits ───────────────────────────────────────────────────────────────


def _limit(name: str, value: int) -> None:
    try:
        import resource
    except ImportError:  # Windows
        return
    which = getattr(resource, name, None)
    if which is None:
        return
    try:
        _, hard = resource.getrlimit(which)
        soft = value if hard == resource.RLIM_INFINITY else min(value, hard)
        # Hard = soft too, so the program can't raise its own limit again.
        resource.setrlimit(which, (soft, soft))
    except (ValueError, OSError):
        pass  # refused (macOS and RLIMIT_AS): run without it


class Usage(ValueError):
    """An argument the launcher doesn't know."""


def parse(argv: list[str]) -> tuple[dict, list[str]]:
    """The limits and sandbox the flags ask for, and the program after ``--``
    (``[]`` when none). Raises :class:`Usage` on an unknown flag."""
    opts: dict = {"mem_mb": 0, "cpu_s": 0, "ro": [], "rw": [], "connect": [], "bind": [],
                  "no_net": False, "require": False, "strict": False, "unix": False}
    args = list(argv)
    while args and args[0] != "--":
        flag = args.pop(0)
        if flag == "--mem" and args:
            opts["mem_mb"] = int(args.pop(0))
        elif flag == "--cpu" and args:
            opts["cpu_s"] = int(args.pop(0))
        elif flag == "--ro" and args:
            opts["ro"].append(args.pop(0))
        elif flag == "--rw" and args:
            opts["rw"].append(args.pop(0))
        elif flag == "--connect" and args:
            opts["connect"].append(int(args.pop(0)))
        elif flag == "--bind" and args:
            opts["bind"].append(int(args.pop(0)))
        elif flag == "--no-net":
            opts["no_net"] = True
        elif flag == "--no-unix":
            opts["unix"] = True
        elif flag == "--require-sandbox":
            opts["require"] = True
        elif flag == "--strict":
            opts["require"] = opts["strict"] = True
        else:
            raise Usage(f"unknown argument {flag!r}")
    return opts, args[1:]


def confine(opts: dict) -> str | None:
    """Put this process under the limits and in the sandbox *opts* asks for
    (:func:`parse`). None when done; else why it refused, and the caller
    must not run anything (exit 126). Also used in-process, by a served
    user's process forked on the deck (``captain_claw.serving_fork``)."""
    if opts["mem_mb"] > 0:
        _limit("RLIMIT_AS", opts["mem_mb"] * 1024 * 1024)
    if opts["cpu_s"] > 0:
        _limit("RLIMIT_CPU", opts["cpu_s"])
    _limit("RLIMIT_CORE", 0)
    ro, rw, connect, bind = opts["ro"], opts["rw"], opts["connect"], opts["bind"]
    require, strict = opts["require"], opts["strict"]
    if strict and (connect or bind or opts["no_net"]) and landlock_abi() < 4:
        return "this host's Landlock can't rule the network (it needs ABI 4, Linux 6.7+), so nothing ran."
    if ro or rw or require or connect or bind:
        try:
            used = sandbox(ro, rw, no_net=opts["no_net"], connect=connect, bind=bind)
        except SandboxError as exc:
            return f"the sandbox couldn't be set up ({exc}), so the tool didn't run."
        if not used and require:
            return ("this host has no sandbox (it needs Linux with Landlock), so nothing ran." if strict
                    else "this deck runs custom tools only in a sandbox, and this host has none, so the tool "
                    "didn't run.")
    if opts["unix"]:
        try:
            no_unix()
        except SandboxError as exc:
            if strict:
                return f"the UNIX-socket filter couldn't be set up ({exc}), so nothing ran."
    return None


def main(argv: list[str]) -> int:
    if argv[:1] == ["--probe"]:
        print(json.dumps(probe()))
        return 0
    try:
        opts, program = parse(argv)
    except Usage as exc:
        print(f"xtool_launch: {exc}", file=sys.stderr)
        return 2
    if not program:
        print("xtool_launch: nothing to run", file=sys.stderr)
        return 2
    refused = confine(opts)
    if refused:
        print(f"xtool_launch: {refused}", file=sys.stderr)
        return 126
    if os.name == "nt":
        return subprocess.call(program)  # noqa: S603 — Flight Deck chose the program
    os.execv(program[0], program)  # noqa: S606
    return 127  # not reached


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
