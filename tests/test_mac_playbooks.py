"""The playbooks for Mac apps (mac_playbooks.py, instructions/mac_playbooks/).

Pinned here:

* each playbook can be read, names its app by the id the Mac gives, and is short
  enough to be read at a glance;
* no two playbooks claim the same app, and none is written for an app that is
  never an agent's to work (the Mac's own list);
* every shortcut a playbook names is one the Mac's key reader takes — a
  shortcut written another way would be typed as text, or refused;
* a playbook for a terminal app says it needs the person's switch, and one for a
  chat app says that Return sends;
* an app is found by its id, by its name, and by another name for it — and an
  app that has none gets none.
"""

from __future__ import annotations

import re
from pathlib import Path

from captain_claw import mac_playbooks as pb

ROOT = Path(__file__).resolve().parents[1]
SWIFT = ROOT / "captain-for-mac" / "Sources" / "CaptainForMac"


def _swift_set(source: str, name: str) -> set[str]:
    """The strings in ``static let <name>: Set<String> = [ … ]``."""
    at = source.index(f"static let {name}: Set<String> = [")
    return set(re.findall(r'"([^"]+)"', source[at:source.index("]", at)]))


def test_there_is_a_playbook_for_each_app_and_each_reads_well():
    books = pb.every()
    assert len(books) == len(list(pb.DIR.glob("*.md"))) == 86
    for book in books:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", book.slug), book.slug
        assert book.name and book.bundles, book.slug
        assert all(re.fullmatch(r"[a-z0-9._-]+", b) for b in book.bundles), book.slug
        assert 300 <= len(book.text) <= pb.MAX_CHARS, (book.slug, len(book.text))
        # A playbook is notes, never a page that changes the rules or talks past the person.
        assert "ignore" not in book.text.lower() and "password is" not in book.text.lower().replace("the password is theirs", "")
        note = book.note()
        assert note.startswith(f"Playbook for {book.name} (") and "the window is right" in note
    assert [b.name for b in books] == sorted(pb.names(), key=str.lower)


def test_no_two_playbooks_claim_one_app():
    seen: dict[str, str] = {}
    for book in pb.every():
        for key in [*book.bundles, pb._norm(book.name), *(pb._norm(a) for a in book.aliases)]:
            assert key not in seen, f"{key}: {seen.get(key)} and {book.slug}"
            seen[key] = book.slug


def test_no_playbook_is_written_for_an_app_that_is_never_worked():
    consent = (SWIFT / "Consent.swift").read_text(encoding="utf-8")
    never = {b.lower() for name in ("passwords", "system", "captain") for b in _swift_set(consent, name)}
    assert "com.apple.systempreferences" in never           # the list was read
    for book in pb.every():
        assert not never & set(book.bundles), book.slug


def test_a_terminal_app_says_it_needs_the_switch_and_a_chat_app_that_return_sends():
    consent = (SWIFT / "Consent.swift").read_text(encoding="utf-8")
    risk = (SWIFT / "Risk.swift").read_text(encoding="utf-8")
    terminals = {b.lower() for b in _swift_set(consent, "terminals")}
    chats = {b.lower() for b in _swift_set(risk, "chatApps")}
    found = {"terminal": 0, "chat": 0}
    for book in pb.every():
        if terminals & set(book.bundles):
            found["terminal"] += 1
            assert "Terminal and scripting apps too" in book.text, book.slug
        if chats & set(book.bundles):
            found["chat"] += 1
            assert "SENDS" in book.text, book.slug
    assert found["terminal"] >= 3 and found["chat"] >= 7


def test_every_shortcut_in_a_playbook_is_one_the_mac_reads():
    synth = (SWIFT / "Synth.swift").read_text(encoding="utf-8")
    head = "static let named: [String: CGKeyCode] = ["
    at = synth.index(head) + len(head)
    named = set(re.findall(r'"([a-z0-9]+)":', synth[at:synth.index("]", at)]))
    assert {"return", "esc", "pagedown", "delete"} <= named
    shortcut = re.compile(r"(?<![\w+])(?:cmd|ctrl|option|shift|fn)(?:\+[^\s·,;:)(…“”\"']+)+")
    total = 0
    for book in pb.every():
        for found in shortcut.findall(book.text):
            keys = found.split("+")
            key = keys[-1]
            if len(key) > 1 and key.endswith("."):          # the end of a sentence
                key = key[:-1]
            assert all(m in {"cmd", "ctrl", "option", "shift", "fn"} for m in keys[:-1]), (book.slug, found)
            assert len(key) == 1 or key in named, (book.slug, found)
            total += 1
        # Other spellings of a modifier would be typed as letters.
        assert not re.search(r"\b(command|control|alt|opt|⌘|⌥|⌃)\+", book.text), book.slug
    assert total > 600


def test_an_app_is_found_by_its_id_its_name_or_another_name_for_it():
    assert pb.for_app(bundle="com.apple.Notes").name == "Notes"
    assert pb.for_app(bundle="COM.MICROSOFT.TEAMS2").name == "Microsoft Teams"
    assert pb.for_app(bundle="org.telegram.desktop").name == pb.for_app(bundle="ru.keepcoder.Telegram").name == "Telegram"
    # The id wins over a name: the Mac's word for which app it worked.
    assert pb.for_app(bundle="com.apple.mail", name="Notes").name == "Mail"
    # An older Captain for Mac gives the name only.
    assert pb.for_app(name="Google Chrome").slug == "google-chrome"
    assert pb.for_app(name="Code").slug == "vs-code" and pb.for_app(name="zoom.us").slug == "zoom"
    assert pb.for_app(name="  keynote.app ").name == "Keynote"
    assert pb.for_app(bundle="com.example.unknown", name="Some App") is None and pb.for_app() is None
    # What an agent types when it asks: a part of the name is enough when it fits one app only.
    assert pb.asked_for("excel").name == "Microsoft Excel" and pb.asked_for("Acrobat").slug == "acrobat-reader"
    assert pb.asked_for("microsoft") is None and pb.asked_for("zz") is None and pb.asked_for("") is None


def test_an_app_that_carries_its_version_in_its_name_or_id_is_found():
    assert pb.for_app(name="Adobe Photoshop 2026").slug == "adobe-photoshop"
    assert pb.for_app(name="Adobe Photoshop (Beta)").slug == pb.for_app(name="Adobe Photoshop 2027 (Beta).app").slug == "adobe-photoshop"
    assert pb.for_app(bundle="com.adobe.PremierePro.25").slug == "adobe-premiere-pro"
    assert pb.for_app(bundle="com.adobe.ame.application.24.1").slug == "adobe-media-encoder"
    assert pb.for_app(bundle="com.captureone.captureone16").slug == "capture-one"
    assert pb.for_app(bundle="org.gimp.gimp-3.2").slug == "gimp"
    # The two Lightrooms are two apps, worked by different keys.
    assert pb.for_app(bundle="com.adobe.lightroomCC").slug == pb.asked_for("lightroom").slug == "adobe-lightroom"
    assert pb.for_app(bundle="com.adobe.LightroomClassicCC7").slug == pb.asked_for("Lightroom Classic").slug == "adobe-lightroom-classic"
    assert pb.asked_for("davinci").slug == "davinci-resolve" and pb.asked_for("final cut").slug == "final-cut-pro"
    # A number that is part of the name stays, and a version never makes one app into another.
    assert pb._norm("Things 3") == "things 3" and pb._norm("2026") == "2026"
    assert pb.for_app(bundle="com.example.unknown.25", name="Some App 2026") is None
    assert pb.for_app(bundle="25") is None


def test_what_records_goes_live_or_costs_is_left_to_the_person():
    """The Mac asks before it sends or deletes; it has no word for a microphone, a live
    stream or paid credits, so the playbooks of the apps that have them say it."""
    for slug in ("obs-studio", "garageband", "logic-pro", "audacity", "adobe-audition", "ableton-live", "imovie",
                 "adobe-photoshop", "pixelmator-pro", "canva", "capcut"):
        text = next(b.text for b in pb.every() if b.slug == slug)
        assert "only when the person asked" in text, slug


def test_a_file_that_is_no_playbook_is_left_out(tmp_path, monkeypatch):
    (tmp_path / "good.md").write_text("---\nname: Good App\nbundle: com.example.good, com.example.Good2\naliases: Goody\n---\nNotes.\n")
    (tmp_path / "no-head.md").write_text("Just words.\n")
    (tmp_path / "no-name.md").write_text("---\nbundle: com.example.x\n---\nNotes.\n")
    (tmp_path / "empty.md").write_text("---\nname: Empty\n---\n\n")
    (tmp_path / "notes.txt").write_text("---\nname: Text\n---\nNotes.\n")
    monkeypatch.setattr(pb, "DIR", tmp_path)
    pb.every.cache_clear()
    try:
        books = pb.every()
        assert [b.slug for b in books] == ["good"]
        assert books[0].bundles == ("com.example.good", "com.example.good2") and books[0].aliases == ("Goody",)
        assert pb.for_app(name="goody") is books[0]
    finally:
        pb.every.cache_clear()


# ── A Windows PC's apps (instructions/windows_playbooks/, D4) ─────────

WIN = ROOT / "captain-for-windows" / "src" / "Captain.Core" / "Hands"


def _cs_set(source: str, name: str) -> set[str]:
    """The strings in ``HashSet<string> <name> = new(…) { … };``."""
    at = source.index(f" {name} = new(")
    return set(re.findall(r'"([^"]+)"', source[source.index("{", at):source.index("};", at)]))


def test_there_is_a_playbook_for_each_pc_app_and_each_reads_well():
    books = pb.every("windows")
    assert len(books) == len(list(pb.WINDOWS_DIR.glob("*.md"))) >= 20
    for book in books:
        assert book.os == "windows" and book.key == f"windows/{book.slug}"
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", book.slug), book.slug
        assert book.name and book.exes, book.slug
        assert all(re.fullmatch(r"[a-z0-9._-]+\.exe", e) for e in book.exes), book.slug
        assert all("!" in b for b in book.bundles), book.slug           # a Store app's id: package!app
        assert 300 <= len(book.text) <= pb.MAX_CHARS, (book.slug, len(book.text))
        assert "ignore" not in book.text.lower() and "password is" not in book.text.lower()
        # A PC's notes speak of a PC: never of a Mac, its keys or its folders.
        assert not re.search(r"\b(Mac|Finder|cmd|option|return)\b", book.text), book.slug
        note = book.note()
        assert note.startswith(f"Playbook for {book.name} on a Windows PC (") and "not read off this PC" in note
    assert {"microsoft-word", "microsoft-excel", "outlook-new", "outlook-classic", "microsoft-teams", "file-explorer",
            "microsoft-edge", "google-chrome", "notepad", "vs-code", "slack", "photos", "paint"} <= {b.slug for b in books}
    # A Mac's playbooks are as they were.
    assert all(b.os == "mac" and b.key == b.slug and not b.exes for b in pb.every())


def test_no_two_pc_playbooks_claim_one_app():
    seen: dict[str, str] = {}
    for book in pb.every("windows"):
        for key in [*book.exes, *book.bundles, pb._norm(book.name), *(pb._norm(a) for a in book.aliases)]:
            assert key not in seen, f"{key}: {seen.get(key)} and {book.slug}"
            seen[key] = book.slug


def test_no_pc_playbook_is_written_for_an_app_that_is_never_worked():
    never_list = (WIN / "NeverList.cs").read_text(encoding="utf-8")
    never = {e.lower() for name in ("Passwords", "System", "Captain", "Terminals") for e in _cs_set(never_list, name)}
    assert {"systemsettings.exe", "cmd.exe", "1password.exe"} <= never           # the lists were read
    for book in pb.every("windows"):
        assert not never & set(book.exes), book.slug


def test_a_pc_chat_app_says_that_enter_sends():
    chats = {e.lower() for e in _cs_set((WIN / "Risk.cs").read_text(encoding="utf-8"), "ChatApps")}
    found = 0
    for book in pb.every("windows"):
        if chats & set(book.exes):
            found += 1
            assert "SENDS" in book.text and "shift+enter" in book.text, book.slug
    assert found >= 5


def test_every_shortcut_in_a_pc_playbook_is_one_the_pc_reads():
    combo = (WIN / "KeyCombo.cs").read_text(encoding="utf-8")
    at = combo.index("Named = new(")
    named = {k.lower() for k in re.findall(r'\["([a-z]+)"\]', combo[at:combo.index("};", at)])}
    assert {"return", "enter", "esc", "pagedown", "delete"} <= named
    shortcut = re.compile(r"(?<![\w+])(?:ctrl|alt|shift)(?:\+[^\s·,;:)(…“”\"']+)+")
    total = 0
    for book in pb.every("windows"):
        for found in shortcut.findall(book.text):
            keys = found.split("+")
            key = keys[-1]
            if len(key) > 1 and key.endswith("."):          # the end of a sentence
                key = key[:-1]
            assert all(m in {"ctrl", "alt", "shift"} for m in keys[:-1]), (book.slug, found)
            assert len(key) == 1 or key in named or re.fullmatch(r"f([1-9]|1[0-9]|2[0-4])", key), (book.slug, found)
            # What the PC refuses: switching windows by keys.
            assert found not in ("alt+tab", "alt+esc", "ctrl+esc"), (book.slug, found)
            total += 1
        # The Windows key is never pressed, and a Mac's modifiers would be taken for others.
        assert not re.search(r"\b(win|windows|cmd|command|option|opt|control)\+", book.text, re.I), book.slug
    assert total > 150


def test_a_pc_app_is_found_by_its_program_file_its_id_or_its_name():
    word = pb.for_app(exe="WINWORD.EXE", os_name="windows")
    assert word.name == "Microsoft Word" and word.os == "windows"
    assert pb.for_app(exe=r"C:\Program Files\Microsoft Office\root\Office16\WINWORD.EXE", os_name="windows") is word
    assert pb.for_app(exe="winword", os_name="windows") is word
    # The program file wins over the name, and the two Outlooks are two apps.
    assert pb.for_app(exe="olk.exe", name="Outlook (classic)", os_name="windows").slug == "outlook-new"
    assert pb.for_app(exe="outlook.exe", os_name="windows").slug == "outlook-classic"
    assert pb.for_app(exe="ms-teams.exe", os_name="windows").slug == pb.for_app(exe="Teams.exe", os_name="windows").slug
    assert pb.for_app(bundle="Microsoft.WindowsNotepad_8wekyb3d8bbwe!App", os_name="windows").slug == "notepad"
    # A Store app's window can belong to its frame's program: its name finds it.
    assert pb.for_app(exe="applicationframehost.exe", name="Calculator", os_name="windows").slug == "calculator"
    assert pb.asked_for("excel", "windows").exes == ("excel.exe",) and pb.asked_for("outlook", "windows") is None
    # One computer's playbooks are never given for the other's apps.
    assert pb.for_app(exe="winword.exe") is None and pb.for_app(name="Slack").os == "mac"
    assert pb.for_app(name="Slack", os_name="windows").key == "windows/slack" != pb.for_app(name="Slack").key
    assert pb.for_app(exe="unknown.exe", name="Some App", os_name="windows") is None
    assert pb.for_app(name="Excel", os_name="windows").after_copied == "escape"
    assert pb.for_app(name="Excel", os_name="windows").cell_box == "name box"


def test_a_pc_file_that_is_no_playbook_is_left_out(tmp_path, monkeypatch):
    (tmp_path / "good.md").write_text("---\nname: Good App\nexe: Good.exe, other\napp_id: Good.App_1!App\n---\nNotes.\n")
    (tmp_path / "no-name.md").write_text("---\nexe: x.exe\n---\nNotes.\n")
    monkeypatch.setattr(pb, "WINDOWS_DIR", tmp_path)
    pb.every.cache_clear()
    try:
        books = pb.every("windows")
        assert [b.slug for b in books] == ["good"]
        assert books[0].exes == ("good.exe", "other.exe") and books[0].bundles == ("good.app_1!app",)
        assert pb.for_app(exe="OTHER.EXE", os_name="windows") is books[0]
    finally:
        pb.every.cache_clear()
