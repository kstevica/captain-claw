"""Prints a --hands-trial report (JSON on stdin or a file) as one line per condition.
OK/no is whether the act worked; +F: the window came to the front; +f0: it was in front when the act returned;
+U: a minimized window came back."""
import json, sys

d = json.load(open(sys.argv[1], encoding="utf-8") if len(sys.argv) > 1 else sys.stdin)
for kind in ("forms", "wpf", "web"):
    k = d.get(kind)
    if not k:
        continue
    print(f"== {kind}: came_front_on_start={k.get('came_front_on_start')} controls={k.get('controls_found')} error={k.get('error')}")
    print("   bring_to_front:", k.get("bring_to_front"))
    for cond, acts in (k.get("conditions") or {}).items():
        if not isinstance(acts, dict):
            continue
        cells, notes = [], {}
        for name, r in acts.items():
            if not isinstance(r, dict):
                continue
            flag = ("OK" if r["ok"] else "no") + ("+F" if r.get("took_front") else "") \
                + ("+f0" if r.get("front_when_the_act_returned") else "") + ("+U" if r.get("unminimized") else "")
            if r.get("app_was_told") is False:
                flag += "(app not told)"
            if r.get("click_event_heard") is False:
                flag += "(no Click event)"
            cells.append(f"{name}={flag}")
            if r.get("note") and not r["ok"]:
                notes[name] = r["note"]
        print(f"   {cond}: " + "  ".join(cells))
        if notes:
            print(f"     notes: {notes}")
