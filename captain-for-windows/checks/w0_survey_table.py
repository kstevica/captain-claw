"""Prints a --survey report (JSON) as a Markdown table: one row per app, numbers only."""
import json, sys

rows = json.load(open(sys.argv[1], encoding="utf-8"))
print("| App | Frameworks | Nodes | Controls | Labelled | Press kinds that take a press | Fields settable | First read ms | Read ms (by level) | ms / 100 nodes | One call ms (nodes) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for r in rows:
    if "outline" not in r:
        print(f"| {r['app']} | {r.get('state') or r.get('error', '')} | | | | | | | | | |")
        continue
    o = r["outline"]
    fw = sorted(o["frameworks"].items(), key=lambda kv: -kv[1])
    fw = ", ".join(k for k, v in fw if k != "(none)" and v >= max(2, o["nodes"] // 20)) or "-"
    pk = f"{o['press_kind_take_press']}/{o['press_kind']}"
    if o["press_kind_default_action_only"]:
        pk += f" (+{o['press_kind_default_action_only']} default action only)"
    one = r["one_call"]
    deadline = " (hit the limit)" if o["hit_deadline"] else ""
    print(f"| {r['app']} | {fw} | {o['nodes']}{deadline} | {o['controls']} | {o['labelled_pct']}% | {pk} | "
          f"{o['fields_settable']}/{o['fields']} | {r['ms_first_read']} | {o['ms']} | {o['ms_per_100_nodes']} | "
          f"{one['ms']} ({one['nodes']}{', failed' if one['error'] else ''}) |")
