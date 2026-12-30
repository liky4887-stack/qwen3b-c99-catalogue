#!/usr/bin/env python3
"""Merge the per-shard catalogue artifacts into one table and one JSON.

usage: merge_shards.py <dir-with-catalogue-*-artifact-folders> [out.json]

Each artifact folder holds catalogue.json for one shard. Cases are keyed by id+gen, so
re-runs overwrite rather than duplicate.
"""

import glob
import json
import os
import sys


def main():
    root = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "merged.json")
    cases = {}
    parity = []
    for path in sorted(glob.glob(os.path.join(root, "**", "catalogue.json"), recursive=True)):
        with open(path) as f:
            d = json.load(f)
        if d.get("parity"):
            parity.append(d["parity"])
        for r in d.get("results", []):
            cases[(r.get("id"), r.get("gen"))] = r
    rows = [cases[k] for k in sorted(cases, key=lambda k: (str(k[0]), k[1]))]

    print("| case | lang | prompt tok | gen | first token diff | first logit diff | max abs @diff | max abs all | verdict |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r.get("id"), r.get("lang"), r.get("n_prompt_tokens"), r.get("gen"),
            r.get("first_token_diff_step"), r.get("first_logit_diff_step"),
            r.get("max_abs_at_first_diff"), r.get("max_abs_over_all_steps"), r.get("verdict")))
    ok = sum(1 for r in rows if r.get("verdict") == "PASS")
    print("")
    print("%d cases: %d pass, %d fail, %d incomplete, %d error" % (
        len(rows), ok, sum(1 for r in rows if r.get("verdict") == "FAIL"),
        sum(1 for r in rows if r.get("verdict") == "INCOMPLETE"),
        sum(1 for r in rows if r.get("verdict") == "ERROR")))
    if parity:
        print("engine parity: %s" % json.dumps(parity[0]))

    with open(out, "w") as f:
        json.dump({"results": rows, "parity": parity}, f, indent=1, ensure_ascii=False)
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
