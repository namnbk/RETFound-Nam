#!/usr/bin/env python3
"""Collect every <root>/*/metrics.json into summary.csv and summary.md.

Works for binary (DME vs NORMAL) and multi-class runs. For multi-class runs the main
table holds the macro metrics and a second table holds the per-class point estimates.
"""
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "output_dir/cross_domain_2cls")
PER_CLASS_PREFIXES = ("sens_", "spec_", "prec_", "f1_", "auc_")

rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("*/metrics.json"))]
if not rows:
    sys.exit(f"no metrics.json found under {root}")

order = {"finetune": 0, "lp": 1}
rows.sort(key=lambda r: (order.get(r["adaptation"], 9), r["train_data"], r["test_data"], r["test_name"]))

all_keys = list(rows[0]["metrics"].keys())
KEYS = [k for k in all_keys if not k.startswith(PER_CLASS_PREFIXES) or k in ("f1",)]
PER_KEYS = [k for k in all_keys if k.startswith(PER_CLASS_PREFIXES) and k != "f1"]


def counts(r):
    cc = r.get("class_counts") or {"DME": r.get("n_dme"), "NORMAL": r.get("n_normal")}
    return "/".join(str(v) for v in cc.values())


def fmt(r, k):
    v, (lo, hi) = r["metrics"][k], r["ci95_bootstrap"][k]
    if v != v:
        return "nan"
    return f"{v:.3f} [{lo:.3f}-{hi:.3f}]" if lo is not None else f"{v:.3f}"


with open(root / "summary.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["adaptation", "train_data", "test_name", "n_images", "class_counts", "loss"]
               + all_keys + [k + "_ci_lo" for k in all_keys] + [k + "_ci_hi" for k in all_keys])
    for r in rows:
        w.writerow([r["adaptation"], r["train_data"], r["test_name"], r["n_images"], counts(r),
                    f"{r['loss']:.4f}"]
                   + [r["metrics"][k] for k in all_keys]
                   + [r["ci95_bootstrap"][k][0] for k in all_keys]
                   + [r["ci95_bootstrap"][k][1] for k in all_keys])

classes = " / ".join((rows[0].get("class_counts") or {"DME": 0, "NORMAL": 0}).keys())
with open(root / "summary.md", "w", encoding="utf-8") as f:
    f.write(f"| Adaptation | Train | Test set | n ({classes}) | " + " | ".join(KEYS) + " |\n")
    f.write("|" + "---|" * (4 + len(KEYS)) + "\n")
    for r in rows:
        f.write(f"| {r['adaptation']} | {r['train_data']} | {r['test_name']} | {r['n_images']} "
                f"({counts(r)}) | " + " | ".join(fmt(r, k) for k in KEYS) + " |\n")
    if PER_KEYS:
        f.write("\n**Per-class (point estimates; CIs are in summary.csv / metrics.json)**\n\n")
        f.write("| Adaptation | Train | Test set | " + " | ".join(PER_KEYS) + " |\n")
        f.write("|" + "---|" * (3 + len(PER_KEYS)) + "\n")
        for r in rows:
            f.write(f"| {r['adaptation']} | {r['train_data']} | {r['test_name']} | "
                    + " | ".join(f"{r['metrics'][k]:.3f}" for k in PER_KEYS) + " |\n")
print(f"{len(rows)} runs -> {root/'summary.csv'}, {root/'summary.md'}")
