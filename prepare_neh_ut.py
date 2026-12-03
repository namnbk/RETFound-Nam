#!/usr/bin/env python3
"""
Prepare the NEH_UT 2021 Labeled Retinal OCT dataset (Normal / Drusen / CNV) for RETFound.

Reads data_information.csv, applies a label scheme, makes ONE patient-level split
stratified by patient class, converts every B-scan to an RGB PNG and writes an
ImageFolder tree:

    <out>/{train,val,test}/{CNV,DRUSEN,NORMAL}/<Class>_p<ID>_<Eye>_<file stem>.png

Key points
  * Patient ID is only unique WITHIN a class folder (161 IDs for 441 patients), so the
    patient key is (Class, Patient ID). Both eyes of a patient go to the same split.
  * The CSV lists some files twice; duplicates (by Directory) are dropped.
  * label scheme "worst" (default): keep only B-scans whose Label == patient Class
    (paper's option 2, 12,649 images). "all": keep everything, label = per-B-scan Label
    (paper's option 1, 16,822 images; noisier).
  * Class folders are upper-case CNV / DRUSEN / NORMAL, so ImageFolder's sorted order
    (CNV=0, DRUSEN=1, NORMAL=2) matches the Kermany OCT2017 folders.
  * Writes splits.json (patient lists, reusable) and manifest.csv (one row per image),
    then asserts no patient appears in two splits.

Only needs the standard library + Pillow.

Example:
  python prepare_neh_ut.py \
      --src "C:/Users/OCT3/Documents/Nam/AI Diagnosis/Labeled Retinal OCT Dataset" \
      --out ./neh_ut
"""
import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from PIL import Image

CLASSES = ["CNV", "DRUSEN", "NORMAL"]


def parse_args():
    ap = argparse.ArgumentParser("Prepare NEH_UT OCT dataset as an ImageFolder tree")
    ap.add_argument("--src", required=True,
                    help="Folder holding data_information.csv and NEH_UT_2021RetinalOCTDataset/")
    ap.add_argument("--out", default="./neh_ut")
    ap.add_argument("--label_scheme", choices=["worst", "all"], default="worst")
    ap.add_argument("--val_size", type=float, default=0.10)
    ap.add_argument("--test_size", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resize", type=int, default=0,
                    help="Optional: resize every image to SxS (squashes 768x496). Default 0 = keep native size.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry_run", action="store_true", help="Print the split summary, write nothing.")
    return ap.parse_args()


def split_patients(keys_by_class, val_size, test_size, seed):
    """keys_by_class: {class: [patient_key,...]} -> {patient_key: split}, stratified by class."""
    rng = random.Random(seed)
    assign = {}
    for cls in sorted(keys_by_class):
        keys = sorted(keys_by_class[cls])
        rng.shuffle(keys)
        n = len(keys)
        n_test = round(n * test_size)
        n_val = round(n * val_size)
        for i, k in enumerate(keys):
            assign[k] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return assign


def convert(job):
    src, dst, size = job
    im = Image.open(src).convert("RGB")
    if size:
        im = im.resize((size, size), Image.BICUBIC)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    im.save(dst, format="PNG")
    return dst


def main():
    a = parse_args()
    src = Path(a.src)
    img_root = src / "NEH_UT_2021RetinalOCTDataset"
    with open(src / "data_information.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # 1) patient-level split (all patients, regardless of label scheme, so the split is
    #    identical for both schemes)
    keys_by_class = defaultdict(set)
    for r in rows:
        keys_by_class[r["Class"].upper()].add((r["Class"].upper(), int(r["Patient ID"])))
    assign = split_patients(keys_by_class, a.val_size, a.test_size, a.seed)

    # 2) label scheme -> manifest
    manifest, seen, n_dup = [], set(), 0
    for r in rows:
        if r["Directory"] in seen:  # the CSV lists some files twice
            n_dup += 1
            continue
        seen.add(r["Directory"])
        cls, label = r["Class"].upper(), r["Label"].upper()
        if a.label_scheme == "worst" and cls != label:
            continue
        key = (cls, int(r["Patient ID"]))
        split = assign[key]
        stem = Path(r["Directory"]).stem  # e.g. 008_CNV; unique within a patient/eye folder
        name = f"{cls}_p{key[1]}_{r['Eye']}_{stem}.png"
        manifest.append({
            "split": split, "label": label, "patient_class": cls, "patient_id": key[1],
            "eye": r["Eye"], "bscan": r["B-scan"], "src": str(img_root / r["Directory"]),
            "dst": str(Path(a.out) / split / label / name),
        })

    # 3) leakage check + summary
    split_of = defaultdict(set)
    for m in manifest:
        split_of[(m["patient_class"], m["patient_id"])].add(m["split"])
    assert all(len(v) == 1 for v in split_of.values()), "a patient appears in >1 split"

    print(f"duplicate CSV rows skipped: {n_dup}")
    assert len({m["dst"] for m in manifest}) == len(manifest), "output file names collide"
    print(f"label scheme: {a.label_scheme}   images: {len(manifest)}   patients: {len(split_of)}")
    print(f"{'split':6s} {'patients':>8s} " + " ".join(f"{c:>7s}" for c in CLASSES) + "   total")
    for s in ["train", "val", "test"]:
        n_pat = sum(1 for k, v in split_of.items() if s in v)
        cnt = Counter(m["label"] for m in manifest if m["split"] == s)
        print(f"{s:6s} {n_pat:8d} " + " ".join(f"{cnt[c]:7d}" for c in CLASSES) + f"   {sum(cnt.values())}")
    if a.dry_run:
        return

    # 4) write files
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(m["src"], m["dst"], a.resize) for m in manifest]
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(convert, jobs, chunksize=32), 1):
            if i % 2000 == 0 or i == len(jobs):
                print(f"  converted {i}/{len(jobs)}", flush=True)

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)
    splits = {s: sorted(f"{k[0]}/{k[1]}" for k, v in split_of.items() if s in v)
              for s in ["train", "val", "test"]}
    with open(out / "splits.json", "w", encoding="utf-8") as f:
        json.dump({"seed": a.seed, "label_scheme": a.label_scheme, "val_size": a.val_size,
                   "test_size": a.test_size, "patient_key": "Class/PatientID", "splits": splits}, f, indent=1)
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
