#!/usr/bin/env python3
"""
Build a class-subset view of an ImageFolder dataset WITHOUT copying images.

For every <split>/<class> folder of the source it creates a link in the destination
(directory symlink, or an NTFS junction on Windows when symlinks are not allowed).
Used to train on the 3 Kermany classes shared with NEH_UT (CNV, DRUSEN, NORMAL):

  python make_class_subset.py \
      --src "C:/Users/OCT3/Documents/Nam/AI Diagnosis/Kermany et al_/OCT2017/OCT2017" \
      --dst ./kermany3 --classes CNV DRUSEN NORMAL
"""
import argparse
import os
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--classes", nargs="+", required=True)
ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
a = ap.parse_args()

for s in a.splits:
    (Path(a.dst) / s).mkdir(parents=True, exist_ok=True)
    for c in a.classes:
        src = Path(a.src, s, c).resolve()
        dst = Path(a.dst, s, c)
        assert src.is_dir(), f"missing {src}"
        if dst.exists():
            continue
        try:
            os.symlink(src, dst, target_is_directory=True)
        except OSError:  # no symlink privilege on Windows -> junction
            subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True,
                           stdout=subprocess.DEVNULL)
        print(f"{dst} -> {src}")
