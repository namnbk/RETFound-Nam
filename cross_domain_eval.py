#!/usr/bin/env python3
"""
Evaluate a trained (fine-tuned or linear-probe) RETFound checkpoint on one or more
splits of an ImageFolder dataset, and record a full set of metrics.

Handles binary and multi-class experiments (--classes, default DME NORMAL):
  - Binary: class index 0 is the positive class (DME). Metrics are the classic
    sensitivity / specificity / PPV / F1 set.
  - Multi-class (e.g. --classes CNV DRUSEN NORMAL): macro metrics (accuracy, balanced
    accuracy, macro one-vs-rest AUC, macro F1, kappa, MCC) plus per-class
    sens_/spec_/prec_/f1_/auc_<CLASS>.
  - --classes lists the class folders to use, in sorted order; other folders in the
    dataset root are ignored (e.g. evaluate on the 4-class Kermany OCT2017 restricted
    to CNV DRUSEN NORMAL without copying anything).
  - Preprocessing is the SAME eval transform used during training/validation
    (util.datasets.build_transform: bicubic resize -> center crop -> ImageNet norm).
  - Several splits can be pooled (e.g. --splits train val test = "whole dataset").

All metrics get a 95% bootstrap CI, and the confusion matrix and cross-entropy loss are
recorded. Per-image probabilities are saved so thresholds / extra analyses can be done
later without re-running inference.

Examples:
  # binary (original experiment)
  python cross_domain_eval.py \
      --checkpoint output_dir/retfound_dinov2_oct2017_2cls_finetune/checkpoint-best.pth \
      --data_path ./octdl --splits train val test --test_name octdl_all
  # 3-class
  python cross_domain_eval.py \
      --checkpoint output_dir/retfound_dinov2_neh_ut_3cls_finetune/checkpoint-best.pth \
      --data_path ./neh_ut --splits test --classes CNV DRUSEN NORMAL \
      --out_root output_dir/cross_domain_3cls
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (average_precision_score, cohen_kappa_score,
                             matthews_corrcoef, roc_auc_score)
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets

import models_vit as models
from util.datasets import build_transform


def parse_args():
    ap = argparse.ArgumentParser("Cross-domain evaluation (binary or multi-class)")
    ap.add_argument("--checkpoint", required=True, help="Path to checkpoint-best.pth")
    ap.add_argument("--data_path", required=True, help="Dataset root with <split>/<class>/ images")
    ap.add_argument("--splits", nargs="+", default=["test"], help="Splits to pool, e.g. test or train val test")
    ap.add_argument("--classes", nargs="+", default=["DME", "NORMAL"],
                    help="Class folders to use, in sorted order (index 0 = positive class when binary)")
    ap.add_argument("--test_name", default=None, help="Label for the evaluation set (default: <data dir>_<splits>)")
    ap.add_argument("--out_root", default="output_dir/cross_domain_2cls")
    ap.add_argument("--run_name", default=None, help="Output folder name (default: <train task>__on__<test_name>)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_boot", type=int, default=1000, help="Bootstrap resamples for 95%% CIs")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    targs = ckpt["args"]  # training-time args: model, input_size, nb_classes, task, ...
    if targs.model == "RETFound_mae":
        model = models.__dict__[targs.model](
            img_size=targs.input_size, num_classes=targs.nb_classes,
            drop_path_rate=0.0, global_pool=targs.global_pool)
    else:
        model = models.__dict__[targs.model](
            num_classes=targs.nb_classes, drop_path_rate=0.0, args=targs)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model, targs, ckpt.get("epoch", -1)


class ClassSubsetFolder(datasets.ImageFolder):
    """ImageFolder restricted to a given list of class folders (others are ignored)."""

    def __init__(self, root, classes, **kw):
        self._wanted = list(classes)
        super().__init__(root, **kw)

    def find_classes(self, directory):
        missing = [c for c in self._wanted if not os.path.isdir(os.path.join(directory, c))]
        if missing:
            raise FileNotFoundError(f"{directory}: missing class folders {missing}")
        return self._wanted, {c: i for i, c in enumerate(self._wanted)}


def build_eval_set(data_path, splits, targs, classes):
    # Identical eval preprocessing as training-time validation/test.
    tf = build_transform("test", targs)
    assert classes == sorted(classes), "--classes must be in sorted order (matches training ImageFolder)"
    assert len(classes) == targs.nb_classes, \
        f"--classes has {len(classes)} entries but the model has {targs.nb_classes} outputs"
    parts, split_of = [], []
    for s in splits:
        ds = ClassSubsetFolder(os.path.join(data_path, s), classes, transform=tf)
        parts.append(ds)
        split_of += [s] * len(ds)
    paths = [p for ds in parts for p, _ in ds.samples]
    return ConcatDataset(parts), paths, split_of


@torch.no_grad()
def infer(model, dataset, args):
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)
    logits_all, y_all = [], []
    for x, y in loader:
        x = x.to(args.device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=args.device.startswith("cuda")):
            out = model(x)
        logits_all.append(out.float().cpu())
        y_all.append(y)
    return torch.cat(logits_all), torch.cat(y_all).numpy()


def _div(a, b):
    return float(a) / float(b) if b else float("nan")


def _binary_metrics(y, prob):
    """Class index 0 = positive. Keys are unchanged from the original 2-class version."""
    p_pos = prob[:, 0]
    pred = prob.argmax(1)
    pos, ppos = (y == 0), (pred == 0)
    tp = int((pos & ppos).sum()); fn = int((pos & ~ppos).sum())
    fp = int((~pos & ppos).sum()); tn = int((~pos & ~ppos).sum())
    sens, spec = _div(tp, tp + fn), _div(tn, tn + fp)
    ppv, npv = _div(tp, tp + fp), _div(tn, tn + fn)
    both = pos.any() and (~pos).any()
    return {
        "accuracy": _div(tp + tn, len(y)),
        "balanced_accuracy": np.nanmean([sens, spec]),
        "auc_roc": float(roc_auc_score(pos, p_pos)) if both else float("nan"),
        "average_precision": float(average_precision_score(pos, p_pos)) if pos.any() else float("nan"),
        "sensitivity": sens,
        "specificity": spec,
        "ppv_precision": ppv,
        "npv": npv,
        "f1": _div(2 * ppv * sens, ppv + sens) if not np.isnan(ppv + sens) else float("nan"),
        "kappa": float(cohen_kappa_score(y, pred)) if both else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if both else float("nan"),
    }, [[tp, fn], [fp, tn]]


def _multiclass_metrics(y, prob, classes):
    K = len(classes)
    pred = prob.argmax(1)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y, pred), 1)
    per, recs, precs, f1s, aucs, aps = {}, [], [], [], [], []
    for k, c in enumerate(classes):
        is_k, pred_k = (y == k), (pred == k)
        tp = int((is_k & pred_k).sum()); fn = int((is_k & ~pred_k).sum())
        fp = int((~is_k & pred_k).sum()); tn = int((~is_k & ~pred_k).sum())
        sens, spec, prec = _div(tp, tp + fn), _div(tn, tn + fp), _div(tp, tp + fp)
        f1 = _div(2 * prec * sens, prec + sens) if not np.isnan(prec + sens) else float("nan")
        both = is_k.any() and (~is_k).any()
        auc = float(roc_auc_score(is_k, prob[:, k])) if both else float("nan")
        ap = float(average_precision_score(is_k, prob[:, k])) if is_k.any() else float("nan")
        recs.append(sens); precs.append(prec); f1s.append(f1); aucs.append(auc); aps.append(ap)
        per[f"sens_{c}"], per[f"spec_{c}"], per[f"prec_{c}"] = sens, spec, prec
        per[f"f1_{c}"], per[f"auc_{c}"] = f1, auc

    def nm(v):  # nan-mean that stays nan (without a warning) if everything is nan
        return float(np.nanmean(v)) if not np.all(np.isnan(v)) else float("nan")

    multi = len(set(y.tolist())) > 1
    head = {
        "accuracy": float((pred == y).mean()),
        "balanced_accuracy": nm(recs),
        "auc_roc": nm(aucs),  # macro one-vs-rest
        "macro_f1": nm(f1s),
        "macro_precision": nm(precs),
        "average_precision": nm(aps),
        "kappa": float(cohen_kappa_score(y, pred)) if multi else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if multi else float("nan"),
    }
    head.update(per)
    return head, cm.tolist()


def compute_metrics(y, prob, classes):
    """y: class indices; prob: (N, K) softmax probabilities."""
    if len(classes) == 2:
        return _binary_metrics(y, prob)
    return _multiclass_metrics(y, prob, classes)


def bootstrap_ci(y, prob, classes, n_boot, seed):
    rng = np.random.default_rng(seed)
    n, rows = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        rows.append(compute_metrics(y[idx], prob[idx], classes)[0])
    ci = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], dtype=float)
        ci[k] = ([float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
                 if np.isfinite(v).any() else [None, None])
    return ci


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    model, targs, epoch = load_model(args.checkpoint, args.device)
    classes = args.classes

    test_name = args.test_name or f"{Path(args.data_path).name}_{'+'.join(args.splits)}"
    run_name = args.run_name or f"{targs.task}__on__{test_name}"
    out_dir = Path(args.out_root) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset, paths, split_of = build_eval_set(args.data_path, args.splits, targs, classes)
    print(f"[{run_name}] {len(dataset)} images from {args.data_path} splits={args.splits} classes={classes}")
    logits, y = infer(model, dataset, args)

    prob = F.softmax(logits, dim=1).numpy()
    pred = prob.argmax(1)
    loss = float(F.cross_entropy(logits, torch.from_numpy(y)).item())

    metrics, cm = compute_metrics(y, prob, classes)
    ci = bootstrap_ci(y, prob, classes, args.n_boot, args.seed)
    class_counts = {c: int((y == i).sum()) for i, c in enumerate(classes)}

    result = {
        "run_name": run_name,
        "train_task": targs.task,
        "adaptation": getattr(targs, "adaptation", None),
        "train_data": os.path.basename(os.path.normpath(targs.data_path)),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": int(epoch),
        "test_data": os.path.basename(os.path.normpath(args.data_path)),
        "test_splits": args.splits,
        "test_name": test_name,
        "input_size": targs.input_size,
        "n_images": int(len(y)),
        "classes": classes,
        "class_counts": class_counts,
        "positive_class": classes[0] if len(classes) == 2 else None,
        "threshold": 0.5,
        "loss": loss,
        "metrics": metrics,
        "ci95_bootstrap": ci,
        "n_boot": args.n_boot,
        "confusion_matrix": {"order": f"rows=true {classes}, cols=pred {classes}"
                                      + (" ([[TP,FN],[FP,TN]])" if len(classes) == 2 else ""),
                             "matrix": cm},
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "split", "true", "pred"] + [f"prob_{c}" for c in classes])
        for p, s, t, pr, pb in zip(paths, split_of, y, pred, prob):
            w.writerow([p, s, classes[t], classes[pr]] + [f"{v:.6f}" for v in pb])

    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=1))
    print(f"confusion (rows=true, cols=pred, order={classes}) = {cm}")
    print(f"saved -> {out_dir}")


if __name__ == "__main__":
    main()
