"""Double-check of scripts/compare_breast_resolution.py with every BreastMNIST image used for testing.

The first check tests on the 156 official test images, where a difference of 2-3 points is noise. Here all 780 images
(train + validation + test of BreastMNIST) are pooled and evaluated by stratified 5-fold cross-validation, repeated with
different fold splits. Every image is then predicted 'out of fold' (by models that never saw it) once per repeat, so each
resolution is scored on 780 images instead of 156, and the resolutions can be compared on the very same images.

Per fold (all fitted on the training part only): StandardScaler -> PCA(6) -> StandardScaler, then logistic regression,
the tiny MLP and the 6-qubit VQC (CNOT ring, PennyLane default.qubit). 15% of the training part is held out for early
stopping, as in the main experiments. Same frozen ResNet18 features as before (smaller images upsampled to 224).

Output: pooled out-of-fold accuracy / AUC per resolution and model (mean over the repeats), and a paired bootstrap over
the 780 images for the differences between resolutions (95% interval).

    uv run python scripts/compare_breast_resolution_crossval.py          # about 15-25 min
    QCANCER_CV_REPEATS=1 uv run python scripts/compare_breast_resolution_crossval.py     # quick test
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
warnings.filterwarnings("ignore")

from compare_breast_resolution import LR_CLASSICAL, LR_QUANTUM, RESOLUTIONS, extract, load, make_backbone  # noqa: E402
from qcancer.core import FeaturePipeline, predict_proba, train_model  # noqa: E402

REPEATS = int(os.environ.get("QCANCER_CV_REPEATS", 3))
FOLDS = 5
BOOTSTRAPS = 2000
OUT = ROOT / "results" / "E2_breast_resolution_crossval.csv"
OUT_DIFF = ROOT / "results" / "E2_breast_resolution_crossval_differences.csv"
MODELS = ["Logistic regression, 6 PCA features", "MLP (6 features)", "VQC, CNOT ring (6 features)"]
torch.set_num_threads(2)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def all_features(net, size):
    """Features of every BreastMNIST image (train + val + test pooled) at one resolution."""
    imgs, y = load(size)
    feats = np.concatenate([extract(net, imgs[s]) for s in ("train", "val", "test")])
    return feats, np.concatenate([y[s] for s in ("train", "val", "test")]).astype(int)


def out_of_fold(F, y, repeat):
    """Out-of-fold probabilities of the three models for one fold split: {model name: (N,) array}."""
    probs = {m: np.zeros(len(y)) for m in MODELS}
    folds = StratifiedKFold(FOLDS, shuffle=True, random_state=repeat)
    for k, (tr, te) in enumerate(folds.split(F, y)):
        tr, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=repeat * 100 + k)
        pipe = FeaturePipeline(6).fit(F[tr])
        Ztr, Zva, Zte = pipe(F[tr]), pipe(F[va]), pipe(F[te])
        lr6 = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Ztr, y[tr])
        probs[MODELS[0]][te] = lr6.predict_proba(Zte)[:, 1]
        seed = repeat * 100 + k
        for name, spec, lr in [(MODELS[1], {"kind": "mlp", "hidden": [3], "n_out": 1}, LR_CLASSICAL),
                               (MODELS[2], {"kind": "vqc", "n_qubits": 6, "n_out": 1}, LR_QUANTUM)]:
            model, _ = train_model(spec, Ztr, y[tr], Zva, y[va], lr, seed)
            probs[name][te] = predict_proba(model, Zte)
    return probs


def main():
    net = make_backbone("resnet18")
    log(f"{FOLDS}-fold cross-validation x {REPEATS} repeats on all BreastMNIST images")
    feats, y = {}, None
    for size in RESOLUTIONS:
        feats[size], y_size = all_features(net, size)
        assert y is None or np.array_equal(y, y_size)       # same images in the same order at every resolution
        y = y_size
        log(f"   features at {size}x{size}: {feats[size].shape}")
    log(f"{len(y)} images, {int(y.sum())} malignant / {int((1 - y).sum())} normal or benign (malignant = 1)")

    rows, pooled = [], {(s, m): [] for s in RESOLUTIONS for m in MODELS}
    for size in RESOLUTIONS:
        for r in range(REPEATS):
            probs = out_of_fold(feats[size], y, r)
            for m in MODELS:
                pooled[(size, m)].append(probs[m])
                rows.append({"resolution": size, "model": m, "repeat": r, "n_images": len(y),
                             "accuracy": accuracy_score(y, probs[m] >= 0.5), "auc": roc_auc_score(y, probs[m])})
        log(f"   {size}x{size} done")
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)

    # one probability per image: the mean over the repeats (each repeat's value comes from models that never saw the image)
    avg = {k: np.mean(v, 0) for k, v in pooled.items()}
    summary = df.groupby(["model", "resolution"]).agg(acc=("accuracy", "mean"), acc_sd=("accuracy", "std"),
                                                       auc=("auc", "mean"), auc_sd=("auc", "std")).reset_index()
    print(f"\n== pooled out-of-fold results on all {len(y)} images (mean +- sd over {REPEATS} repeats of the fold split)")
    for m in MODELS:
        print(f"  {m}")
        for _, r in summary[summary.model == m].iterrows():
            print(f"      {int(r.resolution):>3}x{int(r.resolution):<3}  acc {r.acc:.3f} +- {np.nan_to_num(r.acc_sd):.3f}   "
                  f"AUC {r.auc:.3f} +- {np.nan_to_num(r.auc_sd):.3f}")

    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(BOOTSTRAPS)]
    idx = [i for i in idx if 0 < y[i].sum() < len(i)]
    pairs = [(224, 28), (224, 64), (224, 128), (128, 28), (128, 64), (64, 28)]
    diffs = []
    print(f"\n== paired bootstrap over the {len(y)} images ({len(idx)} resamples): AUC and accuracy difference, 95% interval")
    for m in MODELS:
        print(f"  {m}")
        for a, b in pairs:
            pa, pb = avg[(a, m)], avg[(b, m)]
            d_auc = np.array([roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]) for i in idx])
            d_acc = np.array([accuracy_score(y[i], pa[i] >= 0.5) - accuracy_score(y[i], pb[i] >= 0.5) for i in idx])
            row = {"model": m, "a": a, "b": b,
                   "auc_diff": roc_auc_score(y, pa) - roc_auc_score(y, pb), "auc_lo": np.percentile(d_auc, 2.5),
                   "auc_hi": np.percentile(d_auc, 97.5),
                   "acc_diff": accuracy_score(y, pa >= 0.5) - accuracy_score(y, pb >= 0.5),
                   "acc_lo": np.percentile(d_acc, 2.5), "acc_hi": np.percentile(d_acc, 97.5)}
            diffs.append(row)
            print(f"      {a:>3} vs {b:<3}  AUC {100 * row['auc_diff']:+5.1f} [{100 * row['auc_lo']:+5.1f}, {100 * row['auc_hi']:+5.1f}]"
                  f"   acc {100 * row['acc_diff']:+5.1f} [{100 * row['acc_lo']:+5.1f}, {100 * row['acc_hi']:+5.1f}]")
    pd.DataFrame(diffs).to_csv(OUT_DIFF, index=False)
    log(f"saved {OUT} and {OUT_DIFF}")


if __name__ == "__main__":
    main()
