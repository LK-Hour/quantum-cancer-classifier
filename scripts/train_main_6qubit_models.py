"""Train the 6-qubit models used by the web app with PennyLane, run the noise / shots / device study, save to artifacts/.

Same data pipeline and hyper-parameters as notebooks/quantum_cancer_classification.ipynb, plus:
  * BreastMNIST: several training seeds per model; the one with the lowest *validation* loss is kept.
  * PathMNIST: the full official training split (~90k images) for the ideal models.
  * Noise-aware quantum models: trained on PennyLane's noisy simulator (default.mixed + the project's noise model),
    on the full training split as well (exact noisy simulation costs ~30 ms per image per step, so the PathMNIST
    noise-aware models take ~10 h; --path-aware-n-train selects a smaller stratified subset).
  * Study: every quantum model evaluated over a grid of gate error x shots, and under device-like noise profiles
    (qcancer/device_noise_profiles.py). Finite-shot results are averaged over sampling seeds. PathMNIST uses a
    stratified subset of the test set (--study-n-test).
Independent trainings and evaluations run in parallel worker processes (QCANCER_WORKERS).

    uv run python scripts/train_main_6qubit_models.py                 # everything (a few hours on a CPU)
    uv run python scripts/train_main_6qubit_models.py --only breast   # retrain one task, keep the other
"""
import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from medmnist import INFO
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `qcancer` imports
from qcancer.core import (DEVICE, FeatureExtractor, FeaturePipeline, binary_metrics, build_model, load_medmnist,
                          multiclass_metrics, n_params, predict_proba, run_parallel, set_seed, train_many)
from qcancer.device_noise_profiles import DEVICES
from qcancer.quantum_circuits import with_noise

ROOT = Path(__file__).resolve().parents[1]   # project root
ART = Path(os.environ.get("QCANCER_ARTIFACTS", ROOT / "artifacts"))   # trained models (override for test runs)
LR_QUANTUM, LR_CLASSICAL = 0.05, 0.01
NOISE_GRID = [0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
SHOTS_GRID = [100, 1000, 10000, 0]                # 0 = exact expectation values
SHOT_REPEATS = 3
AWARE_LEVELS = {"breast": [0.005, 0.01, 0.02, 0.05], "path": [0.01, 0.02, 0.05]}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def stratified_subset(imgs, labs, n, seed=0):
    if n >= len(labs):
        return imgs, labs
    idx, _ = train_test_split(np.arange(len(labs)), train_size=n, stratify=labs, random_state=seed)
    return imgs[idx], labs[idx]


def entry(model, kind, **extra):
    return {"kind": kind, "state": {k: v.cpu() for k, v in model.state_dict().items()}, "n_params": n_params(model), **extra}


def best_of(results, seeds):
    """(model, val_loss, seed, seconds) with the lowest validation loss."""
    i = int(np.argmin([r[2] for r in results]))
    return results[i][0], results[i][2], seeds[i], results[i][1]


# ---------------------------------------------------------------- evaluation (runs in worker processes)
def _evaluate(job):
    """Metrics of a trained VQC at gate error p, readout error, shots (0 = exact), averaged over sampling seeds."""
    model, Z, y, p, shots, p1, readout, binary = (job[k] for k in ("model", "Z", "y", "p", "shots", "p1", "readout", "binary"))
    metric_fn = binary_metrics if binary else multiclass_metrics
    runs = []
    for r in range(SHOT_REPEATS if shots else 1):
        set_seed(1000 + r)
        runs.append(metric_fn(y, predict_proba(with_noise(model, p, shots or None, p1, readout), Z)))
    return {k: float(np.mean([m[k] for m in runs])) for k in runs[0]}


def run_study(vqc, aware, Z, y, binary):
    t0 = time.time()
    jobs, keys = [], []

    def add(key, model, p, shots, p1=None, readout=0.0):
        keys.append(key)
        jobs.append({"model": model, "Z": Z, "y": y, "p": p, "shots": shots, "p1": p1, "readout": readout, "binary": binary})

    for p in NOISE_GRID:
        for shots in SHOTS_GRID:
            add(("grid", "ideal", 0.0, p, shots), vqc, p, shots)
    for tp, m in aware.items():
        for p in NOISE_GRID:
            for shots in [1000, 0]:
                add(("grid", "aware", tp, p, shots), m, p, shots)
    for d in DEVICES:
        for shots in [1000, 0]:
            add(("dev", d["id"], f"ideal_{shots}"), vqc, d["p2"], shots, d["p1"], d["readout"])
        if d["p2"] > 0 and aware:
            tp = min(aware, key=lambda t: abs(t - d["p2"]))
            add(("dev", d["id"], "aware_1000", tp), aware[tp], d["p2"], 1000, d["p1"], d["readout"])
    results = run_parallel(_evaluate, jobs, label="noise study")

    grid, devices = [], {d["id"]: {"id": d["id"]} for d in DEVICES}
    for key, res in zip(keys, results):
        if key[0] == "grid":
            _, model, tp, p, shots = key
            grid.append({"model": model, "train_p": tp, "p": p, "shots": shots, **res})
        else:
            row = devices[key[1]]
            row[key[2]] = res
            if key[2] == "aware_1000":
                row["aware_train_p"] = key[3]
    log(f"  study: {len(grid)} grid points + {len(devices)} devices on {len(y)} test images in {time.time() - t0:.0f}s")
    return {"noise_grid": NOISE_GRID, "shots_grid": SHOTS_GRID, "repeats": SHOT_REPEATS, "grid": grid,
            "devices": list(devices.values()), "test_images": int(len(y))}


# ---------------------------------------------------------------- one dataset
def load_task(key, fx, args):
    binary = key == "breast"
    info = INFO["breastmnist" if binary else "pathmnist"]
    img, y = {}, {}
    if binary:
        malignant_key = int([k for k, v in info["label"].items() if "malignant" in v.lower()][0])
        classes = ["normal/benign", "malignant"]
        for split in ["train", "val", "test"]:
            imgs, labs = load_medmnist("breastmnist", split, size=args.breast_size)
            img[split], y[split] = imgs, (labs == malignant_key).astype(int)
    else:
        classes = [info["label"][str(i)] for i in range(len(info["label"]))]
        n_split = {"train": args.path_n_train, "val": args.path_n_val, "test": args.path_n_test}
        for split in ["train", "val", "test"]:
            imgs, labs = load_medmnist("pathmnist", split)
            img[split], y[split] = stratified_subset(imgs, labs, n_split[split], seed=0)
    t0 = time.time()
    X = {s: fx(img[s]) for s in img}
    log(f"  features in {time.time() - t0:.0f}s   train/val/test {len(y['train'])}/{len(y['val'])}/{len(y['test'])}")
    return img, X, y, classes


def train_task(key, fx, args):
    log(f"=== {key} ===")
    binary = key == "breast"
    img, X, y, classes = load_task(key, fx, args)
    n_out = 1 if binary else len(classes)
    metric_fn = binary_metrics if binary else multiclass_metrics
    pipe = FeaturePipeline().fit(X["train"])
    Z = {s: pipe(X[s]) for s in X}

    if binary:
        seeds, aware_seeds = list(range(args.seeds)), list(range(args.aware_seeds))
        kw = aware_kw = {"max_epochs": args.max_epochs}
        Za, ya = Z, y
    else:
        seeds, aware_seeds = [0], [0]
        kw = {"batch_size": 512, "max_epochs": min(30, args.max_epochs)}
        aware_kw = {"batch_size": 32, "max_epochs": args.path_aware_max_epochs}   # small batches: noisy autograd keeps every density matrix
        def subset(labels, n):
            if n >= len(labels):
                return np.arange(len(labels))
            return train_test_split(np.arange(len(labels)), train_size=n, stratify=labels, random_state=0)[0]
        idx_tr, idx_va = subset(y["train"], args.path_aware_n_train), subset(y["val"], args.path_aware_n_val)
        Za = {"train": Z["train"][idx_tr], "val": Z["val"][idx_va]}
        ya = {"train": y["train"][idx_tr], "val": y["val"][idx_va]}

    hidden = [3] if binary else [5]
    groups = [("mlp", {"kind": "mlp", "hidden": hidden, "n_out": n_out}, LR_CLASSICAL, Z, y, seeds, kw),
              ("vqc", {"kind": "vqc", "n_qubits": 6, "n_out": n_out}, LR_QUANTUM, Z, y, seeds, kw)]
    for tp in AWARE_LEVELS[key]:
        groups.append((("aware", tp), {"kind": "vqc", "n_qubits": 6, "n_out": n_out, "p": tp}, LR_QUANTUM, Za, ya,
                       aware_seeds, aware_kw))
    jobs, owner = [], []
    for name, spec, lr, ZZ, yy, sds, kk in groups:
        for s in sds:
            jobs.append({"spec": spec, "Xtr": ZZ["train"], "ytr": yy["train"], "Xva": ZZ["val"], "yva": yy["val"],
                         "lr": lr, "seed": s, "kw": kk})
            owner.append(name)
    t0 = time.time()
    log(f"  training {len(jobs)} models in parallel ...")
    results = train_many(jobs)
    log(f"  trained in {(time.time() - t0) / 60:.1f} min")
    picked = {}
    for name, spec, lr, ZZ, yy, sds, kk in groups:
        res = [r for r, o in zip(results, owner) if o == name]
        picked[name] = best_of(res, sds)
    mlp, _, s_mlp, t = picked["mlp"]
    log(f"  MLP: seed {s_mlp} kept ({t:.0f}s/run)")
    vqc, _, s_vqc, t = picked["vqc"]
    log(f"  VQC ideal (default.qubit): seed {s_vqc} kept ({t:.0f}s/run)")
    aware = {}
    for tp in AWARE_LEVELS[key]:
        m, _, s, t = picked[("aware", tp)]
        aware[tp] = with_noise(m)          # keep as a plain (noise-free) copy; noise is applied at run time
        log(f"  VQC noise-aware p={tp:.3f} (default.mixed): seed {s} kept ({t:.0f}s/run)")

    mlp_label = "Tiny MLP (classical)" if binary else "MLP (classical)"
    metrics = {mlp_label: metric_fn(y["test"], predict_proba(mlp, Z["test"])),
               "VQC, CNOT ring (quantum)": metric_fn(y["test"], predict_proba(vqc, Z["test"]))}
    for name, m in metrics.items():
        log(f"  {name:26s} acc {m['accuracy']:.3f}  AUC {m.get('auc', m.get('macro_auc')):.3f}")

    # noise study on the test set (PathMNIST: stratified subset)
    st = np.arange(len(y["test"]))
    if len(st) > args.study_n_test:
        st, _ = train_test_split(st, train_size=args.study_n_test, stratify=y["test"], random_state=0)
    curve_jobs = [{"model": vqc, "Z": Z["test"][st], "y": y["test"][st], "p": p, "shots": 0, "p1": None, "readout": 0.0,
                   "binary": binary} for p in NOISE_GRID]
    noise_curve = [{"p": p, **r} for p, r in zip(NOISE_GRID, run_parallel(_evaluate, curve_jobs, label="noise curve"))]
    study = run_study(vqc, aware, Z["test"][st], y["test"][st], binary)

    np.savez_compressed(ART / f"test_images_{key}mnist.npz", imgs=img["test"], labels=y["test"])
    return {"classes": classes, "image_size": int(img["train"].shape[1]), "color": not binary, "pipeline": pipe,
            "mlp": entry(mlp, "mlp", hidden=hidden, n_out=n_out, label=mlp_label, seed=s_mlp),
            "vqc": entry(vqc, "vqc", n_out=n_out, entangler="CNOT", label="VQC, CNOT ring (quantum)", seed=s_vqc),
            "aware": {tp: entry(m, "vqc", n_out=n_out, entangler="CNOT", train_p=tp) for tp, m in aware.items()},
            "metrics": metrics, "noise_curve": noise_curve, "study": study,
            "sizes": {s: len(y[s]) for s in y}, "aware_train_size": int(len(ya["train"])), "examples": [],
            "library": "PennyLane"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5, help="training seeds per BreastMNIST model (best by validation loss)")
    ap.add_argument("--aware-seeds", type=int, default=2, help="seeds per BreastMNIST noise-aware model")
    ap.add_argument("--breast-size", type=int, default=224, help="BreastMNIST resolution (28/64/128/224)")
    ap.add_argument("--path-n-train", type=int, default=10 ** 6, help="PathMNIST training images (default: all)")
    ap.add_argument("--path-n-val", type=int, default=10 ** 6)
    ap.add_argument("--path-n-test", type=int, default=10 ** 6)
    ap.add_argument("--path-aware-n-train", type=int, default=10 ** 6, help="PathMNIST images for noise-aware training (default: all)")
    ap.add_argument("--path-aware-n-val", type=int, default=10 ** 6)
    ap.add_argument("--path-aware-max-epochs", type=int, default=15)
    ap.add_argument("--study-n-test", type=int, default=300, help="test images for the noise study (stratified)")
    ap.add_argument("--max-epochs", type=int, default=60, help="BreastMNIST epoch limit (early stopping usually ends sooner)")
    ap.add_argument("--only", choices=["breast", "path"], help="retrain one task and keep the other from the existing bundle")
    args = ap.parse_args()

    ART.mkdir(parents=True, exist_ok=True)
    bundle_path = ART / "main_6qubit_models.pkl"
    bundle = {}
    if args.only and bundle_path.exists():
        with open(bundle_path, "rb") as f:
            bundle = pickle.load(f)
    t0 = time.time()
    log(f"Feature extractor (ResNet18) on {DEVICE}; quantum circuits on PennyLane (CPU)")
    fx = FeatureExtractor()
    partial = ART / "main_6qubit_models.partial.pkl"        # each finished dataset is saved here straight away
    if not args.only and partial.exists():
        with open(partial, "rb") as f:
            bundle = pickle.load(f)
        log(f"resuming: {sorted(k for k in bundle if k in ('breast', 'path'))} already trained ({partial.name})")
    for key in ["breast", "path"]:
        if args.only == key or (args.only is None and key not in bundle):   # --only always retrains that task
            bundle[key] = train_task(key, fx, args)
            with open(partial, "wb") as f:
                pickle.dump(bundle, f)
            log(f"  {key} saved to {partial.name}")
    bundle.update({"seed": 0, "devices": DEVICES, "version": 3, "library": "PennyLane"})
    tmp = bundle_path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(bundle, f)
    tmp.replace(bundle_path)
    partial.unlink(missing_ok=True)
    log(f"Saved {bundle_path} ({(time.time() - t0) / 60:.1f} min). Restart the app:  uv run python app.py")


if __name__ == "__main__":
    main()
