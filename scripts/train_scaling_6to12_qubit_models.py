"""Qubit-scaling study for the web app: the same circuit with 6, 8, 10 and 12 qubits.

Same experiment as notebooks/quantum_cancer_classification.ipynb, Part C (sections 10-11). With angle encoding n qubits take
n PCA features, so more qubits let the circuit see more of the image, and make it bigger and noisier.
At every n the script trains, on the same n features:
  * logistic regression (linear reference),
  * an MLP whose hidden layer is sized to match the VQC's parameter count,
  * the VQC with a CNOT ring and with a CZ ring, trained with PennyLane (qcancer/quantum_circuits.py:
    default.qubit up to 8 qubits, lightning.qubit with adjoint differentiation from 10).
It then runs the VQCs at increasing gate error with a limited number of shots (n <= 12): PennyLane's default.mixed
up to 8 qubits, Qiskit Aer (pennylane-qiskit, one noisy trajectory per shot) from 10.
All (qubit count, model, seed) trainings and the noisy runs are independent and run in parallel worker processes.

The models with the lowest validation loss at each n are kept, so the Classify page can show how one image's
prediction changes with the number of qubits. Output: artifacts/scaling_6to12_qubit_models.pkl.

    uv run python scripts/train_scaling_6to12_qubit_models.py                              # train everything (~12-15 h on a CPU)
    uv run python scripts/train_scaling_6to12_qubit_models.py --only breast                # one task, keep the other from the bundle
    uv run python scripts/train_scaling_6to12_qubit_models.py --import-notebook results
        # no training: load the notebook's C1/C2 CSVs into the Results page (models already in the bundle are kept)
"""
import argparse
import os
import math
import pickle
import time
from pathlib import Path

import numpy as np
from medmnist import INFO
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `qcancer` imports
from qcancer.core import (DEVICE, FeatureExtractor, FeaturePipeline, binary_metrics, load_medmnist, multiclass_metrics,
                          n_params, predict_proba, run_parallel, set_seed, train_many)
from qcancer.quantum_circuits import device_name, matched_mlp_hidden, vqc_params, with_noise
from train_main_6qubit_models import entry, log, stratified_subset

ROOT = Path(__file__).resolve().parents[1]   # project root
ART = Path(os.environ.get("QCANCER_ARTIFACTS", ROOT / "artifacts"))   # trained models (override for test runs)
BUNDLE = ART / "scaling_6to12_qubit_models.pkl"
LR_QUANTUM, LR_CLASSICAL = 0.05, 0.01
TASK_LABELS = {"breast": "BreastMNIST (2 classes)", "path": "PathMNIST (9 classes)"}
ENTANGLERS = {"VQC, CNOT ring": "CNOT", "VQC, CZ ring": "CZ"}
MODELS = ["Logistic regression", "MLP (size-matched)", *ENTANGLERS]


def load_task(key, fx, args):
    """Features for one dataset, same splits as the notebook (PathMNIST: stratified train/val subset, full test)."""
    img, y = {}, {}
    if key == "breast":
        info = INFO["breastmnist"]
        malignant = int([k for k, v in info["label"].items() if "malignant" in v.lower()][0])
        classes = ["normal/benign", "malignant"]
        for split in ["train", "val", "test"]:
            imgs, labs = load_medmnist("breastmnist", split, size=args.breast_size)
            img[split], y[split] = imgs, (labs == malignant).astype(int)
    else:
        info = INFO["pathmnist"]
        classes = [info["label"][str(i)] for i in range(len(info["label"]))]
        n_split = {"train": args.path_n_train, "val": args.path_n_val, "test": args.path_n_test}
        for split in ["train", "val", "test"]:
            imgs, labs = load_medmnist("pathmnist", split)
            img[split], y[split] = stratified_subset(imgs, labs, n_split[split], seed=0)
    t0 = time.time()
    X = {s: fx(img[s]) for s in img}
    log(f"  features in {time.time() - t0:.0f}s   train/val/test {len(y['train'])}/{len(y['val'])}/{len(y['test'])}")
    return X, y, classes


def clean(row):
    """Plain floats / ints, no NaN (the rows go to the browser as JSON)."""
    out = {}
    for k, v in row.items():
        if isinstance(v, (np.floating, float)):
            if math.isnan(v):
                continue
            v = float(v)
        elif isinstance(v, np.integer):
            v = int(v)
        out[k] = v
    return out


def _noisy_run(job):
    """Metrics of a trained VQC at gate error p with `shots` (runs in a worker process)."""
    set_seed(2000 + job["n"])
    metric_fn = binary_metrics if job["binary"] else multiclass_metrics
    prob = predict_proba(with_noise(job["model"], job["p"], shots=job["shots"]), job["Z"])
    return metric_fn(job["y"], prob)


def train_task(key, fx, args):
    log(f"=== {key} ===")
    binary = key == "breast"
    X, y, classes = load_task(key, fx, args)
    n_out = 1 if binary else len(classes)
    metric_fn = binary_metrics if binary else multiclass_metrics
    seeds = list(range(args.seeds_breast)) if binary else list(range(args.seeds_path))
    kw = {"max_epochs": args.max_epochs} if binary else {"batch_size": args.path_batch_size, "max_epochs": args.path_max_epochs}

    full_pca = FeaturePipeline(max(args.qubits)).fit(X["train"])
    var_ratio = full_pca.pca.explained_variance_ratio_
    runs, models, pca_var, Zn, hidden = [], {}, {}, {}, {}
    jobs, owner = [], []
    for n in args.qubits:
        pipe = FeaturePipeline(n).fit(X["train"])
        Zn[n] = {s: pipe(X[s]) for s in X}
        models[n] = {"pipeline": pipe}
        pca_var[n] = float(var_ratio[:n].sum())
        Z = Zn[n]
        logreg = LogisticRegression(class_weight="balanced" if binary else None, max_iter=2000).fit(Z["train"], y["train"])
        prob = logreg.predict_proba(Z["test"])
        runs.append(clean({"qubits": n, "pca_variance": pca_var[n], "cnot_gates": 2 * n, "model": "Logistic regression",
                           "seed": 0, "params": (n + 1) * n_out, "train_time_s": 0.0,
                           **metric_fn(y["test"], prob[:, 1] if binary else prob)}))
        hidden[n] = matched_mlp_hidden(n, n_out, vqc_params(n, n_out))
        specs = {"MLP (size-matched)": ({"kind": "mlp", "hidden": [hidden[n]], "n_out": n_out, "n_in": n}, LR_CLASSICAL)}
        for name, ent in ENTANGLERS.items():
            specs[name] = ({"kind": "vqc", "n_qubits": n, "n_out": n_out, "entangler": ent}, LR_QUANTUM)
        for name, (spec, lr) in specs.items():
            for seed in seeds:
                jobs.append({"spec": spec, "Xtr": Z["train"], "ytr": y["train"], "Xva": Z["val"], "yva": y["val"],
                             "lr": lr, "seed": seed, "kw": kw})
                owner.append((n, name, seed))
    # biggest circuits first, so the slowest jobs start immediately
    order = sorted(range(len(jobs)), key=lambda i: -owner[i][0])
    t0 = time.time()
    log(f"  training {len(jobs)} models ({len(args.qubits)} qubit counts x {len(MODELS) - 1} models x {len(seeds)} seeds) in parallel ...")
    results = dict(zip(order, train_many([jobs[i] for i in order])))
    log(f"  trained in {(time.time() - t0) / 60:.1f} min")

    kept = {}
    for i, (n, name, seed) in enumerate(owner):
        model, secs, vl = results[i]
        runs.append(clean({"qubits": n, "pca_variance": pca_var[n], "cnot_gates": 2 * n, "model": name, "seed": seed,
                           "params": n_params(model), "train_time_s": secs,
                           "simulator": device_name(n) if name in ENTANGLERS else "PyTorch",
                           **metric_fn(y["test"], predict_proba(model, Zn[n]["test"]))}))
        if (n, name) not in kept or vl < kept[(n, name)][1]:
            kept[(n, name)] = (model, vl, seed)
    score = "auc" if binary else "macro_auc"
    for n in args.qubits:
        mlp, _, s_mlp = kept[(n, "MLP (size-matched)")]
        models[n].update({
            "mlp": entry(mlp, "mlp", hidden=[hidden[n]], n_out=n_out, n_in=n, seed=s_mlp),
            "vqc": {ent: entry(kept[(n, name)][0], "vqc", n_out=n_out, n_qubits=n, entangler=ent, seed=kept[(n, name)][2])
                    for name, ent in ENTANGLERS.items()},
        })
        mean = {m: np.mean([r[score] for r in runs if r["qubits"] == n and r["model"] == m]) for m in MODELS}
        log(f"  {n:2d} qubits ({100 * pca_var[n]:4.1f}% variance)  " + "  ".join(f"{m.split(' (')[0]} {v:.3f}" for m, v in mean.items()))

    # ---- noise: trained-ideal circuits on a noisy simulator, limited shots
    t0 = time.time()
    y_test = y["test"]
    sub = np.arange(len(y_test))
    if len(y_test) > args.noise_test:
        sub, _ = train_test_split(sub, train_size=args.noise_test, stratify=y_test, random_state=0)
    njobs, nkeys = [], []
    for n in [q for q in args.noise_qubits if q in models]:
        for name in ENTANGLERS:
            for p in args.noise_levels:
                njobs.append({"n": n, "model": kept[(n, name)][0], "p": p, "shots": args.shots, "Z": Zn[n]["test"][sub],
                              "y": y_test[sub], "binary": binary})
                nkeys.append((n, name, p))
    njobs_order = sorted(range(len(njobs)), key=lambda i: -nkeys[i][0])
    nres = dict(zip(njobs_order, run_parallel(_noisy_run, [njobs[i] for i in njobs_order], label="noise runs")))
    noise = [clean({"qubits": n, "model": name, "p": p, "shots": args.shots, "test_images": len(sub),
                    "simulator": device_name(n, p), **nres[i]}) for i, (n, name, p) in enumerate(nkeys)]
    log(f"  noise runs ({len(njobs)}) done in {(time.time() - t0) / 60:.1f} min")
    return {"label": TASK_LABELS[key], "classes": classes, "runs": runs, "noise": noise, "pca_var": pca_var,
            "models": models, "sizes": {s: len(y[s]) for s in y}, "seeds": seeds, "library": "PennyLane",
            "noise_settings": {"shots": args.shots, "test_images": int(len(sub)), "levels": args.noise_levels}}


def import_notebook(folder, bundle):
    import pandas as pd
    folder = Path(folder)
    c1, c2 = pd.read_csv(folder / "C1_qubit_scaling_runs.csv"), pd.read_csv(folder / "C2_qubit_scaling_noise.csv")
    for key, label in TASK_LABELS.items():
        d1, d2 = c1[c1.task == label].drop(columns="task"), c2[c2.task == label].drop(columns="task")
        if d1.empty:
            continue
        t = bundle.setdefault("tasks", {}).setdefault(key, {"label": label, "models": {}})
        t["runs"] = [clean(r) for r in d1.to_dict("records")]
        t["noise"] = [clean(r) for r in d2.to_dict("records")]
        t["pca_var"] = {int(n): float(v) for n, v in d1.groupby("qubits")["pca_variance"].first().items()}
        t["seeds"] = sorted(int(s) for s in d1.seed.unique())
        if not d2.empty:
            t["noise_settings"] = {"shots": int(d2.shots.iloc[0]), "test_images": int(d2.test_images.iloc[0]),
                                   "levels": sorted(float(p) for p in d2.p.unique())}
        t["source"] = f"notebook ({folder.name})"
        log(f"  {label}: {len(t['runs'])} runs, {len(t['noise'])} noise rows imported"
            + ("" if t.get("models") else " (no trained models: the Classify panel stays hidden for this task)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qubits", type=int, nargs="+", default=[6, 8, 10, 12])
    ap.add_argument("--noise-qubits", type=int, nargs="+", default=[6, 8, 10, 12], help="noisy runs (one simulation per shot)")
    ap.add_argument("--noise-levels", type=float, nargs="+", default=[0.0, 0.005, 0.01, 0.02])
    ap.add_argument("--shots", type=int, default=200)
    ap.add_argument("--noise-test", type=int, default=1000, help="PathMNIST test images for the noisy runs (stratified)")
    ap.add_argument("--seeds-breast", type=int, default=3)
    ap.add_argument("--seeds-path", type=int, default=1)
    ap.add_argument("--breast-size", type=int, default=224)
    ap.add_argument("--path-n-train", type=int, default=10 ** 6, help="PathMNIST training images (default: all)")
    ap.add_argument("--path-n-val", type=int, default=10 ** 6)
    ap.add_argument("--path-n-test", type=int, default=10 ** 6)
    ap.add_argument("--path-batch-size", type=int, default=128)
    ap.add_argument("--path-max-epochs", type=int, default=30)
    ap.add_argument("--max-epochs", type=int, default=60, help="BreastMNIST epoch limit (early stopping usually ends sooner)")
    ap.add_argument("--only", choices=["breast", "path"])
    ap.add_argument("--import-notebook", metavar="DIR", help="import C1/C2 CSVs from a notebook output folder, no training")
    args = ap.parse_args()

    ART.mkdir(parents=True, exist_ok=True)
    bundle = {}
    if BUNDLE.exists():
        with open(BUNDLE, "rb") as f:
            bundle = pickle.load(f)
    t0 = time.time()
    if args.import_notebook:
        import_notebook(args.import_notebook, bundle)
    else:
        log(f"Feature extractor (ResNet18) on {DEVICE}; quantum circuits on PennyLane (CPU)")
        fx = FeatureExtractor()
        for key in ["breast", "path"]:
            if args.only in (None, key):
                bundle.setdefault("tasks", {})[key] = {**train_task(key, fx, args), "source": "train_scaling_6to12_qubit_models.py"}
    bundle["version"] = 2
    tmp = BUNDLE.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(bundle, f)
    tmp.replace(BUNDLE)
    log(f"Saved {BUNDLE} ({(time.time() - t0) / 60:.1f} min). Restart the app:  uv run python app.py")


if __name__ == "__main__":
    main()
