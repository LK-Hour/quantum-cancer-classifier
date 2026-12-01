"""Test-set study of quantum error mitigation (qcancer/error_mitigation.py) for the trained 6-qubit demo models.

Uses the models in artifacts/main_6qubit_models.pkl (no retraining) and the saved test images. For every setting it
reports accuracy / AUC and the mean error of the measured <Z> values against the noise-free circuit:

  gate     : gate error sweep, no readout error      -> no mitigation vs zero-noise extrapolation (ZNE)
  readout  : readout error sweep, no gate error      -> no mitigation vs readout-error mitigation (REM)
  devices  : device-like noise profiles (device_noise_profiles.py)  -> none / REM / ZNE / REM + ZNE
each at exact expectation values and at 1,000 shots (averaged over 3 sampling seeds). Every circuit run (noisy,
folded for ZNE, calibration) is a PennyLane run on default.mixed; PathMNIST uses a stratified test subset.
Settings run in parallel worker processes (QCANCER_WORKERS).

    uv run python scripts/run_error_mitigation_study.py            # ~15-40 min; writes artifacts/error_mitigation_results.pkl
"""
import os
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `qcancer` imports
from qcancer.core import FeatureExtractor, binary_metrics, multiclass_metrics, run_parallel
from qcancer.device_noise_profiles import DEVICES
from qcancer import error_mitigation as qem
from qcancer.inference_service import _vqc

ROOT = Path(__file__).resolve().parents[1]   # project root
ART = Path(os.environ.get("QCANCER_ARTIFACTS", ROOT / "artifacts"))   # trained models (override for test runs)
GATE_GRID = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
READOUT_GRID = [0.0, 0.01, 0.02, 0.05, 0.1]
SHOTS = [0, 1000]
REPEATS = 3
N_TEST_MAX = int(os.environ.get("QCANCER_MITIGATION_N_TEST", 200))           # PathMNIST: stratified subset of the test set (ZNE runs every circuit 1 + 3 + 5 times)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _evaluate(job):
    """One setting: accuracy / AUC and mean |<Z> - ideal <Z>| after mitigation (runs in a worker process)."""
    vqc, Z, y, ideal_ez = job["vqc"], job["Z"], job["y"], job["ideal_ez"]
    metric_fn = binary_metrics if vqc.n_out == 1 else multiclass_metrics
    runs, errs = [], []
    for r in range(REPEATS if job["shots"] else 1):
        m = qem.mitigate(vqc, Z, job["p"], job["p1"], job["ro"], job["shots"], job["method"], seed=1000 + r)
        runs.append(metric_fn(y, qem.head(vqc, m["ez"])))
        errs.append(float(np.abs(m["ez"] - ideal_ez).mean()))
    out = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
    return {**out, "ez_err": float(np.mean(errs))}


def study_task(key, d, fx):
    ts = np.load(ART / f"test_images_{key}mnist.npz")
    imgs, y = ts["imgs"], ts["labels"].astype(int)
    if len(y) > N_TEST_MAX:
        idx, _ = train_test_split(np.arange(len(y)), train_size=N_TEST_MAX, stratify=y, random_state=0)
        imgs, y = imgs[idx], y[idx]
    binary = len(d["classes"]) == 2
    metric_fn = binary_metrics if binary else multiclass_metrics
    t0 = time.time()
    Z = d["pipeline"](fx(imgs))
    log(f"  {key}: {len(y)} test images, features in {time.time() - t0:.0f}s")
    vqc = _vqc(d["vqc"])
    ideal_ez = qem.exact_expvals(vqc, Z, 0.0, 0.0, 1)

    jobs, keys = [], []

    def add(group, extra, p, p1, ro, shots, method):
        keys.append((group, {**extra, "shots": shots, "method": method}))
        jobs.append({"vqc": vqc, "Z": Z, "y": y, "ideal_ez": ideal_ez, "p": p, "p1": p1, "ro": ro, "shots": shots,
                     "method": method})

    for p in GATE_GRID:
        for shots in SHOTS:
            for method in ("none", "zne"):
                add("gate", {"p": p}, p, p / 10, 0.0, shots, method)
    for ro in READOUT_GRID:
        for shots in SHOTS:
            for method in ("none", "rem"):
                add("readout", {"readout": ro}, 0.0, 0.0, ro, shots, method)
    for dv in DEVICES:
        for shots in SHOTS:
            for method in qem.METHODS:
                add("devices", {"id": dv["id"]}, dv["p2"], dv["p1"], dv["readout"], shots, method)
    results = run_parallel(_evaluate, jobs, label=f"{key} mitigation settings")
    out = {"gate": [], "readout": [], "devices": []}
    for (group, extra), res in zip(keys, results):
        out[group].append({**extra, **res})

    ideal = metric_fn(y, qem.head(vqc, ideal_ez))
    log(f"  {key}: ideal acc {ideal['accuracy']:.3f}; study in {time.time() - t0:.0f}s")
    for dv in DEVICES[1:]:
        row = {r["method"]: r for r in out["devices"] if r["id"] == dv["id"] and r["shots"] == 1000}
        log(f"    {dv['name']:26s} acc none {row['none']['accuracy']:.3f}  rem {row['rem']['accuracy']:.3f}  "
            f"zne {row['zne']['accuracy']:.3f}  both {row['both']['accuracy']:.3f}  |  <Z> err none {row['none']['ez_err']:.4f} "
            f"both {row['both']['ez_err']:.4f}")
    return {"ideal": ideal, "n_test": int(len(y)), **out}


def main():
    with open(ART / "main_6qubit_models.pkl", "rb") as f:
        bundle = pickle.load(f)
    fx = FeatureExtractor()
    out = {"settings": {"gate_grid": GATE_GRID, "readout_grid": READOUT_GRID, "shots": SHOTS, "repeats": REPEATS,
                        "scales": list(qem.SCALES), "weights": qem.richardson_weights(qem.SCALES).tolist()},
           "tasks": {}}
    for key in ("breast", "path"):
        if key in bundle and (ART / f"test_images_{key}mnist.npz").exists():
            out["tasks"][key] = study_task(key, bundle[key], fx)
    with open(ART / "error_mitigation_results.pkl", "wb") as f:
        pickle.dump(out, f)
    log(f"saved {ART / 'error_mitigation_results.pkl'}")


if __name__ == "__main__":
    main()
