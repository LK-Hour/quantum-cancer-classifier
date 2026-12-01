"""Test-set study of quantum error mitigation (qcancer/error_mitigation.py) for the trained 6-12 qubit models.

The 6-qubit study (scripts/run_error_mitigation_study.py) says nothing about larger circuits, which have more gates and
therefore more gate-error bias for zero-noise extrapolation (ZNE) to remove. This script applies the same techniques to
the trained-ideal CNOT-ring and CZ-ring models of every size in artifacts/scaling_6to12_qubit_models.pkl (no retraining).

A trimmed grid, because every ZNE setting runs each circuit 1 + 3 + 5 times:
  devices : four device-like noise profiles (IBM Heron, IonQ Aria, IBM Eagle, early NISQ) x none / REM / ZNE / REM + ZNE
  gate    : gate error 2% and 5%, no readout error                                   x none / ZNE
all at 1,000 shots (exact expectation values are not available above 8 qubits: Qiskit Aer always samples), averaged over
REPEATS sampling seeds, on N_TEST stratified test images. Up to 8 qubits PennyLane's default.mixed is used, from 10 qubits
Qiskit Aer through pennylane-qiskit (one noisy trajectory per shot). Besides accuracy / AUC it reports the mean
|<Z> - noise-free <Z>|, the quantity mitigation targets directly.

    uv run python scripts/run_error_mitigation_scaling_study.py     # about 1-4 h; writes artifacts/error_mitigation_scaling_results.pkl
    QCANCER_MITIGATION_N_TEST=8 QCANCER_MITIGATION_REPEATS=1 ... # quick test
"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `qcancer` imports
from qcancer.core import FeatureExtractor, binary_metrics, multiclass_metrics, run_parallel
from qcancer.device_noise_profiles import DEVICES
from qcancer import error_mitigation as qem
from qcancer.inference_service import _vqc

ROOT = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("QCANCER_ARTIFACTS", ROOT / "artifacts"))
OUT = ART / "error_mitigation_scaling_results.pkl"
SHOTS = 1000
REPEATS = int(os.environ.get("QCANCER_MITIGATION_REPEATS", 1))
N_TEST = int(os.environ.get("QCANCER_MITIGATION_N_TEST", 60))
DEVICE_IDS = ["ibm_heron", "ionq_aria", "ibm_eagle", "nisq_2019"]
GATE_GRID = [0.02, 0.05]


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _evaluate(job):
    """One setting of one model: accuracy / AUC and mean |<Z> - ideal <Z>| after mitigation (runs in a worker process)."""
    vqc, Z, y, ideal_ez = job["vqc"], job["Z"], job["y"], job["ideal_ez"]
    metric_fn = binary_metrics if vqc.n_out == 1 else multiclass_metrics
    runs, errs = [], []
    t0 = time.time()
    for r in range(REPEATS):
        m = qem.mitigate(vqc, Z, job["p"], job["p1"], job["ro"], SHOTS, job["method"], seed=1000 + r)
        runs.append(metric_fn(y, qem.head(vqc, m["ez"])))
        errs.append(float(np.abs(m["ez"] - ideal_ez).mean()))
    out = {k: float(np.mean([x[k] for x in runs])) for k in runs[0]}
    return {**out, "ez_err": float(np.mean(errs)), "seconds": time.time() - t0}


def main():
    with open(ART / "scaling_6to12_qubit_models.pkl", "rb") as f:
        bundle = pickle.load(f)["tasks"]
    fx = FeatureExtractor()
    devices = [d for d in DEVICES if d["id"] in DEVICE_IDS]
    jobs, keys, task_info = [], [], {}
    for key in ("breast", "path"):
        t = bundle[key]
        ts = np.load(ART / f"test_images_{key}mnist.npz")
        imgs, y = ts["imgs"], ts["labels"].astype(int)
        if len(y) > N_TEST:
            idx, _ = train_test_split(np.arange(len(y)), train_size=N_TEST, stratify=y, random_state=0)
            imgs, y = imgs[idx], y[idx]
        x = fx(imgs)
        binary = len(t["classes"]) == 2
        metric_fn = binary_metrics if binary else multiclass_metrics
        task_info[key] = {"n_test": int(len(y)), "ideal": {}}
        log(f"{key}: {len(y)} test images")
        for n, m in sorted(t["models"].items()):
            Z = m["pipeline"](x)
            for ring, entry in m["vqc"].items():
                vqc = _vqc(entry, int(n))
                ideal_ez = qem.exact_expvals(vqc, Z, 0.0, 0.0, 1)
                task_info[key]["ideal"][(int(n), ring)] = metric_fn(y, qem.head(vqc, ideal_ez))
                base = {"vqc": vqc, "Z": Z, "y": y, "ideal_ez": ideal_ez}

                def add(group, extra, p, p1, ro, method):
                    keys.append((key, int(n), ring, group, {**extra, "method": method}))
                    jobs.append({**base, "p": p, "p1": p1, "ro": ro, "method": method})

                for dv in devices:
                    for method in qem.METHODS:
                        add("devices", {"id": dv["id"]}, dv["p2"], dv["p1"], dv["readout"], method)
                for p in GATE_GRID:
                    for method in ("none", "zne"):
                        add("gate", {"p": p}, p, p / 10, 0.0, method)
    log(f"{len(jobs)} settings, {REPEATS} sampling seeds each, {SHOTS} shots")
    t0 = time.time()
    results = run_parallel(_evaluate, jobs, label="mitigation at 6-12 qubits")
    out = {"settings": {"devices": DEVICE_IDS, "gate_grid": GATE_GRID, "shots": SHOTS, "repeats": REPEATS,
                        "scales": list(qem.SCALES), "weights": qem.richardson_weights(qem.SCALES).tolist()},
           "tasks": {k: {**v, "rows": []} for k, v in task_info.items()}}
    for (key, n, ring, group, extra), res in zip(keys, results):
        out["tasks"][key]["rows"].append({"qubits": n, "ring": ring, "group": group, **extra, **res})
    with open(OUT, "wb") as f:
        pickle.dump(out, f)
    log(f"saved {OUT} in {(time.time() - t0) / 60:.1f} min")

    # one-line summary per task / size / ring: mean <Z> error over the four devices, per method
    for key in ("breast", "path"):
        rows = out["tasks"][key]["rows"]
        log(f"{key}: mean |<Z> - ideal| over the device profiles (none / rem / zne / both) and accuracy (none -> both)")
        for n in sorted({r["qubits"] for r in rows}):
            for ring in ("CNOT", "CZ"):
                sel = [r for r in rows if r["qubits"] == n and r["ring"] == ring and r["group"] == "devices"]
                err = {mm: np.mean([r["ez_err"] for r in sel if r["method"] == mm]) for mm in qem.METHODS}
                acc = {mm: np.mean([r["accuracy"] for r in sel if r["method"] == mm]) for mm in qem.METHODS}
                log(f"  {n:>2}q {ring:<4} err " + " / ".join(f"{err[m]:.3f}" for m in ("none", "rem", "zne", "both")) +
                    f"   acc {acc['none']:.3f} -> {acc['both']:.3f}")


if __name__ == "__main__":
    main()
