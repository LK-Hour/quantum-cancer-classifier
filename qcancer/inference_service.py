"""Loads the trained models and answers the web UI's questions (classify, trace, samples).

Every quantum prediction is a PennyLane run (qcancer.quantum_circuits.VQC): default.qubit / lightning.qubit without
noise, default.mixed with noise up to 8 qubits, Qiskit Aer (through pennylane-qiskit) with noise from 10 qubits.
"""
import io
import os
import pickle
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .core import MLP, FeatureExtractor, predict_proba, set_seed
from .device_noise_profiles import DEVICES
from . import error_mitigation as qem
from .circuit_lab_simulator import model_columns, simulate
from .quantum_circuits import VQC, device_name, with_noise

N_DEMO = 6
SWEEP = [round(x, 2) for x in np.linspace(0, 10, 21)]       # gate error (%) for the per-image noise curve


def _vqc(e, n_qubits=N_DEMO):
    m = VQC(n_qubits, n_out=e["n_out"], entangler=e.get("entangler", "CNOT"))
    m.load_state_dict(e["state"])
    return m.eval()


def readout_head(vqc, ez, binary):
    """Classical post-processing of measured <Z> values (same as VQC.head), with the numbers the app explains."""
    with torch.no_grad():
        if binary:
            scale, bias = float(vqc.scale), float(vqc.bias)
            logit = scale * float(ez[0]) + bias
            p = 1 / (1 + np.exp(-logit))
            return {"type": "binary", "scale": round(scale, 4), "bias": round(bias, 4),
                    "logit": round(logit, 4), "probs": [round(1 - float(p), 5), round(float(p), 5)]}
        logits = vqc.readout(torch.tensor(ez, dtype=torch.float32)[None, :])[0]
        return {"type": "linear", "logits": [round(float(v), 4) for v in logits],
                "probs": [round(float(v), 5) for v in torch.softmax(logits, -1).numpy()]}


def circuit_trace(vqc, angles, p, p1, ro, shots, binary):
    """Step-by-step Circuit Lab trace of a trained VQC of any size / ring, with its readout."""
    weights = vqc.weights.detach().numpy()
    cols = model_columns(angles, weights, vqc.entangler)
    trace = simulate(vqc.n, cols, p=p, p1=p1, readout=ro, shots=shots, seed=0)
    meas = trace["measurement"]
    ez_exact = [meas["meas_z"][q] for q in vqc.measured]
    ez_used = [meas["est_z"][q] for q in vqc.measured] if meas["shots"] else ez_exact
    trace.update({"columns": cols, "measured": vqc.measured, "ring": vqc.entangler,
                  "readout": {**readout_head(vqc, ez_used, binary), "ez": ez_used, "ez_exact": ez_exact}})
    return trace, ez_used


class Task:
    def __init__(self, key, d, fx, art_dir):
        self.key, self.d, self.fx = key, d, fx
        self.classes = d["classes"]
        self.binary = len(self.classes) == 2
        m = d["mlp"]
        self.mlp = MLP(m["hidden"], n_out=m["n_out"])
        self.mlp.load_state_dict(m["state"])
        self.mlp.eval()
        self.vqc = _vqc(d["vqc"])
        self.aware = {float(tp): _vqc(e) for tp, e in d.get("aware", {}).items()}
        ts = Path(art_dir) / f"test_images_{key}mnist.npz"
        self.test_imgs, self.test_labels = None, None
        self.mitigation_study = None            # filled by Service from artifacts/error_mitigation_results.pkl
        self.input_check = None                 # filled by Service from artifacts/ood_detectors.pkl
        self.input_check_report = None
        if ts.exists():
            z = np.load(ts)
            self.test_imgs, self.test_labels = z["imgs"], z["labels"].astype(int)

    # ---------------------------------------------------------------- images
    def features(self, arr):
        """512 ResNet18 features of one image array."""
        return self.fx(arr[None, ...])[0]

    def embed_array(self, arr):
        return self.d["pipeline"](self.features(arr)[None, :])[0]

    def image_array(self, img):
        s = self.d["image_size"]
        return np.asarray(img.convert("RGB" if self.d["color"] else "L").resize((s, s)))

    def embed(self, img):
        return self.embed_array(self.image_array(img))

    def check_input(self, original_rgb, task_img, features):
        """Is this image like the dataset's images? (qcancer/ood.py) None when no detector is installed."""
        if self.input_check is None:
            return None
        res = self.input_check.check(features, original_rgb, task_img)
        kind = "breast ultrasound image" if self.binary else "colorectal tissue patch"
        res["message"] = (f"This does not look like a {kind} from the training data: " + "; ".join(res["reasons"]) + "."
                          if res["reasons"] else f"Looks like a {kind} from the training data.")
        return res

    def samples(self, n=12, cls=None, seed=0):
        if self.test_labels is None:
            return []
        idx = np.arange(len(self.test_labels))
        if cls is not None:
            idx = idx[self.test_labels == cls]
        rng = np.random.default_rng(seed)
        pick = rng.choice(idx, size=min(n, len(idx)), replace=False)
        return [{"id": int(i), "label": int(self.test_labels[i]), "label_name": self.classes[int(self.test_labels[i])]} for i in pick]

    def test_png(self, i, display=224):
        arr = self.test_imgs[i]
        img = Image.fromarray(arr)
        if img.size[0] < display:
            img = img.resize((display, display), Image.NEAREST)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    # ---------------------------------------------------------------- inference
    def _prob_list(self, prob):
        prob = np.atleast_1d(prob)
        if self.binary:
            return [round(1 - float(prob[0]), 5), round(float(prob[0]), 5)]
        return [round(float(v), 5) for v in prob]

    def readout(self, vqc, ez):
        return readout_head(vqc, ez, self.binary)

    def pick_model(self, kind, noise):
        if kind == "aware" and self.aware and noise > 0:
            tp = min(self.aware, key=lambda t: abs(t - noise))
            return self.aware[tp], {"kind": "aware", "train_p": tp, "label": f"noise-aware (trained at {tp * 100:g}%)"}
        return self.vqc, {"kind": "ideal", "train_p": 0.0, "label": "trained on ideal simulator"}

    def mitigated(self, vqc, z, p, p1, ro, shots, method, ez_measured):
        """Error-mitigated prediction (qcancer/error_mitigation.py). The scale-1 run reuses the measurement shown in the app."""
        m = qem.mitigate(vqc, z, p, p1, ro, shots, method, seed=0, measured={1: np.asarray([ez_measured])})
        ideal_ez = qem.exact_expvals(vqc, z, 0.0, 0.0, 1)[0]
        r4 = lambda a: [round(float(v), 4) for v in np.ravel(a)]
        return {
            "method": method, "label": qem.LABELS[method], "measured": vqc.measured,
            "scales": m["scales"], "weights": [round(w, 4) for w in m["weights"]],
            "ez_raw": [r4(m["raw"][s]) for s in m["scales"]],
            "ez_corrected": [r4(m["corrected"][s]) for s in m["scales"]],
            "ez": r4(m["ez"]), "ez_ideal": r4(ideal_ez),
            "calibration": None if m["e0"] is None else {"e0": r4(m["e0"]), "e1": r4(m["e1"])},
            "circuit_runs": m["circuit_runs"], "shots_total": m["shots_total"],
            "readout": self.readout(vqc, m["ez"][0]),
        }

    def run(self, z, noise_pct=0.0, shots=1000, p1_pct=None, readout_pct=0.0, model="ideal", true_label=None,
            mitigation="none"):
        z = np.asarray(z, dtype=np.float32).reshape(1, -1)
        p = float(noise_pct) / 100.0
        p1 = None if p1_pct is None else float(p1_pct) / 100.0
        ro = float(readout_pct) / 100.0
        shots = int(shots)
        vqc, used = self.pick_model(model, p)

        angles = (np.pi / 2) * np.tanh(z[0])
        trace, ez_used = circuit_trace(vqc, angles, p, p1, ro, shots, self.binary)

        set_seed(0)
        classical = predict_proba(self.mlp, z)[0]
        ideal = predict_proba(self.vqc, z)[0]
        curve = np.stack([np.atleast_1d(predict_proba(with_noise(vqc, lvl / 100.0, None, None, ro), z)[0]) for lvl in SWEEP])
        focus = 1 if self.binary else int(np.argmax(np.atleast_1d(ideal)))
        classical_l = self._prob_list(classical)
        predictions = {"classical": classical_l, "ideal": self._prob_list(ideal), "noisy": trace["readout"]["probs"]}
        sweep = {"levels": SWEEP, "focus": focus, "quantum": [round(float(v), 4) for v in curve[:, 0 if self.binary else focus]],
                 "classical": classical_l[focus]}
        mit = None
        if mitigation != "none":
            mit = self.mitigated(vqc, z, p, p1, ro, shots, mitigation, ez_used)
            predictions["mitigated"] = mit["readout"]["probs"]
            # exact shots: what mitigation recovers at each gate error. Every point costs several PennyLane runs
            # (folded circuits, calibration), so it is computed every 2% and interpolated in between.
            coarse = [l for l in SWEEP if float(l).is_integer() and int(l) % 2 == 0]
            vals = []
            for lvl in coarse:
                prob = qem.head(vqc, qem.mitigate(vqc, z, lvl / 100.0, None, ro, 0, mitigation)["ez"])[0]
                vals.append(float(prob if self.binary else prob[focus]))
            sweep["mitigated"] = [round(float(v), 4) for v in np.interp(SWEEP, coarse, vals)]
        return {
            "task": self.key, "classes": self.classes, "true_label": true_label, "qubits": N_DEMO, "ring": vqc.entangler,
            "params": {"classical": self.d["mlp"]["n_params"], "quantum": self.d["vqc"]["n_params"]},
            "z": [round(float(v), 4) for v in z[0]], "angles": [round(float(a), 4) for a in angles],
            "noise": float(noise_pct), "p1": p1_pct, "readout": float(readout_pct), "shots": shots, "model_used": used,
            "predictions": predictions, "sweep": sweep, "mitigation": mit,
            "trace": trace,
        }

    def meta(self):
        d = self.d
        counts = np.bincount(self.test_labels, minlength=len(self.classes)).tolist() if self.test_labels is not None else []
        return {"key": self.key, "classes": self.classes, "binary": self.binary, "sizes": d["sizes"],
                "metrics": d["metrics"], "noise_curve": d["noise_curve"], "study": d.get("study"),
                "aware_levels": sorted(self.aware), "test_counts": counts, "mitigation_study": self.mitigation_study,
                "input_check": self.input_check_report,
                "params": {d["mlp"]["label"]: d["mlp"]["n_params"], d["vqc"]["label"]: d["vqc"]["n_params"]}}


class Scaling:
    """Qubit-scaling results (scripts/train_scaling_6to12_qubit_models.py) and, when trained, one model set per qubit count.

    Noisy predictions of 10-12 qubit models run on Qiskit Aer, which always samples: they use the requested shots,
    at most AER_MAX_SHOTS (QCANCER_AER_MAX_SHOTS; the free-hardware deployment sets fewer), 1,000 when exact values
    are requested, and AER_SWEEP_SHOTS for each point of the per-image noise curve."""
    AER_MAX_SHOTS = int(os.environ.get("QCANCER_AER_MAX_SHOTS", 4000))
    AER_SWEEP_SHOTS = int(os.environ.get("QCANCER_AER_SWEEP_SHOTS", 200))

    def __init__(self, d, binary):
        self.d, self.binary = d, binary
        self.models = {}
        for n, m in sorted(d.get("models", {}).items()):
            mlp = MLP(m["mlp"]["hidden"], n_out=m["mlp"]["n_out"], n_in=int(n))
            mlp.load_state_dict(m["mlp"]["state"])
            vqcs = {ent: _vqc(e, int(n)) for ent, e in m["vqc"].items()}
            self.models[int(n)] = {"pipeline": m["pipeline"], "mlp": mlp.eval(), "vqc": vqcs,
                                   "params": {"mlp": m["mlp"]["n_params"], **{k: e["n_params"] for k, e in m["vqc"].items()}}}

    def _probs(self, prob):
        prob = np.atleast_1d(prob)
        return [round(1 - float(prob[0]), 5), round(float(prob[0]), 5)] if self.binary else [round(float(v), 5) for v in prob]

    SWEEP = list(range(11))     # gate error (%) for the per-image noise curve of a scaling model

    def shots_for(self, n, p, p1, ro, shots):
        """Shots actually used for an n-qubit model (Aer always samples; see the class docstring)."""
        if device_name(n, p, p1, ro) == "qiskit.aer":
            return min(int(shots) or 1000, self.AER_MAX_SHOTS)
        return int(shots)

    def _noisy_prob(self, v, z, p, p1, ro, shots):
        """Probabilities of trained model v at gate error p, readout error ro and `shots` (0 = exact), on PennyLane."""
        if p <= 0 and ro <= 0 and not shots:
            return predict_proba(v, z)
        return predict_proba(with_noise(v, p, self.shots_for(v.n, p, p1, ro, shots) or None, p1, ro), z)

    def _mitigated(self, v, z, p, p1, ro, shots, method):
        """Error-mitigated prediction of the n-qubit model v (same fields as Task.mitigated, without a per-gate-error sweep).

        n <= 8 with exact expectation values runs on default.mixed; Aer-backed sizes always sample, so they use the shots
        of shots_for(), the same for every folded circuit and for the calibration circuits."""
        used = self.shots_for(v.n, p, p1, ro, shots)
        m = qem.mitigate(v, z, p, p1, ro, used, method, seed=0)
        ideal_ez = qem.exact_expvals(v, z, 0.0, 0.0, 1)[0]
        r4 = lambda a: [round(float(x), 4) for x in np.ravel(a)]
        return {
            "method": method, "label": qem.LABELS[method], "measured": v.measured,
            "scales": m["scales"], "weights": [round(w, 4) for w in m["weights"]],
            "ez_raw": [r4(m["raw"][s]) for s in m["scales"]],
            "ez_corrected": [r4(m["corrected"][s]) for s in m["scales"]],
            "ez": r4(m["ez"]), "ez_ideal": r4(ideal_ez),
            "calibration": None if m["e0"] is None else {"e0": r4(m["e0"]), "e1": r4(m["e1"])},
            "circuit_runs": m["circuit_runs"], "shots_each": used, "shots_total": m["shots_total"],
            "probs": self._probs(qem.head(v, m["ez"])[0]),
        }

    def full_run(self, task, x, n, ring, noise_pct=0.0, shots=1000, p1_pct=None, readout_pct=0.0, true_label=None,
                 mitigation="none"):
        """Same response shape as Task.run (with the step-by-step circuit trace), for the n-qubit model with a CNOT or CZ ring."""
        m = self.models[n]
        v = m["vqc"][ring]
        z = m["pipeline"](np.asarray(x, dtype=np.float32).reshape(1, -1))
        p = float(noise_pct) / 100.0
        p1 = None if p1_pct is None else float(p1_pct) / 100.0
        ro, shots = float(readout_pct) / 100.0, int(shots)
        set_seed(0)
        classical = self._probs(predict_proba(m["mlp"], z)[0])
        ideal = self._probs(predict_proba(v, z)[0])
        # the noisy prediction is read from the same PennyLane run the Circuit Lab animates (as in Task.run)
        angles = (np.pi / 2) * np.tanh(z[0])
        used_shots = self.shots_for(n, p, p1, ro, shots)
        trace, _ = circuit_trace(v, angles, p, p1, ro, used_shots, self.binary)
        noisy = trace["readout"]["probs"]
        focus = 1 if self.binary else int(np.argmax(ideal))
        sweep_shots = self.AER_SWEEP_SHOTS if v.n > 8 else 0
        curve = []
        for lvl in self.SWEEP:
            set_seed(100 + lvl)
            curve.append(round(float(np.atleast_1d(self._probs(self._noisy_prob(v, z, lvl / 100.0, None, ro, sweep_shots)[0]))[focus]), 4))
        predictions = {"classical": classical, "ideal": ideal, "noisy": noisy}
        mit = None
        if mitigation != "none":
            mit = self._mitigated(v, z, p, p1, ro, shots, mitigation)
            predictions["mitigated"] = mit.pop("probs")
        return {
            "task": task.key, "classes": task.classes, "true_label": true_label, "qubits": n, "ring": ring,
            "z": [round(float(a), 4) for a in z[0]], "angles": [round(float(a), 4) for a in angles],
            "noise": float(noise_pct), "p1": p1_pct, "readout": float(readout_pct), "shots": shots,
            "model_used": {"kind": "ideal", "train_p": 0.0,
                           "label": f"{n}-qubit {ring} ring, trained on an ideal simulator, runs on "
                                    + device_name(n, p, p1, ro)},
            "simulator": device_name(n, p, p1, ro), "shots_used": self.shots_for(n, p, p1, ro, shots),
            "params": {"classical": m["params"]["mlp"], "quantum": m["params"][ring]},
            "predictions": predictions,
            "sweep": {"levels": self.SWEEP, "focus": focus, "quantum": curve, "classical": classical[focus]},
            "mitigation": mit,             # readout / zero-noise-extrapolation mitigation, qcancer/error_mitigation.py
            "trace": trace,
        }

    def run(self, x, noise_pct=0.0, shots=1000, p1_pct=None, readout_pct=0.0):
        """One image's 512 features -> prediction of every model at every qubit count."""
        x = np.asarray(x, dtype=np.float32).reshape(1, -1)
        p = float(noise_pct) / 100.0
        p1 = None if p1_pct is None else float(p1_pct) / 100.0
        ro = float(readout_pct) / 100.0
        shots = int(shots)
        rows = []
        for n, m in self.models.items():
            z = m["pipeline"](x)
            set_seed(0)
            row = {"qubits": n, "params": m["params"], "classical": self._probs(predict_proba(m["mlp"], z)[0])}
            for ent, v in m["vqc"].items():
                row[f"{ent}_ideal"] = self._probs(predict_proba(v, z)[0])
                set_seed(n)
                row[f"{ent}_noisy"] = self._probs(self._noisy_prob(v, z, p, p1, ro, shots)[0])
            row["simulator"] = device_name(n, p, p1, ro)
            row["shots_used"] = self.shots_for(n, p, p1, ro, shots)
            rows.append(row)
        return {"rows": rows, "noise": float(noise_pct), "readout": float(readout_pct), "shots": shots}

    def meta(self):
        d = self.d
        return {"label": d.get("label"), "source": d.get("source"), "runs": d.get("runs", []), "noise": d.get("noise", []),
                "pca_var": {int(k): v for k, v in d.get("pca_var", {}).items()}, "seeds": d.get("seeds", []),
                "noise_settings": d.get("noise_settings"), "sizes": d.get("sizes"),
                "models": sorted(self.models), "params": {n: m["params"] for n, m in self.models.items()}}


class Service:
    def __init__(self, art_dir):
        art_dir = Path(art_dir)
        with open(art_dir / "main_6qubit_models.pkl", "rb") as f:
            self.bundle = pickle.load(f)
        self.fx = FeatureExtractor()
        self.tasks = {k: Task(k, self.bundle[k], self.fx, art_dir) for k in ("breast", "path") if k in self.bundle}
        self.devices = self.bundle.get("devices", DEVICES)
        self.scaling = {}
        sp = art_dir / "scaling_6to12_qubit_models.pkl"
        if sp.exists():
            with open(sp, "rb") as f:
                sb = pickle.load(f)
            self.scaling = {k: Scaling(d, self.tasks[k].binary) for k, d in sb.get("tasks", {}).items() if k in self.tasks}
        op = art_dir / "ood_detectors.pkl"                      # written by scripts/fit_ood_detector.py
        if op.exists():
            with open(op, "rb") as f:
                ood = pickle.load(f)
            for k, t in self.tasks.items():
                t.input_check = ood["detectors"].get(k)
                t.input_check_report = ood.get("report", {}).get(k)
        mp = art_dir / "error_mitigation_results.pkl"           # written by scripts/run_error_mitigation_study.py
        if mp.exists():
            with open(mp, "rb") as f:
                ms = pickle.load(f)
            for k, t in self.tasks.items():
                if k in ms.get("tasks", {}):
                    t.mitigation_study = {**ms["tasks"][k], "settings": ms.get("settings")}
