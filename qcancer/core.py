"""Feature extractor, PCA pipeline, classical baselines, training loop (serial and parallel) and metrics.

Shared by the notebook (notebooks/quantum_cancer_classification.ipynb), the training scripts and the web app.
The quantum model itself is qcancer.quantum_circuits.VQC (PennyLane).
"""
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

from .quantum_circuits import N_LAYERS, VQC, with_noise

N_QUBITS = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() and not os.environ.get("QCANCER_FORCE_CPU") else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- features -------------------
class FeatureExtractor:
    """Frozen ImageNet ResNet18: uint8 images (N,H,W) or (N,H,W,3) -> (N, 512) features."""

    def __init__(self, device=DEVICE):
        from torchvision.models import ResNet18_Weights, resnet18
        self.device = device
        net = resnet18(weights=ResNet18_Weights.DEFAULT)
        net.fc = nn.Identity()
        self.net = net.to(device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, imgs, batch_size=64):
        feats = []
        for i in range(0, len(imgs), batch_size):
            x = torch.as_tensor(imgs[i:i + batch_size]).to(self.device).float() / 255.0
            x = x.unsqueeze(1).repeat(1, 3, 1, 1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
            if x.shape[-1] != 224 or x.shape[-2] != 224:
                x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            feats.append(self.net((x - self.mean) / self.std).cpu().numpy())
        return np.concatenate(feats)


class FeaturePipeline:
    """StandardScaler -> PCA(6) -> StandardScaler, fitted on training features only (picklable)."""

    def __init__(self, n_components=N_QUBITS):
        self.n_components = n_components

    def fit(self, X):
        self.s_in = StandardScaler().fit(X)
        self.pca = PCA(n_components=self.n_components, random_state=0).fit(self.s_in.transform(X))
        self.s_out = StandardScaler().fit(self.pca.transform(self.s_in.transform(X)))
        return self

    def __call__(self, X):
        return self.s_out.transform(self.pca.transform(self.s_in.transform(X))).astype(np.float32)


# ---------------------------------------------------------------- models ---------------------
# The quantum classifier (PennyLane) is VQC in quantum_circuits.py; the classical baselines are below.
class MLP(nn.Module):
    def __init__(self, hidden, n_out=1, n_in=N_QUBITS):
        super().__init__()
        self.n_out = n_out
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        out = self.net(z)
        return out.squeeze(-1) if self.n_out == 1 else out


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(spec):
    """A model from a plain dict (picklable, so training can run in worker processes).
    {"kind": "mlp", "hidden": [3], "n_out": 1, "n_in": 6}
    {"kind": "vqc", "n_qubits": 6, "n_out": 1, "entangler": "CNOT", "p": 0.0}   (p > 0: noise-aware training)"""
    spec = dict(spec)
    kind = spec.pop("kind")
    if kind == "mlp":
        return MLP(spec.pop("hidden"), **spec)
    if kind == "vqc":
        return VQC(**spec)
    raise ValueError(f"unknown model kind {kind!r}")


# ---------------------------------------------------------------- training / inference -------
def train_model(make_model, Xtr, ytr, Xva, yva, lr, seed, batch_size=32, max_epochs=60, patience=10):
    # Adam + early stopping on validation loss. Binary: class-weighted BCE. Multi-class: cross-entropy.
    # make_model: a spec dict for build_model, or a function returning a fresh model.
    set_seed(seed)
    model = build_model(make_model) if isinstance(make_model, dict) else make_model()
    binary = model.n_out == 1
    ydtype = torch.float32 if binary else torch.long
    Xtr_t, ytr_t = torch.as_tensor(Xtr, dtype=torch.float32), torch.as_tensor(ytr, dtype=ydtype)
    Xva_t, yva_t = torch.as_tensor(Xva, dtype=torch.float32), torch.as_tensor(yva, dtype=ydtype)
    if binary:
        pos_weight = torch.tensor(float((ytr == 0).sum()) / max(float((ytr == 1).sum()), 1.0))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_val, best_state, bad_epochs = float("inf"), None, 0
    t0 = time.time()
    for _ in range(max_epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(np.mean([loss_fn(model(Xva_t[i:i + 1024]), yva_t[i:i + 1024]).item()
                                      for i in range(0, len(Xva_t), 1024)]))
        if val_loss < best_val - 1e-4:
            best_val, bad_epochs = val_loss, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return model, time.time() - t0


def predict_proba(model, inputs):
    # binary -> (N,) probability of class 1; multi-class -> (N, classes)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(inputs), 1024):
            logits = model(torch.as_tensor(inputs[i:i + 1024], dtype=torch.float32))
            out.append((torch.sigmoid(logits) if model.n_out == 1 else torch.softmax(logits, dim=-1)).numpy())
    return np.concatenate(out)


def val_loss(model, Z, y):
    """Validation loss of a trained model (the quantity used to pick the best seed; the test set is never used)."""
    model.eval()
    with torch.no_grad():
        out = model(torch.as_tensor(Z, dtype=torch.float32))
        if model.n_out == 1:
            pw = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0))
            return nn.BCEWithLogitsLoss(pos_weight=pw)(out, torch.as_tensor(y, dtype=torch.float32)).item()
        return nn.CrossEntropyLoss()(out, torch.as_tensor(y, dtype=torch.long)).item()


# ---------------------------------------------------------------- parallel training ---------
# PennyLane's simulators run on the CPU, so independent trainings (seeds, noise levels, qubit counts) run side by
# side in worker processes. Spare cores go to the workers as extra threads: a noisy 6-qubit training batch
# (default.mixed, batch 32) is ~1.5x faster with 3 threads than with 1, and more threads give nothing.
def default_workers():
    """QCANCER_WORKERS, else: CPU cores - 2, at most 8, and at most one per ~1.2 GB of available memory
    (a worker training a noisy circuit holds every intermediate density matrix for backpropagation)."""
    if "QCANCER_WORKERS" in os.environ:
        return max(1, int(os.environ["QCANCER_WORKERS"]))
    by_cpu = max(1, min(8, (os.cpu_count() or 2) - 2))
    try:
        with open("/proc/meminfo") as f:
            avail_gb = int(next(l for l in f if l.startswith("MemAvailable")).split()[1]) / 2 ** 20
        return max(1, min(by_cpu, int(avail_gb / 1.2)))
    except (OSError, StopIteration, ValueError):
        return by_cpu


def worker_threads(n_workers):
    """QCANCER_WORKER_THREADS, else the free cores shared out between the workers, at most 3 each."""
    if "QCANCER_WORKER_THREADS" in os.environ:
        return max(1, int(os.environ["QCANCER_WORKER_THREADS"]))
    return max(1, min(3, (os.cpu_count() or 2) // max(1, n_workers)))


def _init_worker(threads=1):
    torch.set_num_threads(threads)


def _train_job(job):
    model, secs = train_model(job["spec"], job["Xtr"], job["ytr"], job["Xva"], job["yva"], job["lr"], job["seed"],
                              **job.get("kw", {}))
    return model, secs, val_loss(model, job["Xva"], job["yva"])


def _progress(done, total, t0, label):
    if label and (done == total or done % max(1, total // 20) == 0):
        print(f"{time.strftime('%H:%M:%S')}     {label}: {done}/{total} done ({(time.time() - t0) / 60:.1f} min)", flush=True)


def run_parallel(fn, items, workers=None, label=None):
    """[fn(item) for item in items], in `workers` processes (fn must be a module-level function).
    label: print a progress line as jobs finish (about every 5%)."""
    workers = default_workers() if workers is None else workers
    t0 = time.time()
    if workers <= 1 or len(items) <= 1:
        out = []
        for it in items:
            out.append(fn(it))
            _progress(len(out), len(items), t0, label)
        return out
    n = min(workers, len(items))
    threads = worker_threads(n)
    if label:
        print(f"{time.strftime('%H:%M:%S')}     {label}: {len(items)} jobs on {n} worker processes x {threads} threads", flush=True)
    # workers: `threads` PyTorch/OpenMP threads each and no GPU (PennyLane runs on the CPU; CUDA costs ~0.5 GB each)
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES")}
    os.environ.update({"OMP_NUM_THREADS": str(threads), "CUDA_VISIBLE_DEVICES": ""})
    try:
        with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(threads,)) as pool:
            futures = {pool.submit(fn, it): i for i, it in enumerate(items)}
            out = [None] * len(items)
            for done, fut in enumerate(as_completed(futures), 1):
                out[futures[fut]] = fut.result()
                _progress(done, len(items), t0, label)
            return out
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def predict_noisy(job):
    """Class probabilities of a trained VQC on a noisy PennyLane device (picklable, for run_parallel).
    job: {"model", "Z", "p", "shots" (None = exact), "p1" (optional), "readout" (optional), "seed" (optional)}"""
    set_seed(job.get("seed", 0))
    m = with_noise(job["model"], job.get("p", 0.0), job.get("shots"), job.get("p1"), job.get("readout", 0.0))
    return predict_proba(m, job["Z"])


def train_many(jobs, workers=None, label="training"):
    """Train every job {"spec", "Xtr", "ytr", "Xva", "yva", "lr", "seed", "kw"} -> [(model, seconds, val_loss)],
    in the same order. Runs in `workers` processes (QCANCER_WORKERS, default: CPU cores - 2, at most 8)."""
    return run_parallel(_train_job, jobs, workers, label)


def binary_metrics(y_true, prob):
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y_true, pred), "balanced_acc": balanced_accuracy_score(y_true, pred),
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "f1": f1_score(y_true, pred, zero_division=0), "auc": roc_auc_score(y_true, prob)}


def multiclass_metrics(y_true, prob):
    pred = prob.argmax(1)
    return {"accuracy": accuracy_score(y_true, pred), "balanced_acc": balanced_accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro", zero_division=0),
            "macro_auc": roc_auc_score(y_true, prob, multi_class="ovr", average="macro",
                                       labels=np.arange(prob.shape[1]))}


def load_medmnist(flag, split, size=None):
    import medmnist
    from medmnist import INFO
    DataClass = getattr(medmnist, INFO[flag]["python_class"])
    if size:
        try:
            ds = DataClass(split=split, download=True, size=size)
        except Exception as e:
            print(f"[{flag}/{split}] size={size} not available ({type(e).__name__}); using 28x28 images.")
            ds = DataClass(split=split, download=True)
    else:
        ds = DataClass(split=split, download=True)
    return np.asarray(ds.imgs), np.asarray(ds.labels).ravel()
