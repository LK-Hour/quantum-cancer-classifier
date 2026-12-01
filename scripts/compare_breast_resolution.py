"""Why BreastMNIST at 224 x 224? A small check on our own pipeline (report section 4.2.1).

Same pipeline as the app: frozen ImageNet backbone -> 512+ features -> StandardScaler -> PCA(6) -> StandardScaler -> model.

ResNet18 on BreastMNIST at 28, 64, 128 and 224 pixels (smaller images are upsampled to 224 for the network).

For each resolution: logistic regression on all features (no PCA), then on the 6 PCA features: logistic regression, the tiny
MLP and the 6-qubit VQC (CNOT ring, PennyLane default.qubit), 5 seeds each. Test metrics are mean +- std over seeds.
The test set is not used to choose anything.

    uv run python scripts/compare_breast_resolution.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from qcancer.core import (DEVICE, FeaturePipeline, binary_metrics, load_medmnist, predict_proba, set_seed,  # noqa: E402
                          train_model)

SEEDS = range(5)
LR_QUANTUM, LR_CLASSICAL = 0.05, 0.01
RESOLUTIONS = [28, 64, 128, 224]
OUT = ROOT / "results" / "E1_breast_resolution.csv"
torch.set_num_threads(2)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def make_backbone(name):
    """Frozen ImageNet backbone returning one feature vector per image."""
    import torchvision.models as tv
    weights = getattr(tv, {"resnet18": "ResNet18_Weights", "resnet34": "ResNet34_Weights", "resnet50": "ResNet50_Weights",
                           "densenet121": "DenseNet121_Weights"}[name]).DEFAULT
    net = getattr(tv, name)(weights=weights)
    if name.startswith("resnet"):
        net.fc = torch.nn.Identity()
    else:
        net.classifier = torch.nn.Identity()
    return net.to(DEVICE).eval()


@torch.no_grad()
def extract(net, imgs, batch_size=32):
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
    feats = []
    for i in range(0, len(imgs), batch_size):
        x = torch.as_tensor(imgs[i:i + batch_size]).to(DEVICE).float() / 255.0
        x = x.unsqueeze(1).repeat(1, 3, 1, 1) if x.ndim == 3 else x.permute(0, 3, 1, 2)
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)   # same as qcancer.core.FeatureExtractor
        out = net((x - mean) / std)
        feats.append(torch.flatten(out, 1).cpu().numpy())
    return np.concatenate(feats)


def load(size):
    """Images and labels of the official splits. Labels recoded as in the main pipeline: malignant = 1, normal/benign = 0."""
    from medmnist import INFO
    malignant_key = int([k for k, v in INFO["breastmnist"]["label"].items() if "malignant" in v.lower()][0])
    data = {s: load_medmnist("breastmnist", s, size=None if size == 28 else size) for s in ("train", "val", "test")}
    return {s: d[0] for s, d in data.items()}, {s: (d[1] == malignant_key).astype(int) for s, d in data.items()}


def evaluate(F_, y, label):
    """Rows of test metrics for one set of features."""
    rows = []

    def add(model_name, seed, m):
        rows.append({"setting": label, "model": model_name, "seed": seed, **{k: float(m[k]) for k in ("accuracy", "auc")}})

    lr_all = LogisticRegression(max_iter=3000, class_weight="balanced")
    mu, sd = F_["train"].mean(0), F_["train"].std(0) + 1e-8
    lr_all.fit((F_["train"] - mu) / sd, y["train"])
    add("Logistic regression, all features", 0, binary_metrics(y["test"], lr_all.predict_proba((F_["test"] - mu) / sd)[:, 1]))

    pipe = FeaturePipeline(6).fit(F_["train"])
    Z = {s: pipe(F_[s]) for s in F_}
    var = float(pipe.pca.explained_variance_ratio_.sum())
    lr6 = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Z["train"], y["train"])
    add("Logistic regression, 6 PCA features", 0, binary_metrics(y["test"], lr6.predict_proba(Z["test"])[:, 1]))
    for seed in SEEDS:
        for name, spec, lr in [("MLP (6 features)", {"kind": "mlp", "hidden": [3], "n_out": 1}, LR_CLASSICAL),
                               ("VQC, CNOT ring (6 features)", {"kind": "vqc", "n_qubits": 6, "n_out": 1}, LR_QUANTUM)]:
            model, _ = train_model(spec, Z["train"], y["train"], Z["val"], y["val"], lr, seed)
            add(name, seed, binary_metrics(y["test"], predict_proba(model, Z["test"])))
    for r in rows:
        r["feature_dim"], r["pca6_variance"] = F_["train"].shape[1], var
    return rows


def main():
    rows = []
    log(f"resolution check, ResNet18 (device {DEVICE})")
    net = make_backbone("resnet18")
    for size in RESOLUTIONS:
        imgs, y = load(size)
        F_ = {s: extract(net, imgs[s]) for s in imgs}
        rows += [{**r, "experiment": "resolution"} for r in evaluate(F_, y, f"ResNet18 @ {size}x{size}")]
        log(f"   {size}x{size} done")
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    g = df.groupby(["experiment", "setting", "model"], sort=False)
    tab = g.agg(acc=("accuracy", "mean"), acc_sd=("accuracy", "std"), auc=("auc", "mean"), auc_sd=("auc", "std"),
                n=("seed", "count"), dim=("feature_dim", "first"), var6=("pca6_variance", "first")).reset_index()
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 40)
    for exp, part in tab.groupby("experiment", sort=False):
        print(f"\n== {exp}")
        for setting, p in part.groupby("setting", sort=False):
            print(f"  {setting}   (feature dim {int(p['dim'].iloc[0])}, 6 PCA components keep {100 * p['var6'].iloc[0]:.1f}% variance)")
            for _, r in p.iterrows():
                print(f"      {r['model']:38s} acc {r['acc']:.3f} +- {np.nan_to_num(r['acc_sd']):.3f}   AUC {r['auc']:.3f} +- {np.nan_to_num(r['auc_sd']):.3f}   (n={int(r['n'])})")
    log(f"saved {OUT}")


if __name__ == "__main__":
    main()
