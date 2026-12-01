"""Fit the input check (qcancer/ood.py: InputCheck) for both datasets and test it on images that are NOT in them.

For each dataset: Mahalanobis distance on the 512 ResNet18 features (+ on colour statistics for the colour tissue
images; a greyscale rule for breast ultrasound), fitted on the training split, thresholds at the 99.5th percentile
of the validation split. It then reports how often each kind of input is rejected:
  * the dataset's own test images            (should pass: false-rejection rate)
  * the other dataset's images               (tissue patches given to the breast model and vice versa)
  * synthetic images                          (noise, gradients, checkerboards, solid colours)
  * icons and logos from /usr/share/pixmaps   (everyday non-medical pictures)
  * natural photos from scikit-image          (a cat, people, objects, textures, a retina, a stained slide, ...)

    uv run python scripts/fit_ood_detector.py          # ~2 min; writes artifacts/ood_detectors.pkl
"""
import os
import pickle
import time
from pathlib import Path

import numpy as np
from medmnist import INFO
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root, so `qcancer` imports
from qcancer.core import FeatureExtractor, load_medmnist
from qcancer.ood import InputCheck

ROOT = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("QCANCER_ARTIFACTS", ROOT / "artifacts"))
TASKS = {"breast": {"flag": "breastmnist", "size": 224, "color": False},
         "path": {"flag": "pathmnist", "size": 28, "color": True}}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def as_task_input(img, task):
    """A PIL image prepared exactly like an upload to the app (colour mode and size of the dataset)."""
    t = TASKS[task]
    return np.asarray(img.convert("RGB" if t["color"] else "L").resize((t["size"], t["size"])))


def synthetic_images(n=60, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        kind = i % 5
        if kind == 0:
            a = rng.integers(0, 256, (224, 224, 3))                                   # noise
        elif kind == 1:
            g = np.linspace(0, 255, 224)
            a = np.stack([np.add.outer(g, g) / 2 * rng.uniform(0.3, 1)] * 3, -1)      # gradient
        elif kind == 2:
            k = rng.integers(4, 40)
            c = (np.add.outer(np.arange(224) // k, np.arange(224) // k) % 2) * 255   # checkerboard
            a = np.stack([c] * 3, -1)
        elif kind == 3:
            a = np.ones((224, 224, 3)) * rng.integers(0, 256, 3)                      # solid colour
        else:
            yy, xx = np.mgrid[:224, :224]
            r = np.hypot(yy - rng.integers(0, 224), xx - rng.integers(0, 224))
            a = np.stack([(np.sin(r / rng.uniform(3, 20)) + 1) * 127] * 3, -1)        # rings
        out.append(Image.fromarray(a.astype(np.uint8)))
    return out


def icon_images(folder="/usr/share/pixmaps", limit=60):
    out = []
    for p in sorted(Path(folder).glob("*.png"))[:limit]:
        try:
            im = Image.open(p)
            im.load()
            if im.mode in ("RGBA", "LA", "P"):
                bg = Image.new("RGB", im.size, (255, 255, 255))
                bg.paste(im.convert("RGBA"), mask=im.convert("RGBA").split()[-1])
                im = bg
            out.append(im)
        except OSError:
            pass
    return out


def skimage_photos():
    import skimage.data as sd
    out = {}
    for name in ["chelsea", "cat", "astronaut", "coffee", "rocket", "camera", "coins", "page", "text", "brick", "grass",
                 "gravel", "moon", "horse", "clock", "colorwheel", "logo", "hubble_deep_field", "immunohistochemistry", "retina"]:
        try:
            a = getattr(sd, name)()
        except Exception:
            continue
        a = a.astype(np.uint8) if a.dtype != np.uint8 else a
        if a.ndim == 3 and a.shape[-1] == 4:
            a = a[..., :3]
        out[name] = Image.fromarray(a).convert("RGB")
    return out


def main():
    fx = FeatureExtractor()
    raw, feats = {}, {}
    for task, t in TASKS.items():
        raw[task] = {}
        for split in ["train", "val", "test"]:
            imgs, _ = load_medmnist(t["flag"], split, size=t["size"] if task == "breast" else None)
            if task == "path" and split != "test":
                imgs = imgs[np.random.default_rng(0).permutation(len(imgs))[:20000]]   # plenty for 512-d statistics
            raw[task][split] = imgs
        feats[task] = {s: fx(raw[task][s]) for s in raw[task]}
        log(f"{task}: features for {sum(len(v) for v in raw[task].values())} images")

    synth, icons, photos = synthetic_images(), icon_images(), skimage_photos()
    detectors, report = {}, {}
    for task, t in TASKS.items():
        tr, va = raw[task]["train"], raw[task]["val"]
        det = InputCheck(color=t["color"]).fit(feats[task]["train"], feats[task]["val"], tr if t["color"] else None,
                                               va if t["color"] else None)
        other = "path" if task == "breast" else "breast"
        other_imgs = raw[other]["test"][np.random.default_rng(1).permutation(len(raw[other]["test"]))[:300]]
        to_rgb = lambda a: np.asarray(Image.fromarray(a).convert("RGB"))
        groups = {
            "own test images (should pass)": [Image.fromarray(a) for a in raw[task]["test"][:2000]],
            f"{other} images (other dataset)": [Image.fromarray(a) for a in other_imgs],
            "synthetic images": synth,
            "icons and logos": icons,
            "natural photos (scikit-image)": list(photos.values()),
        }
        rates, verdicts = {}, {}
        for g, ims in groups.items():
            task_imgs = np.stack([as_task_input(im, task) for im in ims])
            F = fx(task_imgs)
            res = [det.check(F[i], np.asarray(im.convert("RGB")), task_imgs[i]) for i, im in enumerate(ims)]
            rates[g] = float(np.mean([not r["in_distribution"] for r in res]))
            if g.startswith("natural"):
                verdicts = {n: ("rejected" if not r["in_distribution"] else "PASSED") for n, r in zip(photos, res)}
        detectors[task] = det
        report[task] = {"rejected": rates, "n": {g: len(v) for g, v in groups.items()}, "photos": verdicts,
                        "feature_threshold": det.features.threshold}
        log(f"{task}: feature threshold {det.features.threshold:.1f} (99.5th percentile of validation scores)")
        for g, r in rates.items():
            log(f"    rejected {100 * r:5.1f}%  {g} (n={len(groups[g])})")
        passed = [n for n, v in verdicts.items() if v == "PASSED"]
        log(f"    natural photos that passed: {passed or 'none'}")
    with open(ART / "ood_detectors.pkl", "wb") as f:
        pickle.dump({"detectors": detectors, "report": report}, f)
    log(f"saved {ART / 'ood_detectors.pkl'}")


if __name__ == "__main__":
    main()
