"""Out-of-distribution (OOD) check: is an input image like the images a model was trained on?

A classifier always answers with one of its classes, even for a photo of a dog. Before any prediction the app
therefore checks whether the image's 512 ResNet18 features look like the training images of that dataset:

    score = Mahalanobis distance of the features from the training features
            (mean and a shrunk covariance, Ledoit-Wolf, fitted on the training split only)

The threshold is a high percentile of the scores of the *validation* images (real, unseen images of the same kind),
so almost every genuine image passes and inputs unlike the dataset are rejected. Rejected images get no prediction.
This is a classical safeguard in front of the hybrid model; it does not make the model a diagnostic tool.
"""
import numpy as np
from sklearn.covariance import LedoitWolf

DEFAULT_PERCENTILE = 99.5


class OODDetector:
    def __init__(self, percentile=DEFAULT_PERCENTILE):
        self.percentile = percentile

    def fit(self, X_train, X_val):
        X_train = np.asarray(X_train, dtype=np.float64)
        self.mean = X_train.mean(0)
        self.precision = LedoitWolf().fit(X_train - self.mean).precision_
        self.val_scores = self.score(X_val)
        self.threshold = float(np.percentile(self.val_scores, self.percentile))
        return self

    def score(self, X):
        d = np.asarray(X, dtype=np.float64).reshape(-1, len(self.mean)) - self.mean
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.precision, d))

    def check(self, x):
        """One image's features -> {"in_distribution", "score", "threshold", "ratio"} (ratio > 1 = rejected)."""
        s = float(self.score(x)[0])
        return {"in_distribution": s <= self.threshold, "score": round(s, 2), "threshold": round(self.threshold, 2),
                "ratio": round(s / self.threshold, 3), "percentile": self.percentile}


def colour_stats(imgs):
    """(N, H, W, 3) uint8 RGB -> (N, 12): mean and std of R, G, B and of hue (as cos/sin), saturation and value."""
    x = np.asarray(imgs, dtype=np.float64) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    v, c = mx, mx - mn
    s = np.where(mx > 1e-6, c / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros_like(mx)
    nz = c > 1e-6
    h = np.where(nz & (mx == r), ((g - b) / np.maximum(c, 1e-6)) % 6, h)
    h = np.where(nz & (mx == g), (b - r) / np.maximum(c, 1e-6) + 2, h)
    h = np.where(nz & (mx == b), (r - g) / np.maximum(c, 1e-6) + 4, h)
    ang = h * np.pi / 3
    chans = [r, g, b, np.cos(ang) * s, np.sin(ang) * s, s, v]
    axes = tuple(range(1, x.ndim - 1))
    return np.concatenate([np.stack([ch.mean(axes) for ch in chans], 1),
                           np.stack([ch.std(axes) for ch in chans[:3] + chans[5:]], 1)], 1)[:, :12]


class InputCheck:
    """Everything the app checks before it predicts, for one dataset.

    features : Mahalanobis distance of the ResNet18 features (OODDetector)            -- both datasets
    colour   : Mahalanobis distance of simple colour statistics (H&E stain colours)    -- colour datasets (PathMNIST)
               rejected when the colours are far off (> colour_hard x threshold), or off (> 1 x) while the features
               are also borderline (> colour_soft_features x their threshold). Stain colours vary between hospitals,
               so colour alone is only trusted when it is clearly wrong.
    greyscale: mean saturation of the uploaded image must be low                      -- greyscale datasets (BreastMNIST)
    """

    # The colour threshold is looser (99.9th percentile): PathMNIST's test images come from another hospital with
    # slightly different staining, and a stricter colour threshold mostly rejects those genuine images.
    def __init__(self, color, percentile=DEFAULT_PERCENTILE, colour_percentile=99.9, colour_hard=2.0,
                 colour_soft_features=0.7, max_saturation=0.15):
        self.color, self.percentile, self.max_saturation = color, percentile, max_saturation
        self.colour_percentile, self.colour_hard, self.colour_soft_features = colour_percentile, colour_hard, colour_soft_features

    def fit(self, X_train, X_val, imgs_train, imgs_val):
        self.features = OODDetector(self.percentile).fit(X_train, X_val)
        if self.color:
            self.colour = OODDetector(self.colour_percentile).fit(colour_stats(imgs_train), colour_stats(imgs_val))
        return self

    def check(self, features, original_rgb, task_img):
        """features: (512,) of the image as the model sees it; original_rgb: the upload as RGB array;
        task_img: the upload prepared like the dataset (size, colour mode). Returns a dict with a verdict and reasons."""
        out = {"features": self.features.check(features), "reasons": []}
        if not out["features"]["in_distribution"]:
            out["reasons"].append("its image features are unlike every training image")
        if self.color:
            out["colour"] = self.colour.check(colour_stats(np.asarray(task_img)[None]))
            c, f = out["colour"]["ratio"], out["features"]["ratio"]
            if c > self.colour_hard or (c > 1 and f > self.colour_soft_features):
                out["reasons"].append("its colours are unlike stained tissue")
        else:
            sat = float(colour_stats(np.asarray(original_rgb)[None])[0, 5])
            out["saturation"] = round(sat, 3)
            if sat > self.max_saturation:
                out["reasons"].append("it is a colour image, but breast ultrasound images are greyscale")
        out["in_distribution"] = not out["reasons"]
        return out
