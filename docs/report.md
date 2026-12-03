# Hybrid Quantum Transfer Learning for Cancer Image Classification under Realistic Hardware Noise

**Course:** Quantum Computing, Cambodia Academy of Digital Technology (CADT), Year 4, Term 1
**Authors:** _[names]_
**Date:** November 2026

---

## Abstract

We study whether a small variational quantum classifier (VQC) can classify medical images, and how it behaves under hardware-like noise. A frozen ImageNet-pretrained ResNet18 extracts 512 features from each image. A standardise → PCA → standardise pipeline compresses them to one number per qubit. Each number is turned into a rotation angle θ = (π/2)*tanh(z) and loaded into its qubit with an RY gate. The circuit then applies two layers of trainable RY/RZ rotations, each followed by a ring of entangling gates (CNOT or CZ), and is read out through ⟨Z⟩ measurements. Every quantum model is compared with classical models that receive exactly the same inputs: a size-matched multilayer perceptron (MLP) with almost the same number of parameters, and logistic regression. Two MedMNIST datasets are used: BreastMNIST (binary, 780 ultrasound images) and PathMNIST (9 classes, 107,180 histology patches).

With 6 qubits, the CNOT-ring VQC reaches a test AUC of **0.843** on BreastMNIST, against **0.868** for the MLP (about 0.79 against 0.85 when all 780 images are pooled in a cross-validation, §4.2.1). On the full PathMNIST dataset it reaches a macro-AUC of **0.912**, against **0.933**. Over 10 training seeds with bootstrap intervals, the BreastMNIST gap (−0.033 AUC, 95% interval [−0.104, +0.033]) is not statistically distinguishable from zero. The quantum model learns both tasks but never outperforms its classical counterpart.

All circuits are built, trained and run with PennyLane (large noisy circuits on Qiskit Aer through pennylane-qiskit), including training under noise on PennyLane's exact density-matrix simulator. The noise model covers depolarizing gate errors, readout errors and finite shots, plus noise profiles based on the published error rates of six quantum processors. On PathMNIST, accuracy (on a 300-image test subset) falls from 67.7% (ideal simulator, 1,000 shots) to 57.6% on an early-NISQ-era profile. **Noise-aware training**, where the circuit is trained on a noisy simulator, recovers 64.1%. At 5% gate error it raises accuracy from 43.7% to 62.9%. On current best-in-class device profiles the loss from noise is about one percentage point. We also tested two error-mitigation techniques, readout-error mitigation and zero-noise extrapolation: with exact expectation values they remove most of the noise bias, but with 1,000 shots zero-noise extrapolation adds more shot noise than the bias it removes on good devices (§5.12).

A qubit-scaling study (6 → 12 qubits, with as many PCA features as qubits, on PennyLane's statevector simulators; 14 qubits is beyond what our CPU can train) shows that more qubits help mainly because the circuit sees more of the image. PathMNIST accuracy rises from 62.0% to 68.8%, and the macro-AUC gap to the size-matched MLP shrinks from 0.027 to 0.020. The choice of entangling gate decides noise robustness. At 2% gate error, the CNOT-ring circuit loses up to 18 points as it grows, while the CZ-ring circuit loses less than 1 point. We explain this through the *light cone* of each measurement. An interactive web application visualises the circuit step by step and reproduces the results.

---

## 1. Introduction

Quantum machine learning (QML) asks whether quantum circuits can serve as useful learning models. Present-day hardware is in the *noisy intermediate-scale quantum* (NISQ) era [6]. Devices have tens to hundreds of qubits, but every gate and measurement is error-prone, so practical QML models must be small and shallow. A common way to apply such small circuits to high-dimensional data like images is **hybrid quantum transfer learning** [3]: a pretrained classical network extracts features, and a quantum circuit acts as the trainable classifier head.

Benchmarking QML fairly is difficult. Claims of quantum advantage often fail when quantum models are compared with properly tuned classical baselines of similar capacity [7]. This project is therefore designed around a **like-for-like comparison**. The quantum and classical heads see identical inputs and have almost identical parameter counts. All hyper-parameters were fixed before any test-set score was examined, and multi-seed results are reported with confidence intervals.

**Research questions**
1. Can a 6-qubit VQC learn to classify cancer images from compressed pretrained features?
2. How does it compare with a classical model of the same size and with the same inputs?
3. How much accuracy survives realistic hardware noise (gate error, readout error, finite shots), and can noise-aware training mitigate the loss?
4. Do scarce training data and noise compound each other?
5. Does adding qubits (and therefore features) help, and how does the choice of entangling gate affect accuracy and noise robustness as circuits grow?

**Contributions**
- An end-to-end hybrid pipeline evaluated on a binary task (BreastMNIST) and a 9-class task (PathMNIST, including the full 90,000-image training set).
- An explicit account of how classical features become qubit states (§4.2): standardisation, PCA, whitening and bounded angle encoding, with a worked example.
- Training under noise with PennyLane's density-matrix simulator on the full 90,000-image dataset, parallelised over CPU cores, and 6–12 qubit circuits on PennyLane's `lightning.qubit` and Qiskit Aer.
- A systematic noise study: 8 gate-error levels × 4 shot settings, 7 device-like noise profiles, and models trained ideally compared with noise-aware ones.
- A qubit-scaling study (6–12 qubits) comparing CNOT and CZ entanglers, with an explanation based on light cones.
- A test of error mitigation (readout-error mitigation and zero-noise extrapolation) on the trained 6–12 qubit circuits, and a resolution check of the image input on all 780 BreastMNIST images (§4.2.1).
- An interactive educational web application that visualises the quantum computation step by step, with an input check that refuses to classify images unlike the training data.

---

## 2. Background

**Qubits and the Bloch sphere.** A qubit's state is a unit vector |ψ⟩ = α|0⟩ + β|1⟩ with |α|² + |β|² = 1. Up to a global phase, a single-qubit pure state is a point on the Bloch sphere, with |0⟩ at the north pole and |1⟩ at the south pole. Its Bloch vector is (⟨X⟩, ⟨Y⟩, ⟨Z⟩). A *mixed* state, caused by noise or by entanglement with other qubits, is a point inside the sphere. An n-qubit register has 2ⁿ amplitudes, and its density matrix ρ has 4ⁿ entries.

**Gates.** The rotation gates used in this project are

  RY(θ) = [[cos θ/2, −sin θ/2], [sin θ/2, cos θ/2]],  RZ(φ) = diag(e^{−iφ/2}, e^{iφ/2}).

RY rotates the state about the Y axis and changes the probabilities of reading 0 and 1. RZ rotates about the Z axis and changes only the relative phase. CNOT flips a target qubit when the control qubit is |1⟩. CZ flips the sign of |11⟩ and is symmetric in its two qubits. Acting on superpositions, both create **entanglement** [11].

**Measurement.** Measuring in the computational basis yields 0 or 1. The expectation value ⟨Z⟩ = P(0) − P(1) ∈ [−1, 1] is estimated by repeating the circuit N times (**shots**). The statistical error is at most 1/√N.

**Variational quantum classifiers.** A VQC encodes data x into a quantum state, applies a parameterised circuit U(w), and measures an observable: f(x; w) = ⟨ψ(x)| U(w)† O U(w) |ψ(x)⟩. The output is a smooth function of w and is trained by gradient descent, much like a neural network [4]. On hardware, gradients are obtained with the parameter-shift rule. In simulation, they can be obtained by ordinary backpropagation.

**Noise.** We use the **depolarizing channel**, which with probability p replaces a qubit's state by the maximally mixed state:
ρ → (1 − 4p/3) ρ + (4p/3), (I/2 ⊗ Tr_q ρ).
This is equivalent to applying X, Y or Z, each with probability p/3. **Readout error** flips a measured bit with probability r, which shrinks ⟨Z⟩ by a factor (1 − 2r).

**Barren plateaus and light cones.** For random deep circuits, and for *global* cost functions even in shallow circuits, gradients vanish exponentially with the number of qubits [8, 9]. Whether an observable is local or global after it is propagated back through the circuit depends on the entangling gates. This is the *light cone* of the measurement, and it turns out to decide both trainability and noise robustness in our experiments (§5.10).

**Principal component analysis (PCA).** PCA finds orthogonal directions in feature space, ordered by how much of the data's variance lies along each one. Projecting onto the first k directions is the best linear k-dimensional summary of the data in the least-squares sense. We use it to fit 512 features into a handful of qubits (§4.2).

---

## 3. Data

Both datasets come from **MedMNIST v2** [1], a benchmark of standardised medical image datasets. Every image of both datasets is used.

| | BreastMNIST | PathMNIST |
|---|---|---|
| Original dataset | **Breast Ultrasound Images (BUSI)**, Al-Dhabyani et al. [13]: 780 images from 600 women | **NCT-CRC-HE-100K** (100,000 patches from 86 slides) and **CRC-VAL-HE-7K** (7,180 patches from 50 other patients), Kather et al. [14] |
| Modality | Breast ultrasound, grayscale | Colorectal cancer histology, H&E-stained tissue patches, RGB |
| Resolution used | 224 × 224 (MedMNIST+ [16] `breastmnist_224`, reason in §4.2.1) | 28 × 28 (upsampled to 224 × 224 for ResNet18) |
| Classes | 2: malignant (1) vs normal/benign (0) | 9 tissue types |
| Original class counts | 133 normal, 437 benign, 210 malignant → **210 malignant vs 570 normal/benign** | 9 original classes kept as they are (no merging) |
| Class balance | 26.9% malignant in every split | training classes 8.8–14.3% each; test classes 4.7–18.6%; uniform-guess accuracy 1/9 = 11.1% |
| **Train** | **546** | **89,996** (from NCT-CRC-HE-100K) |
| **Validation** | **78** | **10,004** (from NCT-CRC-HE-100K) |
| **Test** | **156** | **7,180** (= CRC-VAL-HE-7K) |
| **Total** | **780** | **107,180** |
| How MedMNIST split it | all 780 BUSI images, split 7 : 1 : 2 | NCT-CRC-HE-100K split 9 : 1 into train / validation; CRC-VAL-HE-7K kept whole as the test set |
| File (downloaded to `~/.medmnist/`) | `breastmnist_224.npz` | `pathmnist.npz` |

The official splits are used. The BreastMNIST labels (normal, benign, malignant) are recoded so that *malignant* is the positive class, which means that sensitivity measures "cancers caught". Because only 27% of the images are malignant, training uses a class-weighted loss (§4.7.1). PathMNIST's nine classes are adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated stroma, and colorectal adenocarcinoma epithelium (the tumour itself). The PathMNIST test split (CRC-VAL-HE-7K) comes from different patients at a different clinical centre than the training data, so it also tests generalisation across sites.

**All models train on the full training splits** (546 and 89,996 images) and are selected on the full validation splits (§4.7.3). Only the slowest noisy *evaluations* use a stratified subset of the PathMNIST test set (200, 300, 1,000 or 2,000 images, §4.8). The one deliberate exception is the data-size experiment (§5.3), which trains on 20–546 BreastMNIST images on purpose. The test split is never used for training, model selection or hyper-parameter choice.

---

## 4. Methods

### 4.1 Overview and experimental runs

```
image ─► ResNet18 (frozen) ─► 512 features ─► Scaler → PCA(n) → Scaler ─► n numbers z
      ─► angle encoding RY((π/2)*tanh z) ─► 2 × [RY, RZ on every qubit + CNOT/CZ ring] ─► ⟨Z⟩ ─► classical readout ─► prediction
```

The results come from three runs that share the same code (the `qcancer` package, which the notebook imports):

| Run | What it produces | Seeds | Used in |
|---|---|---|---|
| **Final-phase notebook** `notebooks/quantum_cancer_classification.ipynb` (locked configuration) | Part A: BreastMNIST model comparison with bootstrap intervals, noise, data size × noise. Part B: PathMNIST (full dataset) with CNOT and CZ rings. Part C: 6–12 qubit scaling and noise. Seven figures and CSV tables in `results/` | Breast 10 (comparison), 3 (noise, data size); Path 3; scaling 3 (breast) / 1 (path) | §5.1, §5.3, §5.4, §5.8–5.10 |
| **`scripts/train_main_6qubit_models.py`** | The 6-qubit web-app models: BreastMNIST (best of 5 seeds by validation loss) and PathMNIST on the **full** dataset, noise-aware models, gate-error × shots grid, device profiles. Writes `artifacts/main_6qubit_models.pkl` | Breast 5 (best kept); Path 1 | §5.1, §5.2, §5.4–5.7 |
| **`scripts/train_scaling_6to12_qubit_models.py`** | The 6–12 qubit models (CNOT and CZ rings) and their noisy runs; the notebook's Part C loads these results. Writes `artifacts/scaling_6to12_qubit_models.pkl` | Breast 3, Path 1 | §5.8–5.9 |

The notebook's Part C does not train its own copies of the 6–12 qubit models: it loads the results of `scripts/train_scaling_6to12_qubit_models.py` (and runs that script if they are missing), so the report and the web app use the same models.

### 4.2 From image to qubits: feature extraction, PCA and angle encoding

The circuit cannot take an image directly. This section describes, step by step, how one image becomes n rotation angles, one per qubit (n = 6 unless stated otherwise):

```
image ─► ResNet18 ─► x ∈ ℝ⁵¹² ─► standardise ─► PCA ─► p ∈ ℝⁿ ─► standardise ─► z ∈ ℝⁿ ─► θ = (π/2)*tanh(z) ─► RY(θᵢ) on qubit i
         (frozen)                 (512 → 512)   (512 → n)       (n → n)
```

Every fitted quantity below (means, standard deviations, principal axes) is computed on the **training split only**. It is then applied unchanged to validation, test and uploaded images, so no test information reaches the model. The three fitted steps are bundled in one object (`FeaturePipeline` in `qcancer/core.py`), which is saved with the trained models so the web app applies exactly the same transform.

#### 4.2.1 Classical feature extraction
Grayscale images are copied into three channels. Each image is resized to 224 × 224 (bilinear), normalised with the ImageNet mean and standard deviation, and passed through a **frozen ResNet18** [2] with its final fully connected layer removed. The output is the 512-dimensional globally pooled feature vector **x**. The network is never fine-tuned; it acts as a fixed, generic image descriptor. The features come after a ReLU, so they are non-negative, and their scales differ (on the BreastMNIST test set they range from 0 to 10.2).

**Why ResNet18.** The backbone was chosen as a standard, small default, not by comparing several networks, and the report claims no more than that:

1. *Standard reference network.* ResNet-18 is one of the baseline networks of the MedMNIST benchmark [1], and it is one of the networks evaluated in the MedMNIST+ study [16], including on BreastMNIST. Results with it are therefore easy to compare with the literature.
2. *Small and fast.* It has about 11.7 million parameters and runs on the 4 GB GPU used here, and on the CPU-only server of the web app, so a prediction needs only a few milliseconds of feature extraction.
3. *The output size suits the pipeline.* Its 512-dimensional feature vector is reduced by PCA to the 6–12 numbers the circuit can take (§4.2.2). Larger networks give 1,024–2,048 features, which would need more computation but cannot give the circuit more than n numbers.
4. *Frozen and pretrained.* The 87-parameter circuit cannot learn image features, and with 546 training images fine-tuning a network would overfit, so a generic pretrained descriptor is used as it is.

We did **not** run a backbone comparison, and we do not claim ResNet18 is the best choice for these images: the MedMNIST+ study evaluates several other networks (for example VGG16, AlexNet, DenseNet-121, EfficientNet-B4 and ViT-B/16), and a different backbone could change absolute scores. The comparison of interest here is quantum vs classical on *identical* features, which does not depend on which backbone produced them.

**Why the BreastMNIST images are used at 224 × 224.** MedMNIST offers every dataset at 28, 64, 128 and 224 pixels (MedMNIST+ [16]). We use the 224 version of BreastMNIST and the 28 version of PathMNIST. The reasons for BreastMNIST are:

1. *The network expects it.* ResNet18 was pretrained on 224 × 224 ImageNet images. Feeding it genuine 224 × 224 pixels, not a 28 × 28 image blown up to that size, matches what its filters were trained on. Ultrasound diagnosis also relies on fine texture and edges, which a 28-pixel image averages away.
2. *It is cheap here.* BreastMNIST has only 780 images, so the 224 version is a 30 MB file and ResNet18 features for the whole dataset take seconds. The same choice for PathMNIST (107,180 images, about 16 GB uncompressed at 224 × 224) would multiply download, storage and extraction time, so PathMNIST stays at 28 × 28.
3. *Published evidence points the same way.* Doerrich et al. [16] benchmark MedMNIST+ at all four resolutions with ImageNet-pretrained networks (three seeds, mean ± standard deviation; Supplementary Table S2). For **BreastMNIST with ResNet18**, the 224 × 224 input gives the best result of the four resolutions:

| ResNet18 on BreastMNIST [16] | 28 × 28 | 64 × 64 | 128 × 128 | 224 × 224 |
|---|---|---|---|---|
| End-to-end training: accuracy (%) | 83.97 ± 1.81 | 83.33 ± 0.52 | 85.47 ± 1.51 | **87.18 ± 0.52** |
| End-to-end training: AUC (%) | 87.61 ± 1.16 | 87.14 ± 1.77 | 87.78 ± 0.63 | **89.94 ± 0.57** |
| Linear probing (frozen encoder): AUC (%) | 64.77 ± 1.42 | 54.92 ± 1.76 | 61.72 ± 8.75 | **68.33 ± 1.75** |

The frozen-encoder row is the closest to our pipeline, where the ResNet18 is also frozen. The authors summarise that linear probing "benefits the most from higher resolution images".

4. *Our own check, official test set.* `scripts/compare_breast_resolution.py` repeats the comparison with our pipeline (frozen ResNet18 → standardise → PCA(6) → standardise → model; the official train/validation/test split; labels coded as in the main pipeline, malignant = 1; the smaller images are upsampled to 224 × 224 for the network). It takes about 4 minutes. Test set of 156 images; the VQC (CNOT ring, `default.qubit`) and the MLP are trained with 5 seeds (mean ± standard deviation), logistic regression is fitted once. The test set was not used to choose anything.

| BreastMNIST, ResNet18 features, our pipeline, 156 test images | 28 × 28 | 64 × 64 | 128 × 128 | 224 × 224 |
|---|---|---|---|---|
| Variance kept by the 6 PCA components | 33.2% | 31.6% | 31.8% | 35.1% |
| Logistic regression, all 512 features: accuracy / AUC (%) | 83.3 / 83.0 | 85.9 / 88.5 | 81.4 / 90.8 | 83.3 / 87.9 |
| Logistic regression, 6 PCA features: accuracy / AUC (%) | 72.4 / 75.6 | 80.8 / 86.2 | 82.7 / 86.3 | 77.6 / 83.9 |
| MLP, 6 features: accuracy / AUC (%) | 73.2 ± 2.8 / 77.1 ± 0.9 | 79.2 ± 2.2 / 86.4 ± 0.5 | 80.8 ± 1.9 / 87.6 ± 1.0 | 80.5 ± 2.2 / 85.9 ± 0.8 |
| VQC, CNOT ring, 6 qubits: accuracy / AUC (%) | 69.5 ± 3.6 / 71.0 ± 1.9 | 75.4 ± 2.6 / 80.3 ± 2.1 | 82.2 ± 1.4 / 86.2 ± 1.2 | 76.5 ± 2.5 / 82.1 ± 2.2 |

On the 156 test images the 28 × 28 input is the worst for every model that sees only the 6 features (the VQC loses 11.1 AUC points against 224 × 224, the MLP 8.8, logistic regression 8.3). From 64 × 64 upwards the differences are small and not ordered consistently (128 × 128 is numerically ahead of 224 × 224 for the VQC).

5. *Our own check, all 780 images.* With 156 test images a difference of 2 to 3 points is noise, so `scripts/compare_breast_resolution_crossval.py` repeats the comparison on every BreastMNIST image: train + validation + test are pooled (210 malignant, 570 normal/benign) and predicted out of fold by stratified 5-fold cross-validation, repeated three times with different fold splits (about 15 minutes). In each fold the scaler, PCA and models are fitted on the training part only, and 15% of it is kept for early stopping. Each image is therefore scored by models that never saw it, at all four resolutions, so the resolutions are compared on the same 780 images. The table gives the pooled out-of-fold AUC (%) and accuracy (%), mean ± standard deviation over the three repeats:

| Pooled out-of-fold, 780 images | 28 × 28 | 64 × 64 | 128 × 128 | 224 × 224 |
|---|---|---|---|---|
| Logistic regression, 6 features: AUC / accuracy | 78.9 ± 0.2 / 72.4 ± 0.6 | 83.1 ± 0.3 / 74.0 ± 0.7 | 83.5 ± 0.5 / 75.3 ± 1.2 | 83.8 ± 0.3 / 75.9 ± 0.3 |
| MLP, 6 features: AUC / accuracy | 78.6 ± 0.3 / 74.1 ± 1.0 | 81.9 ± 1.3 / 74.6 ± 2.1 | 83.8 ± 1.2 / 75.9 ± 1.6 | 84.5 ± 0.6 / 77.6 ± 0.9 |
| VQC, CNOT ring, 6 qubits: AUC / accuracy | 74.6 ± 0.6 / 70.4 ± 1.6 | 75.9 ± 1.4 / 71.5 ± 1.4 | 78.9 ± 1.1 / 75.2 ± 1.1 | 79.2 ± 2.1 / 74.9 ± 2.0 |

The paired bootstrap over the 780 images (2,000 resamples; AUC difference in points, 95% interval) compares the resolutions on the same images:

| AUC difference | Logistic regression | MLP | VQC |
|---|---|---|---|
| 224 vs 28 | +5.1 [+2.1, +8.2] | +6.3 [+3.2, +9.4] | +5.3 [+1.5, +9.2] |
| 224 vs 64 | +1.0 [−1.3, +3.3] | +2.2 [−0.0, +4.5] | +3.4 [−0.1, +7.1] |
| 224 vs 128 | +0.3 [−1.2, +1.8] | +0.7 [−0.9, +2.3] | +0.3 [−2.4, +3.0] |

The result is the same for all three models. Against 28 × 28, the 224 × 224 input is better by 5 to 6 AUC points and the 95% interval excludes zero. Against 128 × 128 the difference is 0.3 to 0.7 points with intervals that include zero, so the two cannot be told apart. Against 64 × 64 the difference is 1 to 3 points with intervals that touch zero, so 64 × 64 is probably a little worse but not shown to be. The VQC is the lowest of the three models at every resolution (79.2% AUC at 224 × 224, against 83.8% and 84.5%), the same order as in the main comparison (§5.1).

**What this evidence does and does not show.** (a) Our own checks (items 4 and 5) use BreastMNIST only and one backbone (ResNet18). Pooled over all 780 images they show that 28 × 28 is worse than 224 × 224 by about 5 AUC points, which is outside the noise, and that 128 × 128 and 224 × 224 are equivalent. They support the choice of 224 × 224 over 28 × 28, but not over 128 × 128; we use 224 × 224 because it is the size the network was pretrained on and the file is small (reasons 1 and 2). The pooled VQC AUC at 224 × 224 (79.2%) is lower than on the official test set (84.3%, §5.1). Two things differ: the web-app model is the best of 5 seeds chosen by validation loss, whereas the cross-validation trains one seed per fold, and the official 156 test images may be somewhat easier than the average fold. The absolute BreastMNIST numbers of this report should therefore be read with an uncertainty of several points (§7). (b) The paper's overall conclusion is more cautious: higher resolutions help "up to a certain threshold" and "do not consistently improve performance", with diminishing returns between 128 and 224 pixels, and the effect depends on the dataset. It makes no BreastMNIST-specific recommendation. (c) In the paper's BreastMNIST numbers the differences are a few points and, at 28 vs 64 pixels, not monotonic; with a test set of 156 images they are small next to the noise. (d) The paper pads the smaller images to 224 × 224 with zeros, whereas we upsample 28 × 28 PathMNIST images with bilinear interpolation, so the two are not identical setups. For PathMNIST, a 224 × 224 version would probably improve every score (§7).

#### 4.2.2 Why compress to n numbers
We use **angle encoding**: each qubit holds one number as a rotation angle. Encoding all 512 features this way would need 512 qubits. A noisy simulation of n qubits stores a 2ⁿ × 2ⁿ density matrix, so this is far beyond any simulator, and also beyond the shallow circuits that NISQ hardware can run reliably. We therefore reduce the 512 features to **n = 6** numbers, which gives 6 qubits and a 64 × 64 density matrix. The number of PCA components *is* the number of qubits. The scaling study (§5.8) varies n from 6 to 12 (14 qubits is beyond what our CPU can train). §4.2.6 discusses what this compression costs.

#### 4.2.3 Step 1: standardise the 512 features
Each feature j is shifted and scaled with the training mean μⱼ and standard deviation σⱼ:

  x̃ⱼ = (xⱼ − μⱼ) / σⱼ

PCA looks for the directions of largest variance. Without this step, the few features with large raw scales would dominate the principal components only because of their units. After standardisation every feature has equal weight in the first step.

#### 4.2.4 Step 2: PCA (512 → n)
Let X̃ be the N × 512 matrix of standardised training features. PCA computes the 512 × 512 covariance matrix and its eigen-decomposition:

  C = X̃ᵀX̃ / (N − 1),  C vₖ = λₖ vₖ,  λ₁ ≥ λ₂ ≥ … ≥ λ₅₁₂

Each eigenvector vₖ is a *principal axis*: a direction in feature space, that is, a fixed weighted mix of all 512 ResNet features. Its eigenvalue λₖ is the variance of the training data along that axis. We keep the n axes with the largest variance, W = [v₁ … vₙ] (512 × n), and project each image onto them:

  p = Wᵀ x̃ ∈ ℝⁿ,  pₖ = vₖᵀx̃

This step is linear, and its axes are fixed after training. The n scores are uncorrelated over the training set, so each qubit receives information that does not repeat another qubit's. Table 4.1 lists how much of the total variance each of the first six components retains.

**Table 4.1: Variance of the standardised ResNet18 features retained by each principal component (training split, 6-qubit models).**

| Component → qubit | PC1 → q0 | PC2 → q1 | PC3 → q2 | PC4 → q3 | PC5 → q4 | PC6 → q5 | **Total** |
|---|---|---|---|---|---|---|---|
| BreastMNIST | 12.1% | 7.6% | 4.9% | 4.4% | 3.2% | 2.9% | **35.1%** |
| PathMNIST (full training set) | 18.3% | 6.7% | 4.5% | 4.0% | 3.2% | 2.5% | **39.3%** |
| Std. dev. of pₖ (Breast) | 7.88 | 6.22 | 5.02 | 4.74 | 4.03 | 3.85 | |

The assignment is fixed: component k goes to qubit k − 1. PC1, the direction of largest variance, goes to qubit 0, which is the qubit measured in the binary task. Because of the CNOT ring, every qubit can still influence the measured qubit (§5.10).

#### 4.2.5 Step 3: standardise the components, then convert them to angles
The scores have very different spreads (last row of Table 4.1): PC1 varies about twice as much as PC6. A second StandardScaler divides each score by its training standard deviation:

  zₖ = pₖ / √λₖ

PCA scores already have zero mean, so only the scale changes. This is the same as *PCA whitening*: each zₖ has mean 0 and variance 1.

Each zₖ then becomes a rotation angle and is applied with an RY gate to qubit k − 1, which starts in |0⟩:

  θₖ = (π/2), tanh(zₖ) ∈ (−π/2, π/2)

  RY(θ)|0⟩ = cos(θ/2)|0⟩ + sin(θ/2)|1⟩,  Bloch vector (sin θ, 0, cos θ)

The n encoded qubits form the product state |ψ_enc⟩ = ⊗ₖ RY(θₖ)|0⟩. They are not entangled yet. Entanglement comes only from the trainable layers.

Why the mapping has this form:

- **An average image sits at the north pole.** The value z = 0 means "average along this axis". It gives θ = 0 and the state |0⟩. Large positive or negative values tilt the qubit towards +X or −X on the equator.
- **The angle range is limited to (−π/2, π/2).** RY(+π)|0⟩ and RY(−π)|0⟩ are the same physical state, |1⟩. A wider range such as (−π, π) would map a strongly positive and a strongly negative feature to the same quantum state. With half the range, distinct values always give distinct states, and outliers cannot wrap around the Bloch sphere.
- **tanh keeps outliers bounded and smooth.** It maps any real number into (−1, 1). Unlike clipping, it stays differentiable and keeps the ordering of values.
- **The second scaler is required by tanh.** tanh is close to linear only for roughly |z| ≲ 1.5, and it saturates beyond about 2. If the raw scores pₖ (standard deviation 4 to 10) were passed to tanh, **65%** of all test values (82% on PC1) would land at |tanh| > 0.96. That is an angle beyond ±82.6°, so most images would look the same to the circuit. After whitening, only **4%** (Breast) and **7%** (Path) of values have |z| > 2.

**Note on signs.** Right after encoding, P(measure 1) = sin²(θ/2) and ⟨Z⟩ = cos θ are both even functions of θ, so a Z measurement alone cannot tell +z from −z. The sign is stored in the X component of the Bloch vector, ⟨X⟩ = sin θ. The trainable RY/RZ rotations that follow can rotate this X component into Z, so the trained circuit can use the sign of every feature.

**Worked example (BreastMNIST test image #0, true label malignant).** The table shows the image's values at each stage, all computed with the trained pipeline:

| Qubit | q0 | q1 | q2 | q3 | q4 | q5 |
|---|---|---|---|---|---|---|
| PCA score pₖ | 1.48 | −5.45 | −5.24 | 3.12 | 0.00 | 3.18 |
| Whitened zₖ | 0.19 | −0.88 | −1.04 | 0.66 | 0.00 | 0.83 |
| Angle θₖ | 16.7° | −63.4° | −70.1° | 52.0° | 0.1° | 61.0° |
| P(1) = sin²(θ/2) | 0.02 | 0.28 | 0.33 | 0.19 | 0.00 | 0.26 |
| ⟨Z⟩ = cos θ | 0.96 | 0.45 | 0.34 | 0.62 | 1.00 | 0.49 |

Qubit 4 receives an almost exactly average value (z ≈ 0), so it stays at |0⟩. Qubits 1 and 2 receive large negative values and tilt far towards −X. These six angles are the only information about the image that the quantum circuit ever sees.

#### 4.2.6 What the compression costs
Six components keep **35.1%** (BreastMNIST) and **39.3%** (PathMNIST) of the variance of the standardised ResNet18 features. The rest is discarded before the circuit sees the data. The classical baselines receive exactly the same numbers zₖ, so the quantum-versus-classical comparison is fair. All models, however, are limited by this bottleneck. On PathMNIST, logistic regression on all 512 features reaches 84.5% accuracy, against 68.3% on the 6 PCA features (§5.4). In the scaling study, each qubit count n uses PCA with n components. Going from 6 to 12 qubits raises the retained variance from 35.1% to 46.9% (BreastMNIST) and from 39.3% to 49.7% (PathMNIST).

PCA is unsupervised: it keeps the directions of largest variance, which are not necessarily the directions that best separate the classes. Two alternative mappings were explored in the Phase 2 notebook but are not part of the final comparison. *Amplitude encoding* stores 64 PCA components as the 2⁶ = 64 amplitudes of a 6-qubit state. *Re-uploading* encodes the same angles again before every layer.

### 4.3 Quantum classifier
For n features z₀ … z_{n−1}, the circuit (`VQC` in `qcancer/quantum_circuits.py`, a PennyLane `QNode` inside a PyTorch module) is:

1. **Angle encoding:** `qml.RY(θᵢ)` on qubit i, with θᵢ = (π/2)*tanh(zᵢ) (§4.2.5).
2. **L = 2 variational layers.** Each layer applies `qml.RY(w_{l,i,0})` then `qml.RZ(w_{l,i,1})` to every qubit i, followed by an entangling ring: CNOT(0→1), CNOT(1→2), …, CNOT(n−1→0), or the same ring with `qml.CZ` gates.
3. **Measurement and readout:**
   - *Binary:* measure ⟨Z₀⟩ on qubit 0 (`qml.expval(qml.PauliZ(0))`); p(malignant) = σ(a*⟨Z₀⟩ + b), with a trainable scale a and bias b.
   - *9-class:* measure ⟨Z₀⟩ … ⟨Z_{n−1}⟩ on all qubits, then a linear layer (n → 9) and softmax, as in the original hybrid transfer-learning work [3].

The parameter count is 2Ln + 2 for the binary case and 2Ln + 9n + 9 for the 9-class case. With n = 6 this gives **26** and **87** parameters. The initial values of all parameters are listed in §4.7.

```
q0: ─RY(θ0)─RY─RZ─●───────────X─RY─RZ─●───────────X─[M]
q1: ─RY(θ1)─RY─RZ─X─●─────────┼─RY─RZ─X─●─────────┼─
q2: ─RY(θ2)─RY─RZ───X─●───────┼─RY─RZ───X─●───────┼─
q3: ─RY(θ3)─RY─RZ─────X─●─────┼─RY─RZ─────X─●─────┼─
q4: ─RY(θ4)─RY─RZ───────X─●───┼─RY─RZ───────X─●───┼─
q5: ─RY(θ5)─RY─RZ─────────X───●─RY─RZ─────────X───●─
     encode   layer 1                layer 2
```

The CNOT ring is the main model of the web app. The CZ ring is evaluated alongside it in the notebook and the scaling study, because it keeps the measured observable local (§5.10).

### 4.4 Simulation with PennyLane
Every circuit is built, trained and run with **PennyLane 0.45** [10] through its PyTorch interface, so gradients of the circuit parameters flow into the same PyTorch optimiser as the classical readout. Large noisy circuits run on **Qiskit Aer** through the `pennylane-qiskit` plugin. The code picks the device from the number of qubits and whether noise is present (`qcancer/quantum_circuits.py`):

| Circuit | PennyLane device | Gradients | Why |
|---|---|---|---|
| no noise, n ≤ 8 | `default.qubit` | backpropagation, batched over images | fastest for small circuits |
| no noise, n ≥ 10 | `lightning.qubit` (C++) | adjoint differentiation | statevector of 2ⁿ amplitudes; much faster at 10–12 qubits |
| noise, n ≤ 8 | `default.mixed` + `qml.add_noise` | backpropagation | exact density matrix (4ⁿ entries), so circuits can be **trained** under noise |
| noise, n ≥ 10 | `qiskit.aer` (pennylane-qiskit) | none (evaluation only) | a 4ⁿ density matrix is too large; Aer samples one noisy trajectory per shot, as a real device does |

**Checks.** The PennyLane model reproduces the project's earlier hand-written simulator to within 10⁻⁵ on every trained model of that earlier run (6–14 qubits, both rings, both datasets, with and without noise), so the switch changed no result. The notebook (§2) also runs the same noisy circuit on PennyLane's `default.mixed` and on Qiskit Aer and confirms they agree up to shot noise. For the CZ ring, Qiskit's transpiler optimisation is switched off (`optimization_level=0`); otherwise it merges and moves gates and changes how many noisy gates run.

**Measurements.** Ideal devices return `qml.expval(qml.PauliZ(q))`. On noisy devices the circuit returns `qml.probs(wires=q)` per measured qubit and ⟨Z⟩ = P(0) − P(1); this gives the same values about 9× faster on `default.mixed`.

**Circuit Lab** (`qcancer/circuit_lab_simulator.py`, 1–12 qubits, web app only): the circuit chosen on the Classify page, built from the same reusable blocks as the trained model, runs once with a `qml.Snapshot` after every column of gates, on `default.qubit` without gate noise and on `default.mixed` with gate noise up to 8 qubits. At 10–12 qubits with gate noise the steps are shown noise-free and the shots are sampled with noise on `qiskit.aer`. Each qubit's Bloch vector, its entanglement entropy, the pairwise mutual information and the register purity come from PennyLane's quantum-information functions (`qml.math.reduce_statevector` / `reduce_dm`, `vn_entropy`, `mutual_info`, `purity`); measurement shots come from `qml.sample`.

**Parallel runs.** PennyLane simulates on the CPU, and one noisy circuit barely uses more than one core. Independent trainings (seeds, noise levels, qubit counts) and evaluations therefore run side by side in worker processes, one CPU thread each (`train_many` / `run_parallel` in `qcancer/core.py`; the number of workers adapts to the free memory). Noisy circuits are evaluated in chunks (256 images at 6 qubits, 16 at 8) so that the 4ⁿ density matrices fit in memory.

### 4.5 Noise model
The noise model is a PennyLane `qml.NoiseModel` attached to the device with `qml.add_noise`, so the circuit code itself stays noise-free:

- **Two-qubit gate error p:** a `qml.DepolarizingChannel(p)` on both qubits after every CNOT or CZ. This is the quantity reported as "gate error".
- **One-qubit gate error p₁:** a `qml.DepolarizingChannel(p₁)` after every one-qubit gate, including the encoding gates. The default is p₁ = p/10, a typical hardware ratio.
- **Readout error r:** a `qml.BitFlip(r)` on each measured qubit just before measurement (local runs and device profiles only).
- **Shots N:** the device samples N measurement outcomes (`qml.set_shots`), and each ⟨Z⟩ is estimated from them.

For Qiskit Aer the same model is built as a Qiskit noise model. Qiskit's depolarizing parameter is defined differently, so it is set to 4p/3 to match PennyLane's p.

The **device profiles** (`qcancer/device_noise_profiles.py`) use approximate, rounded public median error rates:

| Profile | Type | 2-qubit | 1-qubit | Readout |
|---|---|---|---|---|
| Quantinuum H2 | trapped ion | 0.12% | 0.003% | 0.15% |
| IBM Heron | superconducting | 0.30% | 0.025% | 1.2% |
| Google Willow | superconducting | 0.33% | 0.035% | 0.77% |
| IonQ Aria | trapped ion | 0.60% | 0.05% | 0.5% |
| IBM Eagle | superconducting | 0.80% | 0.03% | 1.5% |
| Early NISQ (~2019) | superconducting | 2.0% | 0.2% | 4.0% |

These profiles configure the simulator only. No hardware was used. They omit idle decoherence (T1/T2), crosstalk and the SWAP gates needed when the ring does not match the chip's connectivity, so they are optimistic.

### 4.6 Classical baselines
All baselines receive the same n features z:

- **Majority class:** always predicts the most common class (a floor).
- **Logistic regression:** a linear reference. It is class-balanced for BreastMNIST and has (n + 1) parameters per output.
- **Size-matched MLP** (`MLP` in `qcancer/core.py`): one hidden ReLU layer whose width h is chosen so that its parameter count, n*h + h + h*k + k for k outputs, is as close as possible to the VQC's. At 6 qubits this gives **6-3-1** (25 parameters, against 26) for BreastMNIST and **6-5-9** (89, against 87) for PathMNIST.
- **Logistic regression on all 512 features** (PathMNIST only, 4,617 parameters). It is not a fair competitor. It measures how much accuracy is available *before* the compression to 6 numbers.

### 4.7 Training configuration (hyper-parameters, weights and biases)
Every model, quantum and classical, is trained by the same loop (`train_model` in `qcancer/core.py`). All settings below were fixed before any test-set score was examined (§4.7.6), and none was tuned on the test set.

#### 4.7.1 Hyper-parameters at a glance

| Setting | Value | Why |
|---|---|---|
| Optimiser | **Adam** (PyTorch), default β₁ = 0.9, β₂ = 0.999 | adapts the step size per parameter; standard for hybrid models |
| Learning rate, quantum circuits | **0.05**, constant | circuit weights are rotation angles in radians; small steps barely change the state |
| Learning rate, classical MLPs | **0.01**, constant | typical for small networks |
| Maximum epochs | **60** (BreastMNIST), **30** (PathMNIST), **15** (PathMNIST noise-aware) | upper limit only; early stopping usually ends training sooner |
| Early stopping | stop after **10** epochs without a validation-loss improvement of more than 10⁻⁴; restore the best epoch's weights | prevents over-fitting and wasted computation |
| Batch size | **32** (BreastMNIST; PathMNIST noise-aware), **128** (PathMNIST notebook and 6–12 qubit models), **512** (PathMNIST 6-qubit app model) | larger batches for the large dataset; small batches where noisy simulation must keep every density matrix in memory |
| Loss, 2 classes | binary cross-entropy with **class weight** pos_weight = (# benign) / (# malignant) | malignant cases are rarer; without the weight a model can score well by always answering "benign" |
| Loss, 9 classes | cross-entropy | standard multi-class loss |
| Seeds | several per model; the model with the **lowest validation loss** is kept (§4.7.4) | separates real differences from lucky initialisations |

#### 4.7.2 Initial weights and biases

| Parameter | Shape (n qubits) | Initial value | Trained? |
|---|---|---|---|
| Circuit weights w (RY and RZ angles) | 2 layers × n × 2 | uniform random in (−π, π) | yes |
| Binary readout scale a | 1 | **2.0** | yes |
| Binary readout bias b | 1 | **0.0** | yes |
| 9-class readout layer (n → 9) | 9 × n weights + 9 biases | PyTorch default (uniform in ±1/√n) | yes |
| MLP weights and biases | per layer | PyTorch default (uniform in ±1/√fan-in) | yes |
| Encoding angles θ = (π/2)*tanh(z) | n | computed from the image, not trained | no |

The scale a lets the model turn ⟨Z₀⟩, which lies between −1 and +1, into a confident probability: with a = 2 the output spans σ(−2) = 0.12 to σ(2) = 0.88 at the start, and training can widen it.

#### 4.7.3 Training data

| Dataset | Training | Validation | Test |
|---|---|---|---|
| BreastMNIST | **546** (all) | 78 (all) | 156 (all) |
| PathMNIST | **89,996** (all) | 10,004 (all) | 7,180 (all) |

Every model is trained on the full training split. The only exception is deliberate: the data-size experiment (§5.3) trains on stratified subsets of 20, 50, 100, 200 and 546 BreastMNIST images to measure how performance depends on the amount of data. Some *evaluations* under noise use a fixed stratified subset of the test set, because exact noisy simulation costs about 20–30 ms per image per run; their sizes are given in §4.8.

#### 4.7.4 Seeds and model selection

| Run | BreastMNIST | PathMNIST |
|---|---|---|
| Notebook, model comparison (§5.1, §5.4) | 10 seeds, all reported | 3 seeds, all reported |
| Notebook, noise and data size (§5.2, §5.3) | 3 seeds | — |
| 6–12 qubit study (§5.8) | 3 seeds per qubit count | 1 seed per qubit count |
| Web-app models (`scripts/train_main_6qubit_models.py`) | 5 seeds (ideal), 2 seeds (noise-aware); best kept | 1 seed |

A seed fixes the random initial weights and the order of the training batches. Where several seeds are trained and one model is kept, the choice uses only the validation loss. The test set is used once, for the final scores.

#### 4.7.5 Noise-aware training
Noise-aware models use the same settings, but the circuit runs on PennyLane's noisy simulator (`default.mixed`) during training, at a fixed gate error. The circuit weights and the readout then learn the reduced scale of noisy ⟨Z⟩ values. The notebook trains at p ∈ {1, 2, 5, 10}% for BreastMNIST. `scripts/train_main_6qubit_models.py` trains at p ∈ {0.5, 1, 2, 5}% (BreastMNIST) and {1, 2, 5}% (PathMNIST, all 89,996 images). At evaluation, the model trained at the level closest to the test noise is used. Noisy training uses exact expectation values, not shot-based gradient estimates.

**Data size × noise** (notebook): BreastMNIST circuits are trained on stratified subsets of 20, 50, 100, 200 and 546 images. They are trained **and** tested at gate error 0%, 2% or 5%, with 1,000 shots at test time. The scaler and PCA are re-fitted on each subset, so a model trained on 20 images has seen only those 20.

#### 4.7.6 Locked configuration
Every setting above is fixed in the notebook's configuration cell and saved to `results/locked_config.csv`, and in the training scripts' defaults. They were chosen during the project's earlier exploratory phases (learning rate, depth, entangler and encoding were compared there on validation data) and then frozen for the final experiments.

### 4.8 Evaluation
- **BreastMNIST:** accuracy, balanced accuracy, sensitivity (recall on malignant), specificity, F1, ROC-AUC. The decision threshold is 0.5.
- **PathMNIST:** accuracy, balanced accuracy, macro-F1, macro one-vs-rest AUC.
- **Uncertainty (notebook, BreastMNIST):** 2,000 bootstrap resamples of the test set, each scored with a randomly chosen training seed. The 95% interval therefore covers both "a different test sample" and "a different training run". Two models are called *distinguishable* when the interval of their AUC difference excludes zero.
- **Noise study (`scripts/train_main_6qubit_models.py`):** gate error ∈ {0, 0.1, 0.2, 0.5, 1, 2, 5, 10}% × shots ∈ {100, 1,000, 10,000, exact}. Finite-shot results are averaged over 3 sampling seeds. Each device profile is evaluated at 1,000 shots and exact, for the trained-ideal model and for the nearest noise-aware model. All 156 BreastMNIST test images; a stratified subset of 300 PathMNIST test images.
- **PathMNIST under noise (notebook Part B):** a stratified subset of 2,000 test images.
- **Scaling noise (Part C):** trained-ideal circuits at p ∈ {0, 0.5, 1, 2}%, 200 shots, 6–12 qubits, on all 156 breast test images and a stratified subset of 1,000 PathMNIST test images. At p = 0 the only noise is shot noise, which is the fair reference for the noisy rows.
- **Error mitigation (§5.12):** all 156 BreastMNIST test images; a stratified subset of 200 PathMNIST test images.

### 4.9 Input check (out-of-distribution images)
A classifier always answers with one of its classes, even for a photo of a dog. Before the web app predicts, it checks whether an image resembles the dataset (`qcancer/ood.py`, fitted by `scripts/fit_ood_detector.py`):

- **Image features:** the Mahalanobis distance of the 512 ResNet18 features from the training images (Ledoit-Wolf covariance). The threshold is the 99.5th percentile of the validation images' distances.
- **Colour (PathMNIST):** the distance of simple colour statistics from the H&E-stained training patches. It rejects on its own only when the colours are far off (more than 2× its threshold), because stain colours vary between hospitals.
- **Greyscale (BreastMNIST):** ultrasound images have no colour, so a clearly coloured upload is rejected.

A rejected image gets no prediction; the app explains why and offers "show anyway", marked as unreliable.

| Input | BreastMNIST check rejects | PathMNIST check rejects |
|---|---|---|
| Real test images (should pass) | 0.6% | 2.4% |
| The other dataset's images | 100% | 100% |
| 20 natural photos (cat, people, objects, textures, retina, stained slide, …) | 100% | 100% |
| Icons and logos | 100% | 100% |
| Synthetic images (noise, colours, patterns) | 100% | 93% |

Without the check, the breast model labelled a cat photo "malignant" (52%) and a coffee photo "normal/benign" (75%). The check lowers the risk of confident answers on unrelated images; it is not a guarantee.

### 4.10 Implementation
Python 3.12, PyTorch 2.6.0, torchvision 0.21.0, **PennyLane 0.45.1** (with `pennylane-lightning` 0.45.0), **pennylane-qiskit 0.45.1**, **Qiskit 2.6.2** and **Qiskit Aer 0.17.2**, scikit-learn 1.9.1, MedMNIST 3.0.2, FastAPI and Uvicorn (web app), with uv for environment management. Hardware: one NVIDIA GTX 1650 (4 GB) for ResNet18 feature extraction; all quantum circuits are simulated on the CPU (8 cores, 16 threads). `scripts/reproduce_all.sh` runs every step in order.

---

## 5. Results

### 5.1 BreastMNIST: quantum vs classical

**Multi-seed comparison** (notebook, 6 features, 10 seeds, mean ± std; 95% bootstrap intervals over test images and seeds):

| Model | Params | Accuracy | Bal. acc. | Sensitivity | Specificity | AUC | AUC 95% interval | AUC diff. vs Tiny MLP |
|---|---|---|---|---|---|---|---|---|
| Majority class | 0 | 0.731 | 0.500 | 0.000 | 1.000 | 0.500 | — | — |
| Logistic regression | 7 | 0.776 | 0.786 | **0.810** | 0.763 | 0.839 | [0.756, 0.912] | −0.019 [−0.063, +0.010] |
| **Tiny MLP** | 25 | **0.804 ± 0.019** | **0.796 ± 0.012** | 0.779 ± 0.025 | **0.813 ± 0.030** | **0.859 ± 0.008** | [0.783, 0.922] | — |
| VQC, CNOT ring | 26 | 0.768 ± 0.023 | 0.749 ± 0.018 | 0.707 ± 0.028 | 0.790 ± 0.032 | 0.824 ± 0.016 | [0.738, 0.901] | −0.033 [−0.104, +0.033] (not distinguishable) |
| VQC, CZ ring | 26 | 0.637 ± 0.066 | 0.640 ± 0.036 | 0.648 ± 0.057 | 0.632 ± 0.104 | 0.683 ± 0.033 | [0.562, 0.798] | −0.174 [−0.287, −0.075] (**worse**) |

![Figure 1](../results/figures/figure1_model_comparison.png)
*Figure 1: BreastMNIST model comparison (test AUC with 95% intervals).*

**Web-app models** (`scripts/train_main_6qubit_models.py`, best of 5 seeds by validation loss, exact expectation values):

| Model | Params | Accuracy | Bal. acc. | Sensitivity | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|---|
| Tiny MLP (classical) | 25 | **0.821** | **0.802** | **0.762** | **0.842** | **0.696** | **0.868** |
| VQC, CNOT ring | 26 | 0.756 | 0.736 | 0.690 | 0.781 | 0.604 | 0.843 |

The CNOT-ring VQC clearly learns the task: an AUC of 0.82–0.84 is far above chance (0.5). The classical models are ahead, but with 156 test images the gap to the Tiny MLP is **not statistically distinguishable**. The 95% sampling uncertainty of an accuracy near 75% on 156 images is about ±7 points. The CZ-ring circuit is clearly worse. With a single measured qubit it can only use three of the six features (§5.10).

### 5.2 BreastMNIST under noise

**Notebook (CNOT ring, 3 seeds, test AUC / balanced accuracy):**

| Gate error | 0 | 0.5% | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|---|
| Trained ideal, exact — AUC | 0.813 | 0.813 | 0.813 | 0.812 | 0.812 | 0.811 |
| Trained ideal, 1,000 shots — AUC | 0.814 | 0.814 | 0.811 | 0.808 | 0.775 | 0.629 |
| Trained with noise, 1,000 shots — AUC | — | — | 0.815 | 0.815 | 0.794 | 0.720 |
| Trained ideal, 1,000 shots — bal. acc. | 0.727 | 0.737 | 0.741 | 0.748 | 0.632 | 0.505 |
| Trained with noise, 1,000 shots — bal. acc. | — | — | 0.746 | 0.754 | 0.749 | 0.684 |

![Figure 2](../results/figures/figure2_noise.png)
*Figure 2: BreastMNIST accuracy under gate noise, trained ideal vs trained with noise.*

**Web-app model, accuracy over gate error × shots** (`scripts/train_main_6qubit_models.py`, trained ideal; finite shots averaged over 3 sampling seeds):

| Gate error \ shots | 100 | 1,000 | 10,000 | exact |
|---|---|---|---|---|
| 0 | 0.722 | 0.761 | 0.759 | 0.756 |
| 0.1% | 0.724 | 0.761 | 0.759 | 0.763 |
| 0.2% | 0.722 | 0.763 | 0.761 | 0.763 |
| 0.5% | 0.718 | 0.769 | 0.765 | 0.769 |
| 1% | 0.718 | 0.780 | 0.774 | 0.763 |
| 2% | 0.716 | 0.786 | 0.791 | 0.795 |
| 5% | 0.686 | 0.780 | 0.793 | 0.795 |
| 10% | 0.645 | 0.731 | 0.731 | 0.731 |

The matching AUC at 1,000 shots is 0.838 (no gate error), 0.837 (0.5%), 0.835 (1%), 0.832 (2%), 0.799 (5%) and 0.655 (10%). Source: `artifacts/main_6qubit_models.pkl` (`breast.study.grid`).

The binary task is very robust. With exact expectation values the AUC barely moves even at 10% gate error (0.813 → 0.811). With a single measured qubit, depolarizing noise mostly *rescales* ⟨Z₀⟩ towards 0, and a rescaling preserves the ranking of patients. What hurts is the combination of a shrunken signal **and** shot noise: the smaller ⟨Z₀⟩ becomes, the more the 1/√N sampling error dominates. AUC at 1,000 shots therefore falls to about 0.63 at 10%. The small accuracy *increase* at 2–5% comes from borderline images crossing the 0.5 threshold as the output shrinks. It is not a real improvement, because the threshold-free AUC falls. With 156 test images, one image equals 0.64 points. Training with noise recovers part of the loss at high noise (AUC 0.720 vs 0.629 at 10%; balanced accuracy 0.684 vs 0.505).

### 5.3 BreastMNIST: scarce data × noise

Test AUC (notebook; trained and tested at the given gate error, 1,000 test shots; mean over 3 seeds):

| Training images | 20 | 50 | 100 | 200 | 546 |
|---|---|---|---|---|---|
| Tiny MLP (classical) | **0.745** | **0.815** | **0.810** | **0.846** | **0.857** |
| VQC, gate error 0% | 0.715 | 0.754 | 0.730 | 0.766 | 0.814 |
| VQC, gate error 2% | 0.692 | 0.747 | 0.725 | 0.785 | 0.815 |
| VQC, gate error 5% | 0.680 | 0.737 | 0.704 | 0.779 | 0.794 |

![Figure 3](../results/figures/figure3_size_x_noise.png)
*Figure 3: BreastMNIST test AUC and balanced accuracy vs training-set size at three noise levels.*

With very little data (20 images) the seed-to-seed standard deviation of the VQC (about 0.10) is larger than the differences between the models. The MLP is ahead at every size, clearly so from 50 images on. The quantum curves at 0%, 2% and 5% gate error stay within each other's uncertainty at every size (the largest gap is 3.5 AUC points, at 20 images, against a standard deviation of about 0.1), so we see **no evidence that noise hurts more when data is scarce**. Theory shows that quantum models with few parameters can generalise from few training examples [15], but here the VQC does not gain a small-data advantage over the equally small MLP.

### 5.4 PathMNIST (9 classes): quantum vs classical

**Notebook** (full 89,996-image training set, full 7,180-image test set; 3 seeds for the MLP and VQCs, mean ± std):

| Model | Params | Accuracy | Bal. acc. | Macro-F1 | Macro-AUC | Train time / run |
|---|---|---|---|---|---|---|
| Logistic regression | 63 | **0.683** | **0.627** | **0.613** | **0.936** | < 1 s |
| MLP (6-5-9) | 89 | 0.664 ± 0.020 | 0.605 ± 0.016 | 0.594 ± 0.023 | 0.928 ± 0.006 | 40 s |
| VQC, CNOT ring | 87 | 0.605 ± 0.014 | 0.538 ± 0.023 | 0.513 ± 0.023 | 0.892 ± 0.015 | 33 min |
| VQC, CZ ring | 87 | 0.647 ± 0.007 | 0.592 ± 0.004 | 0.580 ± 0.005 | 0.921 ± 0.001 | 25 min |
| *LogReg on all 512 features* | 4,617 | *0.845* | *0.786* | *0.784* | *0.976* | 7 min |

![Figure 4](../results/figures/figure4_pathmnist.png)
*Figure 4: PathMNIST nine-class results.*

*Training times were measured while several jobs shared one 8-core CPU, so only their ratios are meaningful.*

**Web-app models** (`scripts/train_main_6qubit_models.py`, full 89,996-image training set, one seed, exact; the final retraining reproduced these values exactly because the seeds are fixed):

| Model | Params | Accuracy | Bal. acc. | Macro-F1 | Macro-AUC |
|---|---|---|---|---|---|
| MLP (classical) | 89 | **0.672** | **0.615** | **0.605** | **0.933** |
| VQC, CNOT ring | 87 | 0.638 | 0.584 | 0.559 | 0.912 |

Both VQCs learn the 9-class task, at about 5–6 times chance accuracy (11.1%). On this task the **CZ ring is better and more stable** than the CNOT ring (64.7% vs 60.5%, std 0.007 vs 0.014), and it is within one standard deviation of the size-matched MLP (66.4 ± 2.0%). Every outcome is measured here, so the CZ ring's local outputs together still cover all features (§5.10). On 7,180 test images the sampling uncertainty is about ±1.1 points, so the 5.9-point gap between the MLP and the CNOT VQC is real, while the 1.7-point gap to the CZ VQC is not clearly. The largest loss of all, however, is the compression itself: **16.2 accuracy points** separate logistic regression on 512 features from the same model on 6 features.

### 5.5 PathMNIST under noise

**Notebook** (full-data models, trained ideal, 3 seeds, 2,000-image stratified test subset; test accuracy, macro-AUC in brackets):

| Gate error | 0 | 0.5% | 1% | 2% | 5% | 10% |
|---|---|---|---|---|---|---|
| CNOT ring, exact | 0.606 (0.895) | 0.600 | 0.590 | 0.575 (0.890) | 0.478 (0.858) | 0.291 (0.786) |
| CNOT ring, 1,000 shots | 0.564 (0.880) | 0.561 | 0.542 | 0.514 (0.861) | 0.393 (0.799) | 0.249 (0.679) |
| CZ ring, exact | 0.645 (0.921) | 0.646 | 0.648 | 0.640 (0.921) | 0.585 (0.916) | 0.480 (0.908) |
| CZ ring, 1,000 shots | 0.644 (0.920) | 0.646 | 0.645 | 0.639 (0.920) | 0.586 (0.916) | 0.477 (0.906) |

![Figure 5](../results/figures/figure5_pathmnist_noise.png)
*Figure 5: PathMNIST accuracy under gate noise for the CNOT and CZ rings.*

**Web-app model (full data, CNOT ring, trained ideal), accuracy over gate error × shots** (300-image stratified test subset, finite-shot values averaged over 3 sampling seeds):

| Gate error \ shots | 100 | 1,000 | 10,000 | exact |
|---|---|---|---|---|
| 0 | 0.628 | 0.677 | 0.690 | 0.690 |
| 0.1% | 0.621 | 0.682 | 0.682 | 0.680 |
| 0.2% | 0.626 | 0.670 | 0.669 | 0.673 |
| 0.5% | 0.603 | 0.650 | 0.664 | 0.670 |
| 1% | 0.567 | 0.622 | 0.644 | 0.640 |
| 2% | 0.502 | 0.590 | 0.600 | 0.597 |
| 5% | 0.372 | 0.437 | 0.449 | 0.447 |
| 10% | 0.236 | 0.232 | 0.224 | 0.223 |

On 300 images the sampling uncertainty is about ±2.7 points, and this subset happens to be 5.2 points easier than the full test set (0.690 exact at no noise, against 0.638 in §5.4). Compare the numbers within this table, not with §5.4.

Three effects are visible:

- **Gate noise** shrinks every ⟨Z⟩ towards zero. For the CNOT ring, accuracy degrades slowly up to about 0.5% gate error, then quickly, and collapses to about 22% at 10%. Unlike the binary task, a 9-class decision compares six values through a fixed linear layer. Shrinking them by different amounts changes *which* class wins, so even AUC falls (0.922 → 0.692 exact on this subset).
- **Shot noise** matters mostly at low shot counts. 1,000 shots come within 1.3 points of the exact value, while 100 shots lose 6.2 points.
- **The CZ ring is almost immune** up to 2% gate error (0.645 → 0.640 in the notebook, within seed noise) and keeps 0.908 macro-AUC even at 10%.

### 5.6 Noise-aware training (PathMNIST, full data, 1,000 shots)

| Test gate error | Trained ideal | Noise-aware (trained at closest level) | Gain |
|---|---|---|---|
| 1% | 0.622 | 0.647 (trained at 1%) | +2.4 |
| 2% | 0.590 | 0.647 (trained at 2%) | +5.7 |
| 5% | 0.437 | 0.629 (trained at 5%) | **+19.2** |
| 10% | 0.232 | 0.397 (trained at 5%) | +16.4 |

*(300-image stratified test subset, 15 training epochs for each noise-aware model.)*

Training under noise lets the readout layer learn the reduced scale of the noisy ⟨Z⟩ values, and lets the circuit favour parameter regions that are less sensitive to noise. At 5% gate error this recovers most of the ideal accuracy (62.9% vs 67.7%).

The noise-aware models are **specialised**. The model trained at 5% reaches only 51.0% accuracy when run *without* noise, because its readout expects shrunken values. This is why the app and the study pick the model trained at the level closest to the target noise. A deployed system would need a reasonable estimate of the device's error rate.

On BreastMNIST (1,000 shots, model trained at the closest level), noise-aware training did **not** help: accuracy was +1.1 points at 0.5% gate error but −5.3 at 1%, −1.5 at 2%, −1.5 at 5% and −2.4 at 10% against the trained-ideal model, and AUC was lower at every level (for example 0.810 vs 0.835 at 1%). With 156 test images one image is 0.64 points, so these differences are mostly within the uncertainty of the small test set. This is consistent with §5.2: noise there mostly rescales the single output, which the trained-ideal model already tolerates.

### 5.7 Device-like noise profiles (1,000 shots)

**PathMNIST** (full-data models, 300-image test subset)

| Profile | Accuracy | Δ vs ideal | Macro-AUC | Noise-aware acc. (trained at) |
|---|---|---|---|---|
| Ideal simulator | 0.677 | — | 0.921 | — |
| Quantinuum H2 | 0.674 | −0.2 | 0.920 | 0.662 (1%) |
| IBM Heron | 0.663 | −1.3 | 0.920 | 0.658 (1%) |
| Google Willow | 0.662 | −1.4 | 0.920 | 0.656 (1%) |
| IonQ Aria | 0.646 | −3.1 | 0.919 | 0.651 (1%) |
| IBM Eagle | 0.634 | −4.2 | 0.919 | 0.651 (1%) |
| Early NISQ (~2019) | **0.576** | **−10.1** | 0.904 | **0.641** (2%) |

**BreastMNIST**

| Profile | Accuracy | AUC | Noise-aware acc. (trained at) |
|---|---|---|---|
| Ideal simulator | 0.761 | 0.838 | — |
| Quantinuum H2 | 0.763 | 0.838 | 0.771 (0.5%) |
| IBM Heron | 0.767 | 0.836 | 0.780 (0.5%) |
| Google Willow | 0.767 | 0.836 | 0.780 (0.5%) |
| IonQ Aria | 0.778 | 0.836 | 0.784 (0.5%) |
| IBM Eagle | 0.780 | 0.836 | 0.724 (1%) |
| Early NISQ (~2019) | 0.782 | 0.830 | 0.774 (2%) |

On PathMNIST, accuracy follows device quality: the higher the two-qubit and readout errors, the lower the accuracy. On the three best profiles (Quantinuum H2, IBM Heron, Google Willow) the trained-ideal model loses only 0.2–1.4 points, and the noise-aware model is 0.6–1.2 points lower still, which is within the ±2.7-point sampling uncertainty of the 300-image subset. Noise-aware training pays off on the noisier profiles: +0.6 points on IonQ Aria, +1.7 on IBM Eagle and +6.6 on the early-NISQ chip, where it recovers 6.6 of the 10.1 lost points (64.1% against the ideal simulator's 67.7%). On BreastMNIST, all device differences are within the uncertainty of the test set (the accuracy rises slightly with noise for the threshold reason explained in §5.2). The threshold-free AUC falls only from 0.838 to 0.830 on the early-NISQ profile.

### 5.8 More qubits: scaling from 6 to 12

With angle encoding, n qubits take n PCA features. More qubits therefore let the circuit see more of the image, and also make the circuit larger, slower to simulate and more exposed to noise. Everything was retrained at n = 6, 8, 10 and 12 (notebook Part C; reproduced by `scripts/train_scaling_6to12_qubit_models.py`). The eight trained circuits (four sizes × two rings) are drawn in `docs/figures/circuit_{06,08,10,12}q_{cnot,cz}.png`.

**Why the study stops at 12 qubits (hardware limitation).** The simulation cost doubles with every qubit. Timed on our CPU (one worker thread, batch of 128 PathMNIST images, forward and backward pass with `lightning.qubit`), one training epoch over the full 90,000-image PathMNIST dataset takes about **17 min at 12 qubits** and **2.6 h at 14 qubits**. With up to 30 epochs that is roughly 80 h for each 14-qubit model (CNOT and CZ ring), so 14 qubits was dropped. This is a limit of the classical hardware that simulates the circuit, not of the method: on a real quantum computer the cost of running a circuit grows with its number of gates, not exponentially with its number of qubits. The 6-qubit CNOT circuit is shown below.

![6-qubit CNOT-ring circuit](figures/circuit_06q_cnot.png)
*Circuit diagram: 6-qubit VQC with a CNOT ring. The 8–12 qubit circuits repeat the same pattern with n wires and a ring of n two-qubit gates per layer.*

**Cost of the circuit and of simulating it:**

| Qubits | PCA variance kept (BreastMNIST / PathMNIST) | VQC params (2 / 9 classes) | Two-qubit gates | Density matrix (4ⁿ) | Statevector (2ⁿ) | VQC training time per run, PathMNIST (CNOT / CZ) |
|---|---|---|---|---|---|---|
| 6 | 35.1% / 39.3% | 26 / 87 | 12 | 4,096 | 64 | 13 min / 13 min |
| 8 | 39.8% / 43.5% | 34 / 113 | 16 | 65,536 | 256 | 17 min / 28 min |
| 10 | 43.7% / 46.9% | 42 / 139 | 20 | 1,048,576 | 1,024 | 3.5 h / 3.3 h |
| 12 | 46.9% / 49.7% | 50 / 165 | 24 | 16,777,216 | 4,096 | 7.9 h / 4.9 h |
| 14 | not trained | 58 / 191 | 28 | 268,435,456 | 16,384 | not trained (≈ 80 h estimated) |

Training times are for the full 89,996-image PathMNIST set, measured while several jobs shared the CPU (6 and 8 qubits on `default.qubit`, 10 and 12 on `lightning.qubit`), so only the growth matters. The 12-qubit time (7.9 h for the CNOT ring) agrees with the single-epoch timing above (about 17 min × the 28 epochs that were run).

**BreastMNIST, test AUC (mean over 3 seeds):**

| Qubits | 6 | 8 | 10 | 12 |
|---|---|---|---|---|
| Logistic regression | 0.839 | 0.849 | 0.853 | 0.853 |
| MLP (size-matched) | **0.857** | **0.865** | **0.866** | **0.872** |
| VQC, CNOT ring | 0.813 | 0.824 | 0.769 | 0.822 |
| VQC, CZ ring | 0.677 | 0.726 | 0.708 | 0.707 |

**PathMNIST, test macro-AUC and accuracy (full 89,996-image training set, 1 seed):**

| Qubits | 6 | 8 | 10 | 12 |
|---|---|---|---|---|
| Logistic regression | 0.936 / 68.3% | 0.938 / 70.1% | 0.948 / 72.9% | 0.947 / 73.1% |
| MLP (size-matched) | 0.934 / 68.3% | 0.935 / 69.6% | 0.946 / 73.6% | **0.950 / 74.4%** |
| VQC, CNOT ring | 0.907 / 62.0% | 0.914 / 65.2% | 0.930 / 68.4% | 0.930 / 68.8% |
| VQC, CZ ring | 0.921 / 65.4% | 0.918 / 65.2% | 0.934 / 68.9% | 0.930 / 68.6% |

![Figure 6](../results/figures/figure6_qubit_scaling.png)
*Figure 6: Test AUC (top) and training time per run on a log scale (bottom) vs number of qubits.*

On the 9-class task, more qubits help every model. The CNOT VQC gains **+6.8 accuracy points** from 6 to 12 qubits (CZ ring +3.2, size-matched MLP +6.1, logistic regression +4.8), and its macro-AUC gap to the size-matched MLP shrinks from 0.027 to 0.020. This is mostly because the circuit sees more information: the classical models gain almost as much. On the binary task, the extra features add little for any model. The CNOT VQC stays at about 0.82 AUC, apart from a dip at 10 qubits with large seed-to-seed variation. The CZ VQC improves only slightly (0.677 → 0.707) and stays far below the other models, as §5.10 predicts. The price is simulation cost: training time per run grows from 13 min at 6 qubits to 7.9 h (CNOT ring) at 12 qubits, because the state doubles with every qubit.

### 5.9 Bigger circuits under noise

Test accuracy of the trained-ideal circuits on a noisy simulator (notebook, 200 shots, 1,000 PathMNIST and 156 BreastMNIST test images; at p = 0 the only noise is shot noise):

| Task, ring | Gate error | 6 qubits | 8 | 10 | 12 |
|---|---|---|---|---|---|
| PathMNIST, CNOT | 0 | 0.600 | 0.638 | 0.616 | 0.622 |
| | 0.5% | 0.587 | 0.634 | 0.603 | 0.586 |
| | 1% | 0.569 | 0.617 | 0.553 | 0.531 |
| | 2% | 0.518 | 0.550 | 0.464 | **0.446** |
| PathMNIST, CZ | 0 | 0.649 | 0.647 | 0.671 | 0.672 |
| | 0.5% | 0.650 | 0.639 | 0.678 | 0.677 |
| | 1% | 0.647 | 0.647 | 0.683 | 0.671 |
| | 2% | 0.640 | 0.640 | 0.673 | 0.671 |
| BreastMNIST, CNOT | 0 / 2% | 0.737 / 0.718 | 0.795 / 0.788 | 0.724 / 0.750 | 0.712 / 0.724 |
| BreastMNIST, CZ | 0 / 2% | 0.571 / 0.577 | 0.667 / 0.673 | 0.641 / 0.699 | 0.558 / 0.571 |

![Figure 7](../results/figures/figure7_qubit_scaling_noise.png)
*Figure 7: Accuracy under gate noise for 6–12-qubit circuits.*

On the PathMNIST task, the CNOT-ring circuit loses more accuracy the bigger it gets: at 2% gate error it loses 8.2 points at 6 qubits and 8.8 at 8, but 15.2 at 10 and 17.6 at 12. The CZ-ring circuit loses less than 1 point at every size. At 2% gate error the 10-qubit CZ circuit (67.3%) beats the 10-qubit CNOT circuit (46.4%) by about 21 points. The breast results use 156 test images, one seed and 200 shots, so differences of several points are within noise there.

### 5.10 Why the CNOT and CZ rings behave so differently: light cones

The *light cone* of a measurement is the set of qubits, and therefore of input features, that can influence it. In the Heisenberg picture it follows from pushing the measured Z backwards through the circuit:

- **CZ ring.** CZ is diagonal, so it commutes with a Z measurement. Following ⟨Z₀⟩ backwards, the last ring of CZs drops out completely, and only the CZs of the first layer that touch qubit 0 remain. ⟨Z₀⟩ therefore depends on **features 0, 1 and n−1 only, whatever n is**. The binary circuit, which measures only qubit 0, cannot use the other features. This explains why it is weak (§5.1) and why adding qubits does not help it (§5.8). The 9-class circuit measures every qubit, so its outputs together still cover all features.
- **CNOT ring.** A CNOT copies Z from its target onto its control. ⟨Z₀⟩ therefore turns into a parity over all the other qubits, a *global* observable. Every feature reaches the output, which is why the binary CNOT circuit is the stronger of the two. Every gate error can also reach the output.
- **Noise.** With the CZ ring, each output is exposed only to the few gates inside its small light cone, and that number does not grow with n. Z errors just before measurement have no effect at all. With the CNOT ring, the number of gates that can corrupt the output grows with the circuit, so accuracy at a fixed gate error falls faster for bigger circuits (§5.9).

The trade-off is general. A circuit whose outputs depend on everything is expressive but fragile, and global observables are associated with vanishing gradients (barren plateaus) as circuits grow [8, 9]. A circuit with local outputs is robust and trainable, but each output sees less.

### 5.11 Example predictions

The web app and the notebook demo show single-image predictions. In the notebook demo, a malignant breast image receives P(malignant) = 0.86 from the Tiny MLP and 0.72 from the ideal quantum circuit. At 5% gate error with 1,000 shots, the quantum output falls to 0.44 and the prediction flips to *normal/benign*. A colorectal adenocarcinoma patch is ranked first by the MLP (0.82) and by the ideal VQC (0.48). At 5% gate error it is tied with *smooth muscle* (0.27 each). These examples illustrate §5.5: noise flattens the output distribution towards a coin flip.

---

### 5.12 Error mitigation: readout-error mitigation and zero-noise extrapolation
Error correction is out of reach for a 6-qubit circuit, so we tested the two error-mitigation techniques from the
course: readout-error mitigation (REM, calibration-matrix inversion) and zero-noise extrapolation (ZNE, unitary
folding at noise scales 1, 3, 5 with Richardson extrapolation) [12]. They were applied to the trained-ideal 6-qubit
web-app models, without retraining (`scripts/run_error_mitigation_study.py`; method in the implementation guide, §5.2). Besides accuracy
we report the mean distance between the measured ⟨Z⟩ and the noise-free circuit's ⟨Z⟩, which is what mitigation
targets directly.

**With exact expectation values, both techniques work as intended.** REM removes readout error completely (the mean ⟨Z⟩
error falls to 0.000 at every readout level tested). ZNE removes 92% of the ⟨Z⟩ error at 1% gate error and 77% at 2% on
PathMNIST (97% and 79% on BreastMNIST). On the 200-image PathMNIST subset the noise-free accuracy is 67.0%. Combined, REM
and ZNE bring every current device profile to within 1 point of it (66.0–67.0%, from 63.5–65.0% unmitigated), and lift
the early-NISQ profile from 58.0% to 64.5%. At 5% gate error, ZNE raises PathMNIST accuracy from 46.0% to 53.0%.
BreastMNIST accuracy changes by at most 4 of the 156 test images, and its AUC stays between 0.842 and 0.843.

**With 1,000 shots, the picture reverses on good hardware** (accuracy, mean of 3 sampling runs; PathMNIST on the same
200-image subset, whose noise-free accuracy at 1,000 shots is 64.7%):

| Profile | PathMNIST none | REM | ZNE | REM + ZNE | BreastMNIST none | REM + ZNE |
|---|---|---|---|---|---|---|
| Quantinuum H2 | 0.642 | 0.642 | 0.635 | 0.635 | 0.763 | 0.763 |
| IBM Heron | 0.635 | 0.635 | 0.628 | 0.628 | 0.767 | 0.756 |
| Google Willow | 0.638 | 0.637 | 0.630 | 0.632 | 0.767 | 0.761 |
| IonQ Aria | 0.628 | 0.628 | 0.610 | 0.612 | 0.778 | 0.763 |
| IBM Eagle | 0.618 | 0.618 | 0.613 | 0.610 | 0.780 | 0.756 |
| Early NISQ (~2019) | 0.577 | 0.575 | 0.600 | 0.610 | 0.782 | 0.769 |

Source: `artifacts/error_mitigation_results.pkl` (and `artifacts/log_error_mitigation_study.txt`).

At 1,000 shots REM gives no measurable gain on PathMNIST (−0.2 to 0.0 points). ZNE lowers accuracy on all five current
profiles (by 0.5 to 1.8 points) and helps only on the early-NISQ chip (+2.3 points; +3.3 with REM). The reason is
variance: the extrapolation weights (15/8, −5/4, 3/8) multiply the shot noise of each run about 2.3×. At 1,000 shots the
shot noise in ⟨Z⟩ (about 0.023 with no gate noise) is larger than the gate-noise bias on today's devices, so ZNE trades a
small bias for a larger random error (mean ⟨Z⟩ error 0.035 → 0.055 on IBM Heron with REM + ZNE, but 0.117 → 0.067 on the
early-NISQ chip). ZNE is worth its cost only when gate noise dominates, or with enough shots to pay for the extra
variance. Noise-aware training (§5.6) costs no extra shots at inference and was the more effective defence for this
classifier.

**Mitigation at 6–12 qubits** (`scripts/run_error_mitigation_scaling_study.py`, 199 min). Larger circuits have more
gates, so one might expect more gate-error bias for ZNE to remove. We tested this on the trained-ideal CNOT-ring and
CZ-ring models of §5.8, at 1,000 shots (Qiskit Aer from 10 qubits), on 60 stratified test images per task, with one
sampling seed. The table gives the mean distance between the measured and the noise-free ⟨Z⟩ on PathMNIST, with
gate error only (lower is better):

| Ring, gate error | 6 qubits | 8 qubits | 10 qubits | 12 qubits |
|---|---|---|---|---|
| CNOT, 2%: none → ZNE | 0.099 → 0.059 | 0.129 → 0.074 | 0.099 → 0.072 | 0.084 → 0.071 |
| CNOT, 5%: none → ZNE | 0.182 → 0.124 | 0.227 → 0.169 | 0.156 → 0.134 | 0.126 → 0.118 |
| CZ, 2%: none → ZNE | 0.075 → 0.042 | 0.073 → 0.045 | 0.073 → 0.046 | 0.068 → 0.048 |
| CZ, 5%: none → ZNE | 0.171 → 0.053 | 0.165 → 0.055 | 0.159 → 0.053 | 0.155 → 0.055 |

- **ZNE helps when gate noise dominates, and the gain does not grow with circuit size.** For the CNOT ring it removes
  43% of the ⟨Z⟩ error at 2% gate error with 8 qubits, but only 15% with 12 qubits. After extrapolation the error
  stays near 0.05–0.07 whatever the size: this is the shot-noise floor of 1,000 shots amplified about 2.3× by the
  extrapolation weights (§5.12). So our guess that bigger circuits benefit more from ZNE is **not supported**.
- **The CZ ring benefits most.** At 5% gate error ZNE cuts its error by about 65–70% at every size (BreastMNIST: 45–58%).
  Its output depends on few gates (§5.10), so the noise is well described by the extrapolation.
- **On the device profiles**, ZNE raises the error on good hardware (IBM Heron CNOT, 12 qubits: 0.031 → 0.062), as at
  6 qubits, and reduces it on the early-NISQ profile (by 19–40% for the CNOT ring). Readout mitigation lowers the
  CNOT ring's error by only 2–10% and the CZ ring's by about 30–35% (e.g. 12 qubits: 0.055 → 0.039). This fits readout
  error being the main error left once the circuit itself is robust, but we did not test that explanation separately.
- **Accuracy is too noisy to interpret.** On 60 images it moves by up to ±6 points by chance, and the changes in either
  direction (for example PathMNIST CNOT, 12 qubits, averaged over the device profiles: 67.9% → 55.8% with REM + ZNE)
  mostly follow the ⟨Z⟩ error, so we report the ⟨Z⟩ error, which is much more precise.

The web app applies the same two techniques to the 6–12 qubit models, at the shots chosen in the hardware panel.

## 6. Discussion

**Does the quantum model work?** Yes. A 26-parameter circuit reaches 0.82–0.84 AUC on a medical binary task (about 0.79 when all 780 images are pooled, §4.2.1). An 87-parameter circuit reaches 0.91 macro-AUC on a 9-class task with about 90,000 training images. With 12 qubits it reaches 68.8% accuracy and 0.930 macro-AUC on the same data.

**Is it better than classical?** No. A classical model with the same inputs and size is ahead on almost every metric, by 2–4 AUC points at 6 qubits. The only exception is the CZ ring on PathMNIST, which ties the size-matched MLP (0.647 vs 0.664 accuracy, within one standard deviation). On BreastMNIST the gap is not statistically distinguishable, so the honest statement is that *the quantum circuit matches a classical model of the same size within the uncertainty, and no advantage is observed*. This agrees with recent large-scale benchmarking [7], which found that out-of-the-box classical models usually match or beat comparable QML models on small benchmarks. Several factors limit the VQC here:

1. **The PCA bottleneck.** Six components keep only 35–39% of the variance in the 512 ResNet features. All models share this bottleneck, and it costs more (16.2 accuracy points on PathMNIST) than the choice between quantum and classical heads does.
2. **Limited function class.** The binary circuit uses one measured qubit with a scale and bias. Its output is a bounded trigonometric function of the inputs, and a shallow circuit that encodes each feature once can represent only low-frequency functions of each feature.
3. **Light cones.** The CNOT ring makes the measured observable global, which is expressive but fragile and prone to barren plateaus as n grows. The CZ ring keeps it local, which is robust but limits what a single output can see (§5.10).

**Noise.** The difference between the tasks is instructive. A binary classifier that reads one qubit is very tolerant of depolarizing noise, because noise mostly rescales its output and leaves the ranking intact. A multi-class classifier that compares several noisy expectation values through a fixed readout is fragile. Noise-aware training is cheap: it needs only a noisy simulator at training time. It was highly effective on the multi-class task, recovering up to 19 points at 5% gate error, but the resulting models are specialised to their training noise level. Circuit design matters as much as mitigation: at the same gate error, the CZ ring lost under 1 point where the CNOT ring lost up to 18.

**Hardware outlook.** With current best-in-class error rates, the simulated loss is at most about 1.5 points on PathMNIST, which suggests that this circuit is within reach of real hardware. Two caveats apply. First, our profiles leave out idle decoherence, crosstalk and routing overhead: the ring gate (n−1)→0 needs SWAP gates on chips with linear or heavy-hex connectivity. Second, real calibrations differ per qubit and change daily.

---

## 7. Limitations

- **No real quantum hardware was used.** Device results come from a simulator using approximate, rounded public error rates.
- **Simplified noise.** Depolarizing gate errors, symmetric readout errors and shot noise only. No T1/T2 decoherence, crosstalk, limited connectivity or drift. For the 9-class circuit, the six measured values are sampled independently.
- **Noisy training uses exact expectation values**, not shot-based gradient estimates as on hardware.
- **Compression before the circuit.** Angle encoding takes one number per qubit, so most image detail is discarded by PCA before any quantum processing.
- **PathMNIST at 28 × 28.** The PathMNIST images are used at the smallest MedMNIST resolution and upsampled for ResNet18, which loses detail (the original patches are 224 × 224). Higher-resolution versions exist (64, 128, 224 pixels) and would probably raise all PathMNIST scores, but at 224 × 224 the dataset is about 16 GB uncompressed and feature extraction would take many times longer. The BreastMNIST resolution is justified in §4.2.1.
- **Natural-image backbone.** ResNet18 was pretrained on everyday photos, not medical images, and is not fine-tuned. No other backbone was compared (§4.2.1).
- **Small breast test set.** With 156 images it cannot separate models that differ by a few points. This is addressed with bootstrap intervals over test images and seeds, but not removed. Pooling all 780 images in a 5-fold cross-validation (§4.2.1, item 5) gives a VQC AUC of 0.79 at 224 × 224, against 0.84 on the official test set, so the absolute breast scores are uncertain by about 5 points; the comparisons between models, which use the same images, are less affected.
- **Few seeds for PathMNIST.** 3 seeds in the notebook comparison and 1 for the full-data and scaling runs, because each VQC run takes from about 13 min (6 qubits) to 8 h (12 qubits) on the full PathMNIST set.
- **Scaling (hardware limitation).** Circuits up to 12 qubits are simulated (PennyLane `lightning.qubit`) on a classical CPU whose cost doubles with every qubit. 14 qubits was not trained: on the full PathMNIST dataset one epoch takes about 2.6 h on our CPU (≈ 80 h per model), see §5.8. Noisy scaling runs use Qiskit Aer with 200 shots (one sampled noisy trajectory per shot), a 1,000-image PathMNIST test subset, and stop at 12 qubits.
- **One circuit family.** Angle encoding, RY/RZ layers, CNOT or CZ ring, two layers. Re-uploading, amplitude encoding, end-to-end training and quantum kernels [5] were explored in the Phase 2 notebook but are not part of the final comparison.
- The models are research prototypes and **must not be used for diagnosis**.

---

## 8. Conclusion

A hybrid pipeline (frozen ResNet18 → standardise → PCA → whiten → angle-encoded VQC) can learn to classify both breast ultrasound and colorectal tissue images. It performs at or slightly below a classical model of the same size, so we find **no quantum advantage** at this scale. This is an honest and expected outcome under fair benchmarking.

The experiments show that:
- the main limit is the **compression** of 512 features into a few qubits, not the choice of quantum or classical head;
- the multi-class CNOT-ring classifier is sensitive to gate noise above about 0.5–1%, and about 1,000 shots per image are enough to approach exact performance;
- **noise-aware training is a simple and powerful mitigation**: at 5% gate error it raises PathMNIST accuracy from 44% to 63%;
- **more qubits help** the multi-class task (+7 points from 6 to 12 qubits for the CNOT ring), mainly by letting the circuit see more features;
- **circuit design decides robustness**: CZ-ring circuits stay robust under noise as they grow, while CNOT-ring circuits degrade, which follows from the light cone of the measurement.

In simulation, today's best devices would cost about one accuracy point.

**Future work**
1. Run the trained circuit on real hardware (for example, through IBM Quantum) to validate the simulated profiles.
2. Reduce the PCA bottleneck with data re-uploading, supervised or learned (end-to-end) compression, or amplitude encoding.
3. Combine the strengths of both rings: local observables for trainability and robustness, with enough measured qubits or layers to cover all features; match the entangler to the device connectivity.
4. Combine error mitigation (§5.12) with noise-aware training, and find the shot budget at which ZNE pays off on current devices.
5. Use larger and external test sets, and a medical-image backbone, for clinically meaningful evaluation.

---

## 9. Deliverables

- **Notebook** (`notebooks/quantum_cancer_classification.ipynb`): the locked experiments of this report, Parts A–D. Its outputs are in `results/` (CSV tables, Figures 1–7, demo examples). Two earlier exploratory notebooks (Phase 1: baseline VQC, ablations, training-set size; Phase 2: re-uploading, amplitude encoding, quantum kernels, statistics, zero-noise extrapolation, barren plateaus) are archived outside the repository.
- **Python package `qcancer`:** the PennyLane circuit, noise models and device choice (`quantum_circuits.py`), feature pipeline, classical baselines and parallel training (`core.py`), error mitigation (`error_mitigation.py`), Circuit Lab runs (`circuit_lab_simulator.py`), device profiles (`device_noise_profiles.py`), input check (`ood.py`), inference service (`inference_service.py`).
- **`scripts/train_main_6qubit_models.py`:** trains the 6-qubit web-app models and runs the noise, shots and device study (`artifacts/main_6qubit_models.pkl`, `artifacts/log_train_main_6qubit_models.txt`).
- **`scripts/train_scaling_6to12_qubit_models.py`:** the 6–12 qubit scaling study for the web app (14 qubits omitted: hardware limitation) (`artifacts/scaling_6to12_qubit_models.pkl`, `artifacts/log_train_scaling_6to12_qubit_models.txt`).
- **Web application** (`app.py`, FastAPI + plain JavaScript), with three pages:
  - *Classify:* test images with true labels and a class filter, or an uploaded image. Classical, ideal-quantum and noisy-quantum predictions with ✓/✗ and a running score. Hardware panel: device profile, gate error, readout error, shots, trained-ideal vs noise-aware model. Circuit-size selector (6–12 qubits, CNOT or CZ ring; 14 greyed out as a hardware limitation), a "same image, more qubits" table, and the image's feature-to-angle table.
  - *Circuit Lab:* animated step-by-step circuit with Bloch spheres, entanglement web, outcome histogram, shot-by-shot measurement with readout flips, feature sliders, and 9 teaching presets (superposition, phase and interference, CNOT with control 0 and 1, Bell pair, GHZ state, mini classifier, the CZ gate, and a mini classifier with a CZ ring).
  - *Results:* test metrics, device profiles, trained-ideal vs noise-aware models, accuracy heatmap over gate error × shots, and the qubit-scaling results.

---

## References

1. J. Yang et al., "MedMNIST v2 – A large-scale lightweight benchmark for 2D and 3D biomedical image classification," *Scientific Data*, 10, 41, 2023.
2. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016.
3. A. Mari, T. R. Bromley, J. Izaac, M. Schuld, N. Killoran, "Transfer learning in hybrid classical-quantum neural networks," *Quantum*, 4, 340, 2020.
4. M. Schuld, A. Bocharov, K. M. Svore, N. Wiebe, "Circuit-centric quantum classifiers," *Physical Review A*, 101, 032308, 2020.
5. V. Havlíček et al., "Supervised learning with quantum-enhanced feature spaces," *Nature*, 567, 209–212, 2019.
6. J. Preskill, "Quantum Computing in the NISQ era and beyond," *Quantum*, 2, 79, 2018.
7. J. Bowles, S. Ahmed, M. Schuld, "Better than classical? The subtle art of benchmarking quantum machine learning models," arXiv:2403.07059, 2024.
8. J. R. McClean et al., "Barren plateaus in quantum neural network training landscapes," *Nature Communications*, 9, 4812, 2018.
9. M. Cerezo et al., "Cost function dependent barren plateaus in shallow parametrized quantum circuits," *Nature Communications*, 12, 1791, 2021.
10. V. Bergholm et al., "PennyLane: Automatic differentiation of hybrid quantum-classical computations," arXiv:1811.04968, 2018.
11. M. A. Nielsen, I. L. Chuang, *Quantum Computation and Quantum Information*, Cambridge University Press, 2010.
12. K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth quantum circuits," *Physical Review Letters*, 119, 180509, 2017.
13. W. Al-Dhabyani, M. Gomaa, H. Khaled, A. Fahmy, "Dataset of breast ultrasound images," *Data in Brief*, 28, 104863, 2020.
14. J. N. Kather et al., "Predicting survival from colorectal cancer histology slides using deep learning: A retrospective multicenter study," *PLOS Medicine*, 16(1), e1002730, 2019.
15. M. C. Caro et al., "Generalization in quantum machine learning from few training data," *Nature Communications*, 13, 4919, 2022.
16. S. Doerrich, F. Di Salvo, J. Brockmann, C. Ledig, "Rethinking model prototyping through the MedMNIST+ dataset collection," *Scientific Reports*, 15, 7669, 2025 (arXiv:2404.15786). Supplementary Table S2: BreastMNIST results at 28, 64, 128 and 224 pixels.

---

## Appendix A: Reproducing the results

```bash
uv sync                                                   # Python 3.12 + CUDA PyTorch in .venv
uv run jupyter lab                                        # run notebooks/quantum_cancer_classification.ipynb → results/ (~13 h on a laptop CPU)
uv run python scripts/train_main_6qubit_models.py         # web-app models + noise/device study (~29 h on a laptop CPU, mostly noise-aware training)
uv run python scripts/train_scaling_6to12_qubit_models.py # 6–12 qubit models + scaling study (~9 h)
uv run python scripts/run_error_mitigation_study.py       # error-mitigation study (~40 min)
uv run python scripts/run_error_mitigation_scaling_study.py   # mitigation at 6–12 qubits (~3.3 h)
uv run python scripts/compare_breast_resolution.py        # BreastMNIST at 28/64/128/224 px (~4 min) → results/E1_breast_resolution.csv
uv run python scripts/compare_breast_resolution_crossval.py   # same on all 780 images, 5-fold CV (~15 min) → results/E2_*.csv
uv run python app.py --port 8000                          # web app at http://127.0.0.1:8000
```

## Appendix B: Training logs

`artifacts/log_train_main_6qubit_models.txt` (`scripts/train_main_6qubit_models.py`):

```
breast  train/val/test 546/78/156   (BreastMNIST stage: 18 models trained in 58 min, study 6 min)
  MLP: seed 3 kept; VQC ideal: seed 2 kept
  noise-aware p = 0.5%, 1%, 2%, 5% (default.mixed): seeds 1, 1, 1, 0 kept
  Tiny MLP (classical)       acc 0.821  AUC 0.868
  VQC, CNOT ring (quantum)   acc 0.756  AUC 0.843
  study: 96 grid points + 7 devices on 156 test images (380 s)
path    train/val/test 89996/10004/7180   (features in 359 s)
  training 5 models in parallel (5 workers x 3 threads):
    MLP 17 s, ideal VQC done after 24.8 min,
    noise-aware VQCs p = 1%, 2%, 5% (default.mixed, 15 epochs) done after 28.6, 28.9 and 28.9 h
  MLP (classical)            acc 0.672  AUC 0.933
  VQC, CNOT ring (quantum)   acc 0.638  AUC 0.912
  study: 80 grid points + 7 devices on 300 test images (687 s)
Total, PathMNIST stage: 1,753.8 min (29.2 h), sharing the CPU with the 13 h notebook run
```

`artifacts/log_train_scaling_6to12_qubit_models.txt` (`scripts/train_scaling_6to12_qubit_models.py`, mean test AUC / macro-AUC):

```
breast   6 qubits (35.1%)  LogReg 0.839  MLP 0.857  CNOT 0.813  CZ 0.677
        12 qubits (46.9%)  LogReg 0.853  MLP 0.872  CNOT 0.822  CZ 0.707
path     6 qubits (39.3%)  LogReg 0.936  MLP 0.934  CNOT 0.907  CZ 0.921
        12 qubits (49.7%)  LogReg 0.947  MLP 0.950  CNOT 0.930  CZ 0.930
Total: 537.5 min (9.0 h)
```

## Appendix C: Result files

| File (`results/`) | Content | Section |
|---|---|---|
| `locked_config.csv` | every setting of the notebook run | §4.7 |
| `A1_model_comparison_table.csv`, `A1_…_runs.csv` | BreastMNIST comparison with intervals | §5.1 |
| `A2_noise.csv` | BreastMNIST under noise | §5.2 |
| `A3_size_x_noise.csv` | data size × noise | §5.3 |
| `B1_pathmnist_table.csv`, `B1_…_runs.csv` | PathMNIST comparison | §5.4 |
| `B2_pathmnist_noise.csv` | PathMNIST under noise | §5.5 |
| `C1_qubit_scaling_table.csv`, `C1_…_runs.csv` | 6–12 qubits | §5.8 |
| `C2_qubit_scaling_noise.csv` | bigger circuits under noise | §5.9 |
| `E1_breast_resolution.csv` | BreastMNIST at 28/64/128/224 px, official test set | §4.2.1 |
| `E2_breast_resolution_crossval.csv`, `E2_…_differences.csv` | the same on all 780 images (5-fold CV) and paired bootstrap differences | §4.2.1 |
| `figures/figure1…7_*.png` | Figures 1–7 | §5 |
