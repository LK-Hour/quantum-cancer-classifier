# Implementation Guide: Hybrid Quantum–Classical Cancer Image Classification

This document describes how the project is built: the datasets, the algorithms and techniques, the tech stack, and how the code is organised. Every value here is taken from the code in this repository (`qcancer/`, `scripts/train_main_6qubit_models.py`, `scripts/train_scaling_6to12_qubit_models.py`, `app.py`, `web/`) and the training runs in `artifacts/log_train_main_6qubit_models.txt` and `artifacts/log_train_scaling_6to12_qubit_models.txt`. The experimental results themselves are reported and discussed in `report.md`.

---

## 1. Overview

The project is a **hybrid quantum transfer-learning** classifier:

```
image ──► ResNet18 (frozen, classical) ──► 512 features ──► Scaler → PCA(6) → Scaler ──► 6 numbers
      ──► 6-qubit variational quantum circuit (VQC) ──► ⟨Z⟩ measurements ──► small classical readout ──► prediction
```

Each quantum model is compared with a **size-matched classical MLP** and with logistic regression, all receiving the same 6 numbers. Every quantum circuit is built, trained and run with **PennyLane**. The VQC is then evaluated under simulated hardware noise: gate error, readout error and finite shots, including noise profiles that mimic real devices. A scaling study retrains everything with 6–12 qubits (n qubits = n PCA features), with a CNOT or a CZ entangling ring. Everything is served through an interactive web app.

Development happened in three phases (Colab notebooks), and the final pipeline was then ported into a local Python package and web app. Only the final notebook is kept in this repository; the Phase 1 and 2 notebooks are archived outside it.

| Phase | Notebook | Content |
|---|---|---|
| 1 | `Quantum_Breast_Cancer_VQC.ipynb` (archived) | Baseline 6-qubit VQC vs classical baselines on BreastMNIST; depth/entanglement ablation; training-set size |
| 2 | `Quantum_Breast_Cancer_Phase2.ipynb` (archived) | Stronger quantum models (re-uploading, amplitude encoding, end-to-end, quantum-kernel SVM); bootstrap significance; custom noisy simulator (verified against PennyLane); noise-aware training; zero-noise extrapolation; data-size × noise; barren plateaus (CNOT ring vs CZ ring) |
| Final | `notebooks/quantum_cancer_classification.ipynb` | Locked configuration (`results/locked_config.csv`). Part A, BreastMNIST: CNOT vs CZ ring vs classical, 10 seeds with bootstrap intervals; noise; data size × noise. Part B, PathMNIST (9 classes, the full 89,996-image training set). Part C, 6–12 qubit scaling and noise (loaded from `scripts/train_scaling_6to12_qubit_models.py`). Part D, Gradio demo. Outputs in `results/` (CSV tables, Figures 1–7) |
| Local | `qcancer/`, `scripts/train_main_6qubit_models.py`, `scripts/train_scaling_6to12_qubit_models.py`, `app.py`, `web/` | Same pipeline as a Python package. `scripts/train_main_6qubit_models.py` retrains the 6-qubit models (PathMNIST on the full dataset) and runs a larger noise, shots and device study. `scripts/train_scaling_6to12_qubit_models.py` re-runs notebook Part C for the app. FastAPI + JavaScript web app |

---

## 2. Datasets

Both datasets come from **MedMNIST v2** (`medmnist` 3.0.2) and use the **official train/validation/test splits** unchanged.

### 2.1 BreastMNIST (binary)
- Breast ultrasound images, grayscale, loaded at **224 × 224** (report §4.2.1 explains why).
- Original labels: normal, benign, malignant. Recoded to **malignant = 1**, normal/benign = 0, so sensitivity means "cancers caught".
- Split sizes: **546 / 78 / 156** (train / val / test).
- Class imbalance is handled with a class-weighted loss (`pos_weight = #negatives / #positives`).

### 2.2 PathMNIST (9 classes)
- Colorectal histology patches, RGB, **28 × 28**.
- Classes: adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa, cancer-associated stroma, colorectal adenocarcinoma epithelium.
- Split sizes: **89,996 / 10,004 / 7,180**. The 6-qubit models (`scripts/train_main_6qubit_models.py`), the scaling study and the notebook all train on the **full** training split. (Earlier versions of the scaling study and the notebook used a stratified 10,000-image subset; `--path-n-train` still allows one.)
- Unweighted cross-entropy loss.

### 2.3 Test sets for the web app
`scripts/train_main_6qubit_models.py` saves each test split as `artifacts/test_images_breastmnist.npz` and `artifacts/test_images_pathmnist.npz`, with images and true labels. The web gallery shows these images with their ground-truth label, so the user can see whether each model is right or wrong.

---

## 3. Classical front end

### 3.1 Feature extraction: transfer learning
`qcancer/core.py, FeatureExtractor`
- **ResNet18** pretrained on ImageNet (`ResNet18_Weights.DEFAULT`), **frozen** (eval mode, no gradient). The final fully connected layer is removed, so the output is the **512-dimensional** pooled feature vector.
- Grayscale images are copied into 3 channels. Every image is resized to 224 × 224 and normalised with ImageNet mean and standard deviation.
- Runs on the GPU in batches of 64.

### 3.2 Dimensionality reduction
`qcancer/core.py, FeaturePipeline`
1. `StandardScaler` on the 512 features
2. `PCA(n_components=6)`, one component per qubit
3. `StandardScaler` on the 6 components, so each has unit variance

All three steps are **fitted on the training split only** and then applied to the validation and test splits, so no information leaks from the test set. The pipeline object is pickled into the model bundle so the web app applies exactly the same transform.

**How the fitted objects map to the equations** (full derivation and rationale: report §4.2):

| Equation | Fitted object | Shape |
|---|---|---|
| x̃ = (x − μ) / σ | `s_in.mean_`, `s_in.scale_` | (512,) |
| p = Wᵀ x̃ | `pca.components_` (= Wᵀ, rows are principal axes) | (6, 512) |
| λₖ (variance along axis k) | `pca.explained_variance_`; share of total: `pca.explained_variance_ratio_` | (6,) |
| z = p / √λ (PCA whitening) | `s_out.scale_` ≈ √λₖ, `s_out.mean_` ≈ 0 | (6,) |

The same mapping, written out by hand (it matches `FeaturePipeline.__call__` exactly):

```python
x_t = (x - pipe.s_in.mean_) / pipe.s_in.scale_          # 512 standardised features
p   = pipe.pca.components_ @ (x_t - pipe.pca.mean_)     # 6 PCA scores (pca.mean_ ≈ 0 here)
z   = (p - pipe.s_out.mean_) / pipe.s_out.scale_        # 6 whitened features, unit variance
theta = np.pi / 2 * np.tanh(z)                          # angle for RY on qubit k
```

Retained variance with 6 components: **35.1%** (BreastMNIST), **39.3%** (PathMNIST). With n qubits, `scripts/train_scaling_6to12_qubit_models.py` fits `FeaturePipeline(n_components=n)`, so the number of qubits always equals the number of PCA components.

The second scaler matters. The raw PCA scores have standard deviations between 3.9 and 9.7. Fed straight into tanh, about 65% of values would saturate (|tanh| > 0.96), and most images would get almost the same angles. After whitening, only 4 to 7% of values have |z| > 2.

---

## 4. Quantum model: variational quantum classifier (VQC)

`qcancer/quantum_circuits.py, VQC` (6 qubits by default, `N_LAYERS = 2`; the same class builds the 8–12 qubit models).

### 4.1 Angle encoding
Each of the 6 features zᵢ is mapped to a rotation on qubit i:

$$\theta_i = \tfrac{\pi}{2}\tanh(z_i), \qquad |\psi_{\text{enc}}\rangle = \bigotimes_{i=0}^{5} R_Y(\theta_i)\,|0\rangle$$

`tanh` bounds the angle to (−π/2, π/2), so outliers cannot wrap around the Bloch sphere. A range of (−π, π) would not work, because RY(±π)|0⟩ is the same state for both signs. Feature z = 0 (an average image along that axis) leaves the qubit at |0⟩. The sign of z is stored in ⟨X⟩ = sin θ, because ⟨Z⟩ = cos θ is even in θ, and the trainable rotations that follow make it measurable. Implemented by `feature_angles` (`(np.pi / 2) * torch.tanh(z)`) followed by `qml.RY(angles[..., q], wires=q)` on every qubit.

### 4.2 Variational layers (×2)
Each layer contains:
- **Trainable rotations** on every qubit: RY(w_{l,q,0}) followed by RZ(w_{l,q,1}). That is 2 × 6 × 2 = **24 circuit weights**, initialised uniformly in (−π, π).
- **CNOT ring** entangler: CNOT(0→1), CNOT(1→2), …, CNOT(5→0).

A **CZ ring** variant is also implemented (`entangler="CZ"`). It was introduced in Phase 2 for the barren-plateau comparison and is evaluated next to the CNOT ring in the final notebook and in the scaling study. In the web app it can be selected through the circuit-size control. Because CZ commutes with Z, a measured ⟨Z_q⟩ depends only on features q−1, q and q+1 (its *light cone*). This makes the CZ ring robust to noise, but weak for the binary task, which reads only qubit 0 (report §5.10).

General parameter count with n qubits and L layers: 2Ln + 2 (binary) or 2Ln + 9n + 9 (9 classes), implemented in `quantum_circuits.vqc_params`.

### 4.3 Measurement and readout
- **Binary (BreastMNIST):** measure ⟨Z₀⟩ on qubit 0. The output logit is `scale, ⟨Z₀⟩ + bias`, with trainable scale (initial value 2.0) and bias, and the probability is the sigmoid of that logit. **26 parameters** in total.
- **Multi-class (PathMNIST):** measure ⟨Zᵢ⟩ on all 6 qubits, then `Linear(6 → 9)`, then softmax. **87 parameters** in total (24 + 63).

### 4.4 Simulation with PennyLane
Every quantum model is a **PennyLane QNode** (`qcancer/quantum_circuits.py, VQC`, a PyTorch `nn.Module` around the QNode, `interface="torch"`), so PyTorch's Adam trains the circuit weights and the classical readout together. The gates are the ones in §4.1–4.2 (`qml.RY`, `qml.RZ`, `qml.CNOT` or `qml.CZ`); the measurements are `qml.expval(qml.PauliZ(q))`, or `qml.probs` on noisy devices. A whole batch of images runs as one broadcast circuit call. `VQC.draw()` prints the circuit with `qml.draw`.

Which PennyLane device runs a circuit depends on the number of qubits and the noise (`device_name`):

| Case | Device | Gradient | Why |
|---|---|---|---|
| No noise, n ≤ 8 | `default.qubit` | backpropagation | fast, batched |
| No noise, n ≥ 10 | `lightning.qubit` (C++ statevector) | adjoint differentiation | faster from about 10 qubits |
| Noise, n ≤ 8 | `default.mixed` (exact density matrix) | backpropagation | exact noisy ⟨Z⟩ that can be trained through (noise-aware training) |
| Noise, n ≥ 10 | `qiskit.aer` through pennylane-qiskit | none (evaluation only) | a 4ⁿ density matrix no longer fits; one noisy trajectory per shot (default 1,000 shots) |

- **Finite shots** use `qml.set_shots`; they are for evaluation only (no gradients).
- **Zero-noise extrapolation** needs the folded circuit of §5.2, built with `qml.adjoint`.
- **Memory.** `default.mixed` stores 4ⁿ numbers per image, so large batches are run in chunks of about 2²⁰ numbers (256 images at 6 qubits, 16 at 8 qubits).
- **Qiskit Aer** gets the same noise model (`qiskit_noise_model`; Qiskit's depolarizing parameter is 4/3 × PennyLane's p), with `optimization_level=0` so the transpiler does not merge or move gates and change how many noisy gates run.
- **Cross-checks** (notebook §2): the noisy circuit gives the same result on `default.mixed` and on Qiskit Aer up to shot noise.
- **Parallel training.** Independent trainings and evaluations run in worker processes (`run_parallel`, spawn start method, no GPU). `QCANCER_WORKERS` sets how many; `QCANCER_WORKER_THREADS` sets the threads per worker.

### 4.5 Why simulation stops at 12 qubits
A statevector has 2ⁿ amplitudes and a density matrix 4ⁿ (268 million at 14 qubits), so the cost of simulating the circuit on a CPU doubles with every qubit, whereas a real quantum computer pays per gate. 6–12 qubits are trained and evaluated; 14 was dropped as a hardware limitation (§7.4).

---

## 5. Noise model

| Noise source | Implementation | Parameter |
|---|---|---|
| Two-qubit gate error | `qml.DepolarizingChannel(p)` on **both** qubits after each CNOT/CZ: ρ → (1 − 4p/3)ρ + (4p/3)*(I/2 ⊗ Tr_q ρ). Attached to the device with `qml.add_noise` and a `qml.NoiseModel`, so the circuit code itself is noise-free | `p` (reported as "gate error") |
| One-qubit gate error | `qml.DepolarizingChannel(p1)` after each one-qubit gate, including encoding | `p1`, default `p/10` (typical hardware ratio) |
| Readout error | `qml.BitFlip(r)` on each measured qubit just before measurement (Qiskit Aer: a `ReadoutError`). In expectation this scales ⟨Z⟩ by (1 − 2r). | `readout` |
| Shot noise | PennyLane samples N shots (`qml.set_shots`): ⟨Z⟩̂ = (n₀ − n₁) / N from the counts of 0 and 1 outcomes | `shots` (0 or None = exact) |

`with_noise(model, p, shots, p1, readout, fold)` copies a trained model and sets the noise parameters, so the same weights can be evaluated under any noise setting.

### 5.1 Device profiles (`qcancer/device_noise_profiles.py`)
These are approximate, rounded public figures (median values). They are used **only to configure the simulator**; no real hardware is accessed.

| Profile | Technology | 2-qubit error | 1-qubit error | Readout error |
|---|---|---|---|---|
| Ideal simulator | — | 0 | 0 | 0 |
| Quantinuum H2 | trapped ion | 0.12% | 0.003% | 0.15% |
| IBM Heron | superconducting | 0.30% | 0.025% | 1.2% |
| Google Willow | superconducting | 0.33% | 0.035% | 0.77% |
| IonQ Aria | trapped ion | 0.60% | 0.05% | 0.5% |
| IBM Eagle | superconducting | 0.80% | 0.03% | 1.5% |
| Early NISQ chip (~2019) | superconducting | 2.0% | 0.2% | 4.0% |

Real devices add effects that are **not** modelled: idle decoherence (T1/T2), crosstalk, and the SWAP gates needed when the CNOT ring does not match the chip's connectivity. The device results are therefore optimistic.

### 5.2 Error mitigation (`qcancer/error_mitigation.py`)
Course Chapter 5 lists readout error as a hardware noise source and readout-error mitigation and zero-noise
extrapolation (ZNE) as error-mitigation (QEM) techniques. Both work for every trained VQC (6–12 qubits, CNOT or CZ ring).
Neither uses extra qubits; both spend extra circuit runs and classical post-processing. There is no quantum
error correction (QEC): a 6-qubit circuit has no room for logical qubits.

- **Readout-error mitigation (REM).** Two calibration circuits, |0…0⟩ (no gates) and |1…1⟩ (an X gate on every
  qubit, with its own one-qubit gate noise), are measured with the same number of shots. They give, per qubit,
  e0 = P(read 1 | prepared 0) and e1 = P(read 0 | prepared 1). Every measured ⟨Z⟩ is corrected by inverting this
  2×2 confusion matrix (the tensored model): P(1)_true = (P(1)_meas − e0) / (1 − e0 − e1), ⟨Z⟩ = 1 − 2 P(1).
- **Zero-noise extrapolation (ZNE).** `VQC(fold=λ)` folds the whole circuit, U → U (U†U)^((λ−1)/2), where U† is built
  with `qml.adjoint`, so the circuit computes the same thing but runs λ times as many noisy gates (global unitary
  folding, as in Mitiq). The circuit is run at λ = 1, 3, 5, and `qml.noise.richardson_extrapolate` fits a quadratic
  and evaluates it at λ = 0 (weights 15/8, −5/4, 3/8). Folding is exact for the CNOT/CZ ring, because both gates are
  their own inverse.
- **REM + ZNE.** Readout correction is applied at every noise scale, then extrapolated (5 circuit runs).
- **Cost.** REM: 2 extra circuits. ZNE: 3× the runs, and the Richardson weights amplify shot noise about 2.3×.
  The noisy observables are cached per (model, noise, fold), so after the first request a mitigated prediction
  takes about 0.5 s.
- **Web app.** The hardware panel has an *Error mitigation* switch (None / Readout / ZNE / Both). It adds a fourth
  "Quantum, mitigated" card, a mitigated curve on the noise sweep, and a panel that shows the calibration, the
  measured ⟨Z⟩ at each noise scale and the extrapolation plot. The 6-qubit CNOT demo model also gets the mitigated
  curve. The 6–12 qubit scaling models support the same switch (card and panel) but not the curve. Their circuits are
  sampled (`default.mixed` with shots up to 8 qubits, Qiskit Aer from 10), and a request took 2–7 s on the laptop.
  For more than 8 measured qubits the readout calibration runs one wire at a time: the calibration circuits are
  product states with independent per-qubit noise, so the result is the same, and 12 qubits dropped from 38 s to 0.03 s.
- **Test-set study at 6–12 qubits (`scripts/run_error_mitigation_scaling_study.py`, 199 min).** Writes `artifacts/error_mitigation_scaling_results.pkl`. Four device profiles × none / REM / ZNE / REM + ZNE, and gate error 2% and 5% × none / ZNE, for the CNOT and CZ models of every size, at 1,000 shots, on 60 stratified test images per task and one sampling seed (a first plan of 150 images and 2 seeds would have taken over 20 h, because `default.mixed` with shots at 8 qubits costs about 2.2 s per image and ZNE run). Results: report §5.12.
- **Test-set study (`scripts/run_error_mitigation_study.py`, about 40 min).** Writes `artifacts/error_mitigation_results.pkl`, shown on the
  Results page: gate-error sweep (none vs ZNE), readout-error sweep (none vs REM), and every device profile with all
  four options, each exact and at 1,000 shots (3 sampling seeds). Besides accuracy/AUC it reports the mean
  |⟨Z⟩ − noise-free ⟨Z⟩|, the quantity mitigation is meant to reduce.

---

## 6. Classical baseline

`qcancer/core.py, MLP`: a small fully connected network on the same 6 features, sized to match the VQC's parameter count.

| Task | Architecture | Parameters | VQC parameters |
|---|---|---|---|
| BreastMNIST | 6 → 3 → 1 | 25 | 26 |
| PathMNIST | 6 → 5 → 9 | 89 | 87 |

In the scaling study the hidden width h is chosen for each n by `matched_mlp_hidden`: the one-hidden-layer MLP whose parameter count n*h + h + h*k + k is closest to the VQC's (for example 12 → 7 → 9 = 163 parameters, against 165).

Further baselines (notebook and `scripts/train_scaling_6to12_qubit_models.py`): **logistic regression** on the same n features (class-balanced for BreastMNIST), the **majority class** (notebook Part A), and **logistic regression on all 512 features** (notebook Part B). The last one shows how much accuracy the compression to 6 numbers costs.

---

## 7. Training

`qcancer/core.py, train_model`, driven by `scripts/train_main_6qubit_models.py` (the loop is plain PyTorch; only the forward pass of the quantum model is a PennyLane QNode).

| Setting | BreastMNIST | PathMNIST |
|---|---|---|
| Optimizer | Adam | Adam |
| Learning rate | 0.05 (VQC), 0.01 (MLP) | 0.05 (VQC), 0.01 (MLP) |
| Loss | BCE with logits, class-weighted | Cross-entropy |
| Batch size | 32 | 512 (ideal models), 32 (noise-aware models: noisy backpropagation keeps every density matrix) |
| Max epochs | 60 | 30 (15 for noise-aware models) |
| Early stopping | patience 10 on validation loss, best weights restored | same |
| Seeds | 5; the model with the **lowest validation loss** is kept | 1 (seed 0) |

**Model selection never looks at the test set.** The test set is used only for the final metrics.

### 7.1 Noise-aware training
Extra VQCs are trained *with* gate noise switched on in the simulator, so the learned weights and readout are calibrated for the shrunken ⟨Z⟩ values:
- BreastMNIST: p ∈ {0.5%, 1%, 2%, 5%}
- PathMNIST: p ∈ {1%, 2%, 5%}

At inference, the web app and the study use the noise-aware model whose training level is **closest** to the target noise level.

### 7.2 Noise/shots study (`run_study`)
- Gate error grid: **0, 0.1%, 0.2%, 0.5%, 1%, 2%, 5%, 10%**
- Shots grid: **100, 1,000, 10,000, exact**
- Every finite-shot point is averaged over **3 sampling seeds**.
- Every device profile is evaluated at 1,000 shots and exact, for the trained-ideal model and for the nearest noise-aware model.
- In total: 96 grid points for BreastMNIST and 80 for PathMNIST, plus 7 device profiles per task. PathMNIST is evaluated on a stratified subset of 300 test images (`--study-n-test`); BreastMNIST on all 156.

### 7.3 Metrics
- Binary: accuracy, balanced accuracy, sensitivity, specificity, F1, **ROC-AUC**
- Multi-class: accuracy, balanced accuracy, macro-F1, **macro one-vs-rest AUC**

### 7.4 Qubit-scaling run (`scripts/train_scaling_6to12_qubit_models.py`)
| Setting | Value |
|---|---|
| Qubits | 6, 8, 10, 12 (PCA re-fitted with n components each time); 14 is not trained (hardware limitation, below) |
| Models per n | logistic regression, size-matched MLP, VQC with CNOT ring, VQC with CZ ring (PennyLane `VQC`) |
| Seeds | 3 (BreastMNIST), 1 (PathMNIST); the lowest-validation-loss model at each n is saved for the app |
| PathMNIST data | the full 89,996 / 10,004 / 7,180, batch size 128, at most 30 epochs |
| Noise runs | trained-ideal VQCs at p ∈ {0, 0.5, 1, 2}%, 200 shots, n = 6–12 (`default.mixed` up to 8 qubits, Qiskit Aer from 10, one noisy trajectory per shot); all 156 breast test images and a stratified subset of 1,000 PathMNIST test images |
| Output | `artifacts/scaling_6to12_qubit_models.pkl` (runs, noise rows, PCA variance, models), log in `artifacts/log_train_scaling_6to12_qubit_models.txt` |

The notebook's Part C does not train anything itself: it loads this script's output, so `C1_*.csv`, `C2_*.csv`, Figures 6–7, the web app and the report all use the same models. `--import-notebook results` does the reverse and loads the notebook CSVs into the Results page without training.

**Why 12 qubits is the limit.** The simulation cost doubles with every qubit. One training epoch over the 90,000 PathMNIST images takes about 17 min at 12 qubits and about 2.6 h at 14 (one worker thread, `lightning.qubit`), so a 14-qubit model would need about 80 h. This is a limit of simulating the circuit on a CPU; on a quantum computer the cost grows with the number of gates, not exponentially with the qubits. The app greys out the 14-qubit button for this reason.

### 7.5 Run time
On an AMD Ryzen 7 4800H (8 cores, 16 threads), 16 GB RAM, with 2–5 worker processes of 1–3 threads each (the GPU is not used for the circuits):
- `scripts/train_scaling_6to12_qubit_models.py`: **537.5 minutes (9.0 h)**. PathMNIST VQCs per run: about 13 min at 6 qubits and 7.9 h (CNOT) or 4.9 h (CZ) at 12.
- Final notebook: about **13 hours**, of which most is noise-aware training on `default.mixed` (12 BreastMNIST circuits took 345 min) and the PathMNIST comparison (VQC runs of 25–33 min, three seeds). These runs shared the CPU with other jobs, so times are an upper bound.
- `scripts/train_main_6qubit_models.py`: BreastMNIST stage about 65 min (18 models in 58 min, study 6 min). PathMNIST stage **1,753.8 minutes (29.2 h)**: the ideal VQC finished after 25 min, and the three noise-aware VQCs (`default.mixed`, batch size 32, 15 epochs on all 89,996 images) after 28.6–28.9 h each, running in parallel (5 workers × 3 threads) while sharing the CPU with the notebook run. The noise study took 11.5 min.

---

## 8. Step-by-step simulator for visualisation (`qcancer/circuit_lab_simulator.py`)

`qcancer/circuit_lab_simulator.py` runs the circuit one column of gates at a time and records a snapshot after each step. It is used only by the **Circuit Lab** page:
- the **Bloch vector** of each qubit, from its reduced density matrix
- the **von Neumann entropy** of each qubit, which measures entanglement with the rest
- the pairwise **mutual information** between qubits, shown as the entanglement web
- the basis-state probabilities (histogram) and the register **purity**
- the measurement: sampled shots, readout bit flips, and estimated ⟨Z⟩

Supported gates are RY, RZ, RX, H, X, CNOT and CZ, on up to 12 qubits. The classifier's columns come from the same reusable blocks the trained model is built from (`encoding_block`, `rotation_block`, `entangling_ring`, `variational_layer`, `classifier_columns` in `qcancer/quantum_circuits.py`), so any qubit count and either ring is drawn and simulated without circuit-specific code; the Lab animates the circuit chosen on the Classify page.

The simulation is PennyLane's: one circuit with a `qml.Snapshot` after every column, then `qml.math` functions on the one- and two-qubit reduced states of each snapshot. Without gate noise it runs on `default.qubit` (state vector, any size). With gate noise it runs on `default.mixed` up to 8 qubits; at 10–12 qubits an exact noisy run would need 4ⁿ numbers per step (about 13 s at 10 qubits and 3.5 min at 12 on our CPU), so the steps are shown noise-free and the measurement shots are sampled with gate noise on `qiskit.aer`. It uses the same noise model as the trained models.

---

## 9. Web application

### 9.1 Backend: `app.py` (FastAPI + Uvicorn)
`qcancer/inference_service.py` loads `artifacts/main_6qubit_models.pkl` (pipeline, MLP, VQC and noise-aware VQC weights, metrics, study results, device list), the test sets, and, if it exists, `artifacts/scaling_6to12_qubit_models.pkl` (6–12 qubit models and scaling results). For the noisy prediction it picks the noise-aware model trained at the level closest to the chosen gate error (`Task.pick_model`).

| Endpoint | Purpose |
|---|---|
| `GET /` | The web app (`web/index.html`) |
| `GET /api/meta` | Tasks, classes, metrics, study results, device profiles, scaling results |
| `GET /api/samples` | Random test images, optionally filtered by class, with true labels |
| `GET /api/test-image/{task}/{i}` | One test image as PNG |
| `POST /api/classify` | Classify an uploaded image |
| `POST /api/classify-test` | Classify a test image, returning true label, all predictions and a circuit trace |
| `POST /api/run` | Run the model on given features with chosen noise, readout, shots and model |
| `POST /api/scaling` | One image through the 6–12 qubit models (CNOT and CZ ring, ideal and noisy), or the full prediction of one chosen size and ring |
| `POST /api/simulate` | Step-by-step simulation of any small circuit (Lab presets) |

### 9.2 Frontend: `web/` (vanilla JavaScript ES modules, no framework)
| Page | What it shows |
|---|---|
| **Classify** | Image gallery with true labels, a class filter and shuffle; upload; hardware panel (device profile, gate error, readout error, shots, trained-ideal vs noise-aware model); predictions of classical, quantum-ideal and quantum-noisy models with ✓/✗ and a running score; per-image accuracy-vs-noise sweep; feature table (z → θ). **Circuit size** selector (6–12 qubits, CNOT or CZ ring, needs `scripts/train_scaling_6to12_qubit_models.py`) and a "same image, more qubits" table |
| **Circuit Lab** | Animated step-by-step circuit with play/step controls; draggable **Bloch spheres** (canvas); probability histogram; **entanglement web** (SVG); plain-language explanation of each step; shot-by-shot measurement panel with readout flips and the readout equation. Sources: your image, feature sliders, or 7 teaching presets (superposition, phase & interference, CNOT with control 0, CNOT with control 1, Bell pair, GHZ state, mini classifier). Links such as `/#lab?preset=bell&step=2` open a given step. It animates the 6-qubit CNOT demo model |
| **Results** | Test metrics; device-profile bars against the ideal reference; accuracy/AUC vs gate error (trained ideal vs noise-aware); noise × shots heatmap; **More qubits**: accuracy vs qubit count, cost, noise vs qubit count, and why the CNOT and CZ rings differ |

The design is minimal (Public Sans font, light/dark themes, a colour-blind-checked chart palette), uses no front-end libraries, and is responsive.

### 9.3 Deployment
- Local: `uv run python app.py --port 8000` → `http://127.0.0.1:8000` (`--host` to listen on another interface)
- Public demo (optional): a tunnel such as **ngrok** to port 8000. This is not part of the repository.

---

## 10. Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.12.11 (`requires-python >=3.11,<3.13`) |
| Environment / packaging | **uv** (`pyproject.toml`, `uv.lock`), PyTorch CUDA 12.4 wheel index |
| Deep learning | **PyTorch 2.6.0** (CUDA 12.4), **torchvision 0.21.0** (ResNet18) |
| Quantum | **PennyLane 0.45.1** for every quantum model: `default.qubit`, `lightning.qubit` (pennylane-lightning 0.45.0), `default.mixed`, and **Qiskit Aer 0.17.2** through **pennylane-qiskit 0.45.1** (qiskit 2.6.2) for large noisy circuits |
| Data | **MedMNIST 3.0.2** (BreastMNIST, PathMNIST), NumPy 2.5, pandas 3.1, SciPy 1.18, Pillow 13 |
| Classical ML | **scikit-learn 1.9.1** (StandardScaler, PCA, LogisticRegression, metrics, stratified split) |
| Plots (notebooks) | Matplotlib 3.11 |
| Backend | **FastAPI 0.165** + Uvicorn 0.54 |
| Frontend | HTML, CSS, vanilla JavaScript (ES modules), Canvas 2D, SVG |
| Notebooks | JupyterLab (Google Colab also works) |
| Sharing | ngrok (optional); Hugging Face Spaces (`deploy/`) |
| Hardware | AMD Ryzen 7 4800H (8 cores, 16 threads) and 16 GB RAM run every quantum simulation; the NVIDIA GTX 1650 (4 GB) is used only for ResNet18 feature extraction; Linux |

---

## 11. Repository map

```
project/
├── README.md
├── pyproject.toml, uv.lock   dependencies (uv)
├── app.py                    web app entry point (FastAPI server)
├── qcancer/                  core Python package
│   ├── quantum_circuits.py   the PennyLane circuit, noise models, device choice, the VQC class (PyTorch module around a QNode)
│   ├── core.py               feature extractor, PCA pipeline, MLP, training loop, parallel worker processes, metrics
│   ├── circuit_lab_simulator.py                step-by-step PennyLane run for the Circuit Lab (qml.Snapshot)
│   ├── ood.py                input check: refuses images unlike the training data
│   ├── device_noise_profiles.py            device noise profiles
│   ├── error_mitigation.py         readout-error mitigation and zero-noise extrapolation (gate folding + Richardson)
│   └── inference_service.py            model loading and inference used by the web API
├── web/                      frontend: index.html, css/style.css, js/ (main, lab, bloch, circuit, charts, study, scaling, explain, presets, api, util)
├── scripts/                  training and studies for the web app
│   ├── train_main_6qubit_models.py         6-qubit models + noise/shots/device study → artifacts/main_6qubit_models.pkl
│   ├── train_scaling_6to12_qubit_models.py      6–12 qubit models + scaling study → artifacts/scaling_6to12_qubit_models.pkl
│   ├── fit_ood_detector.py                      input check (out-of-distribution detector) → artifacts/ood_detectors.pkl
│   ├── compare_breast_resolution.py             BreastMNIST at 28/64/128/224 pixels (~4 min) → results/E1_breast_resolution.csv (report §4.2.1)
│   ├── compare_breast_resolution_crossval.py    the same on all 780 images, 5-fold CV (~15 min) → results/E2_breast_resolution_crossval*.csv
│   ├── reproduce_all.sh                         runs every step in order
│   ├── run_error_mitigation_study.py   error-mitigation test-set study (6 qubits) → artifacts/error_mitigation_results.pkl
│   └── run_error_mitigation_scaling_study.py   same at 6–12 qubits → artifacts/error_mitigation_scaling_results.pkl
├── artifacts/                trained models used by the app: *_bundle.pkl, test_images_*.npz, training logs, example_upload_images/
├── tests/                    pytest: circuit structure, device routing, noise-free equivalence, folding, mitigation, Circuit Lab, OOD (`uv run --group dev pytest -q`)
├── notebooks/
│   └── quantum_cancer_classification.ipynb   the experiments of the report (Parts A–D)
├── results/                  notebook outputs: locked_config.csv, A1–C2 CSV tables, figures/ (Figures 1–7), demo_examples/
├── docs/
│   ├── report.md             full report
│   ├── implementation.md     this document
│   ├── infographic.md        text for the one-page infographic
│   ├── figures/              circuit diagrams (make_circuits.py checks each drawing against the PennyLane circuit)
│   ├── proposal/             project proposal PDFs
│   └── references/           reference papers
└── deploy/                   Hugging Face Space (space_entry.py, build_space.sh)
```

## 12. Reproducing

```bash
uv sync                                                   # create .venv and install dependencies
uv run python scripts/train_main_6qubit_models.py         # 6-qubit models + noise/device study → artifacts/main_6qubit_models.pkl (hours on a CPU, see §7.5)
uv run python scripts/train_scaling_6to12_qubit_models.py # 6–12 qubit models + scaling study, about 9 h on a laptop CPU → artifacts/scaling_6to12_qubit_models.pkl
uv run python scripts/run_error_mitigation_study.py       # about 40 min → artifacts/error_mitigation_results.pkl
uv run python scripts/run_error_mitigation_scaling_study.py   # about 3.3 h → artifacts/error_mitigation_scaling_results.pkl
uv run python scripts/fit_ood_detector.py                 # about 2 min → artifacts/ood_detectors.pkl (the input check)
uv run python scripts/compare_breast_resolution.py        # about 4 min → results/E1_breast_resolution.csv
uv run python scripts/compare_breast_resolution_crossval.py   # about 15 min → results/E2_breast_resolution_crossval*.csv
uv run --group dev pytest -q                              # 20 fast checks, a few seconds
./scripts/reproduce_all.sh                                # all of the above plus the notebook, in order
uv run python app.py --port 8000                          # open http://127.0.0.1:8000
```

The notebook runs locally as-is (`uv run jupyter lab`); see the README for the Colab-vs-local notes.
