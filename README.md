# Quantum Cancer Classification (Hybrid VQC)

Hybrid quantum-classical classifiers for medical images: ResNet18 features → PCA → variational quantum
circuit (6–12 qubits), benchmarked against classical baselines on BreastMNIST (2 classes) and PathMNIST
(9 classes of tissue type). Includes an interactive web app with a step-by-step circuit visualiser.

**Quantum stack:** every circuit is built, trained and run with **[PennyLane](https://pennylane.ai)**, and
large noisy circuits run on **Qiskit Aer** through `pennylane-qiskit`.

| What | PennyLane / Qiskit |
|---|---|
| Circuit | `qml.QNode` with `qml.RY`, `qml.RZ`, `qml.CNOT` / `qml.CZ`, measured with `qml.expval(qml.PauliZ)` / `qml.probs` |
| Training (ideal) | `default.qubit` (backpropagation) up to 8 qubits, `lightning.qubit` (adjoint) from 10, PyTorch interface |
| Noise model | `qml.NoiseModel` + `qml.add_noise`: `qml.DepolarizingChannel` after every gate, `qml.BitFlip` readout error |
| Noise-aware training | `default.mixed` (exact density matrix, differentiable) |
| Noisy 10–12 qubit circuits | `qiskit.aer` with an equivalent Qiskit noise model, one sampled trajectory per shot |
| Error mitigation | calibration circuits, global folding with `qml.adjoint`, `qml.noise.richardson_extrapolate` |
| Circuit Lab | `default.qubit` (no gate noise, any size) or `default.mixed` (gate noise, ≤ 8 qubits) + `qml.Snapshot`, `qml.math.reduce_statevector` / `reduce_dm` / `vn_entropy` / `mutual_info` / `purity`, `qml.sample` (`qiskit.aer` for noisy shots at 10–12 qubits) |

## Project structure

```
project/
├── README.md
├── pyproject.toml, uv.lock   dependencies (uv)
├── app.py                    web app entry point (FastAPI server)
├── qcancer/                  core Python package
│   ├── quantum_circuits.py   the PennyLane circuit, noise models, device choice, VQC model
│   ├── core.py               features, PCA, classical baselines, (parallel) training, metrics
│   ├── error_mitigation.py   readout-error mitigation and zero-noise extrapolation
│   ├── circuit_lab_simulator.py  step-by-step runs for the Circuit Lab
│   ├── device_noise_profiles.py  approximate error rates of real devices
│   ├── ood.py                input check: rejects images unlike the training data (e.g. a photo of a dog)
│   └── inference_service.py  model loading and predictions for the web API
├── web/                      frontend (plain HTML/CSS/JS, no build step)
├── scripts/                  training and studies that produce the models and results
│   ├── reproduce_all.sh      runs everything below in order
│   ├── train_main_6qubit_models.py
│   ├── train_scaling_6to12_qubit_models.py
│   ├── run_error_mitigation_study.py
│   ├── run_error_mitigation_scaling_study.py
│   ├── compare_breast_resolution.py   BreastMNIST at 28/64/128/224 px on our pipeline (~4 min)
│   ├── compare_breast_resolution_crossval.py   the same on all 780 images, 5-fold cross-validation (~15 min)
│   └── fit_ood_detector.py   fits and tests the input check
├── artifacts/                trained models, test sets and training logs
├── tests/                    fast pytest checks of the PennyLane circuits, noise, mitigation and OOD check
├── notebooks/
│   └── quantum_cancer_classification.ipynb   all experiments of the report
├── results/                  notebook outputs: CSV tables, figures/ (Figures 1–7), demo_examples/
├── docs/
│   ├── report.md             full report: methods and every result
│   ├── implementation.md     how the code is built
│   ├── infographic.md        text for the one-page infographic
│   ├── figures/              circuit diagrams (checked against the PennyLane circuit)
│   ├── proposal/             project proposal
│   └── references/           reference papers
└── deploy/                   Hugging Face Spaces deployment
```

Start with [`docs/report.md`](docs/report.md) for the results and [`docs/implementation.md`](docs/implementation.md) for the code.

## Quick start

```bash
uv sync                                                   # creates .venv (Python 3.12, PyTorch, PennyLane, Qiskit)
uv run python app.py                                      # open http://127.0.0.1:8000
```

The trained models are already in `artifacts/`, so the app runs without training. `uv run --group dev pytest -q` runs the 20 fast checks in `tests/` (a few seconds).

## Reproducing

```bash
./scripts/reproduce_all.sh                                # everything below, in order (~12-16 h on a CPU)

uv run python scripts/train_main_6qubit_models.py         # 6-qubit app models + noise/shots/device study
uv run python scripts/train_scaling_6to12_qubit_models.py # 6–12 qubit models + qubit-scaling study
uv run python scripts/run_error_mitigation_study.py       # error-mitigation study
uv run python scripts/run_error_mitigation_scaling_study.py   # same at 6–12 qubits (~3.3 h)
uv run python scripts/compare_breast_resolution.py        # BreastMNIST resolution check (~4 min) → results/E1_breast_resolution.csv
uv run python scripts/compare_breast_resolution_crossval.py   # same on all 780 images (~15 min) → results/E2_*.csv
uv run jupyter lab                                        # run notebooks/quantum_cancer_classification.ipynb → results/
```

PennyLane simulates on the CPU, and noisy simulation (`default.mixed`) is the slow part; the simulation cost doubles with
every qubit, which is why the scaling study stops at 12 qubits (hardware limitation). Independent trainings and
evaluations run in parallel worker processes: `QCANCER_WORKERS` sets how many (default: CPU cores − 2, at most 8, at
most one per ~1.2 GB of free memory). Spare cores become extra threads per worker (`QCANCER_WORKER_THREADS`, default: cores ÷ workers, at
most 3; a noisy training batch is ~1.5× faster with 3 threads). ResNet18 feature extraction uses the GPU when there is one.

**What the scripts produce**

- `train_main_6qubit_models.py` → `artifacts/main_6qubit_models.pkl`. Trains the classical MLP and the 6-qubit VQC
  (BreastMNIST: best of 5 seeds by validation loss; PathMNIST: full ~90k training images), **noise-aware** VQCs trained
  on PennyLane's noisy simulator (BreastMNIST 0.5/1/2/5 %, PathMNIST 1/2/5 % on a 3,000-image subset), then evaluates every
  quantum model over gate error × shots and under **device-like noise profiles** (`qcancer/device_noise_profiles.py`:
  approximate public error rates for Quantinuum H2, IBM Heron, Google Willow, IonQ Aria, IBM Eagle and an early NISQ
  chip). These are simulations with each device's error rates, not runs on real hardware.
- `train_scaling_6to12_qubit_models.py` → `artifacts/scaling_6to12_qubit_models.pkl`. The notebook's Part C: models with
  6, 8, 10 and 12 qubits. At each size it trains logistic regression, a size-matched MLP and the VQC with a CNOT ring
  and a CZ ring, then runs the VQCs under gate noise (200 shots, up to 12 qubits). **14 qubits is left out as a hardware
  limitation:** on the full PathMNIST dataset one training epoch of a 14-qubit circuit takes ~2.6 h on our CPU (12 qubits:
  ~17 min), because every extra qubit doubles the simulation cost, so 30 epochs would take days per model.
- `run_error_mitigation_study.py` → `artifacts/error_mitigation_results.pkl`. Error mitigation on the test set.
- `run_error_mitigation_scaling_study.py` → `artifacts/error_mitigation_scaling_results.pkl`. The same at 6–12 qubits.
- The notebook writes the report's tables and Figures 1–7 to `results/` (Part C loads the scaling script's results).

## Input check (out-of-distribution images)

A classifier always answers with one of its classes, even for a photo of a dog. Before any prediction the app checks
whether the image looks like the dataset it was trained on (`qcancer/ood.py`, fitted by `scripts/fit_ood_detector.py`
→ `artifacts/ood_detectors.pkl`):

- **Image features:** Mahalanobis distance of the 512 ResNet18 features from the training images (Ledoit-Wolf
  covariance); threshold = 99.5th percentile of the validation images.
- **Colour** (PathMNIST): distance of simple colour statistics from H&E-stained training patches; used on its own only
  when the colours are clearly wrong, because stain colours vary between hospitals.
- **Greyscale** (breast): ultrasound images have no colour, so a clearly coloured upload is rejected.

If the check fails, the app shows why and withholds every prediction (a "show anyway" button reveals it, marked as
unreliable). Rejection rates from `fit_ood_detector.py`:

| Input | BreastMNIST model | PathMNIST model |
|---|---|---|
| Real test images (should pass) | 0.6% rejected | 2.4% rejected |
| The other dataset's images | 100% | 100% |
| Natural photos (cat, people, objects, textures, retina, stained slide, …) | 100% | 100% |
| Icons and logos | 100% | 100% |
| Synthetic images (noise, colours, patterns) | 100% | 93% |

This lowers the risk of confident nonsense on unrelated images; it is not a guarantee, and the project is not a
diagnostic tool.

## Web app

- **Classify**: pick a test-set image (true label shown, filter by class, shuffle) or upload your own. Classical,
  ideal-quantum and noisy-quantum predictions side by side, each marked correct / wrong, plus a running score. Hardware
  panel: device profile, gate error, readout error, shots, trained-ideal vs noise-aware model.
  **Circuit size**: pick 6/8/10/12 qubits and a CNOT or CZ ring (6 qubits + CNOT is the main model and the only one with
  noise-aware variants; the Circuit Lab animates whichever circuit is picked). **Same image, more qubits**: the image's prediction
  from every 6–12 qubit model, ideal and on the current hardware settings.
- **Error mitigation** (6–12 qubit models; `qcancer/error_mitigation.py`): readout-error mitigation (calibration circuits,
  confusion-matrix inversion) and zero-noise extrapolation (folding at 1×/3×/5× noise, Richardson extrapolation),
  or both. No error correction (a 6-qubit circuit has no room for logical qubits).
- **Circuit Lab**: step-by-step animation of the trained circuit: circuit diagram, Bloch spheres, entanglement web,
  outcome histogram, measurement shots (incl. readout flips) and the readout equation. Also feature sliders and
  9 teaching presets (including CZ). Links like `/#lab?preset=bell&step=2` open a given step.
- **Results**: test metrics; ideal simulator vs device profiles; trained-ideal vs noise-aware under gate noise;
  accuracy heatmap over gate error × shots; accuracy, cost and noise vs qubit count, and why the CNOT and CZ rings differ.

## Deployment

`deploy/` holds the Hugging Face Space. `./deploy/build_space.sh` assembles a self-contained `deploy/space/` folder
and `hf upload <user>/<space> deploy/space . --repo-type space` publishes it. The Space uses the Gradio SDK on the free
ZeroGPU tier (Docker Spaces need a paid plan): `deploy/space_entry.py` serves our FastAPI app next to a no-op
`@spaces.GPU` placeholder, and nothing runs on a GPU. Noisy 10–12 qubit predictions use at most 1,000 Qiskit Aer
shots (`QCANCER_AER_MAX_SHOTS`).

Live demo: https://huggingface.co/spaces/LK-Hour06/quantum-cancer-classifier

## Notes

- MedMNIST datasets download on first run to `~/.medmnist/`.
- The GTX 1650 has 4 GB VRAM: if ResNet18 feature extraction runs out of memory, lower `batch_size` in
  `FeatureExtractor.__call__` (`qcancer/core.py`).

## AI Acknowledgment

The students acknowledge the use of ChatGPT and Claude Opus 5.5 to assist with literature review, draft report
schema, and exploring possible project topics in quantum machine learning for medical image classification. The
prompts used are “Give us 10 topics project related to quantum computing and machine learning then give us
step-by-step implementation for the project divided between 5 members” and “Draw the project system architecture
and explanation”. The output from these prompts was used to help us organize the project workflow according to the
timeline and skill set between the members.

For the code, AI assisted only with supporting technical understanding, creating the web application interface, and
explaining programming-related concepts, mostly related to the quantum part (circuit design, error mitigation, etc.).
We also used Claude Code to write commit messages and push changes to GitHub. We designed and wrote the core quantum
circuits, variational layers, encoding, noise models, training logic and evaluation pipelines ourselves, then
reviewed, tested, and verified all AI-assisted parts.

While the students acknowledge the usage of AI, the students maintain that they, Loem Kimhour, Lorn Thornpunleu,
Panha VirakTitya, Luy Virak, and Ly Kimkheng, are the sole creators of this work and take full responsibility for the
content therein, as outlined in CADT policies.
