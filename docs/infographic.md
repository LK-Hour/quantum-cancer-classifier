sa# How We Trained a Quantum Classifier for Cancer Images

**Hybrid quantum–classical machine learning, Quantum Computing course project, CADT (Year 4, Term 1)**

> **Layout brief for the infographic:** one landscape A4 page (297 × 210 mm). It reads left to right as a 4-step pipeline: **① Data → ② Classical feature extraction → ③ Quantum circuit and training (the largest, central panel) → ④ Results.** A narrow title band runs across the top and a takeaways band across the bottom. Keep the text short and let numbers, arrows and a circuit diagram carry the story.

---

## Title band

**Can a small quantum circuit learn to recognise cancer in medical images, and how does hardware noise affect it?**
A 6-qubit circuit with only 26 trainable numbers, compared fairly with a classical neural network of the same size.

---

## ① Data: two medical image datasets (MedMNIST)

| | Breast ultrasound | Colorectal tissue |
|---|---|---|
| Task | malignant vs normal/benign (2 classes) | 9 tissue types, including cancer |
| Images (train / val / test) | 546 / 78 / 156 | 89,996 / 10,004 / 7,180 |
| Image | grayscale, 224 × 224 | colour, 28 × 28 |

The official splits are used. The test set is never used during training.

---

## ② Classical feature extraction: from an image to a few numbers

1. **ResNet18** (pretrained on ImageNet, **frozen**) reads the image and outputs **512 numbers** (features).
2. **Standardise** the 512 numbers so that none dominates just because of its scale.
3. **PCA** keeps the **6 directions** along which images differ most, one per qubit. Each image becomes 6 scores. These keep **35%** (BreastMNIST) and **39%** (PathMNIST) of the information.
4. **Standardise again**, so every score has a similar spread. Without this, most angles would end up stuck near ±90°.
5. Everything is fitted on training images only.

*Why compress?* With angle encoding, each qubit holds one number. 512 qubits are impossible to simulate, and far too many for today's chips.

```
512 features ─► standardise ─► PCA (512 → 6) ─► standardise ─► z₀ … z₅ ─► θ = (π/2)*tanh(z) ─► one RY(θ) per qubit
```

---

## ③ The quantum part: circuit and training loop (central panel)

### Step 3a: Encoding (data → qubits)
- All 6 qubits start in |0⟩ (the north pole of the Bloch sphere).
- Each feature z becomes a rotation angle **θ = (π/2)*tanh(z)**, applied with an **RY(θ)** gate. An average image (z = 0) leaves the qubit at |0⟩. The angle stays within ±90°, so very large and very small values can never land on the same state.
- Each qubit's arrow tilts to its own angle and the qubit is now in **superposition**.

### Step 3b: Variational layers (the trainable part), repeated ×2
- **RY(w) and RZ(w) on every qubit.** These rotation angles w are the **trainable weights**, the quantum version of neural-network weights.
- **CNOT ring 0→1→2→3→4→5→0.** It links the qubits so they share information: **entanglement**.

```
q0 ─RY(θ0)─┤RY RZ├─●─────────X─┤RY RZ├─ CNOT ring ─[Measure ⟨Z⟩]
q1 ─RY(θ1)─┤RY RZ├─X─●───────┼─┤RY RZ├─    …
q2 ─RY(θ2)─┤RY RZ├───X─●─────┼─┤RY RZ├─    …
q3 ─RY(θ3)─┤RY RZ├─────X─●───┼─┤RY RZ├─    …
q4 ─RY(θ4)─┤RY RZ├───────X─●─┼─┤RY RZ├─    …
q5 ─RY(θ5)─┤RY RZ├─────────X─●─┤RY RZ├─    …
   encode    layer 1             layer 2
```

### Step 3c: Measurement → prediction
- Measure **⟨Z⟩ = P(0) − P(1)**, a value between −1 and +1, averaged over many runs (**shots**).
- **Breast:** measure qubit 0. Then **sigmoid(scale, ⟨Z₀⟩ + bias)** gives the probability of malignant. **26 parameters** in total.
- **PathMNIST:** measure all 6 qubits, then a small linear layer turns them into **9 class scores**. **87 parameters** in total.

### Step 3d: The training loop
1. **Forward:** a batch of images goes through features → angles → circuit → ⟨Z⟩ → prediction.
2. **Loss:** class-weighted cross-entropy (BreastMNIST) or cross-entropy (PathMNIST).
3. **Backward:** gradients flow through the simulated circuit (PennyLane's backpropagation, or adjoint differentiation for 10+ qubits). Real hardware would use the parameter-shift rule.
4. **Update:** the **Adam** optimiser adjusts the rotation angles (learning rate 0.05).
5. **Repeat** for up to 60 epochs (BreastMNIST) or 30 (PathMNIST). **Stop early** when the validation loss stops improving for 10 epochs.
6. **Pick the best model (breast):** train with 5 random seeds and keep the one with the lowest validation loss.

### Step 3e: Training with noise (noise-aware training)
- Real quantum chips make errors, so we simulate three kinds: **gate error** (each gate scrambles a qubit with probability p), **readout error** (0 ↔ 1 flips) and **shot noise** (a finite number of runs).
- **Noise-aware models** are trained with the noise switched on, so they learn to expect it.
- **Simulator:** **PennyLane** for every quantum model (its exact density-matrix simulator for noisy training, Qiskit Aer for large noisy circuits). No hand-written simulator.

### Fair comparison
A **classical MLP with the same inputs and size**: 25 vs 26 parameters (BreastMNIST) and 89 vs 87 (PathMNIST).

---

## ④ Results

### Result 1: quantum vs classical (6 qubits, test set)
| | Classical MLP | Quantum circuit |
|---|---|---|
| Breast AUC | **0.868** | 0.843 |
| Breast accuracy | **82.1%** | 75.6% |
| PathMNIST macro-AUC | **0.933** | 0.912 |
| PathMNIST accuracy | **67.2%** | 63.8% |

**The quantum circuit learns both tasks well, but does not beat the same-size classical model.** On breast, the gap is within the uncertainty: over 10 seeds the AUC difference is −0.033, with a 95% interval of [−0.104, +0.033].

### Result 2: noise destroys accuracy, and noise-aware training wins it back (PathMNIST, 1,000 shots)
| Gate error | 0% | 1% | 2% | 5% |
|---|---|---|---|---|
| Trained on a perfect simulator | 67.7% | 62.2% | 59.0% | **43.7%** |
| Noise-aware model | — | 64.7% | 64.7% | **62.9%** |

On a simulated **2019-era chip**, accuracy is 57.6%; the noise-aware model reaches **64.1%**. On simulated **2024–25 chips** (IBM Heron, Google Willow, Quantinuum H2), the loss is only **about 1 point**. *These are simulations using published error rates, not runs on real hardware.*

### Result 3: more qubits = more features = better accuracy (PathMNIST, full training set)
| Qubits | 6 | 8 | 10 | 12 |
|---|---|---|---|---|
| Image information kept by PCA | 39% | 44% | 47% | 50% |
| Quantum accuracy (CNOT ring) | 62.0% | 65.2% | 68.4% | **68.8%** |
| Classical MLP accuracy | 68.3% | 69.6% | 73.6% | 74.4% |

Going from 6 to 12 qubits adds **+7 points** of accuracy, and the classical model gains about as much, so the gain comes from seeing more of the image. The macro-AUC gap to classical shrinks from **0.027 to 0.020**. Each extra qubit doubles the simulation cost: training one 12-qubit model takes about 8 hours, against 13 minutes at 6 qubits. 14 qubits would take about 80 hours, so it is out of reach for our laptop (a hardware limitation of the simulation, not of the method).

### Result 4: circuit design decides noise robustness (PathMNIST, 2% gate error, 200 shots)
| Qubits | 6 | 8 | 10 | 12 |
|---|---|---|---|---|
| CNOT ring | 51.8% | 55.0% | 46.4% | **44.6%** |
| CZ ring | 64.0% | 64.0% | 67.3% | 67.1% |

- **CNOT ring:** every output depends on every qubit. That makes it powerful, but every gate error can reach the result, so bigger circuits get worse under noise.
- **CZ ring:** each output depends on only a few nearby qubits. That makes it robust: it barely changes with noise. The cost: the breast circuit reads only qubit 0, so with a CZ ring it sees just 3 of the features, and its AUC is only about 0.68.

---

## Takeaways band (bottom)

1. ✅ **A small quantum circuit can learn real medical image classification**: AUC 0.84 on breast ultrasound and 0.91 on 9-class PathMNIST.
2. ⚖️ **No quantum advantage:** a classical model of the same size is still slightly better.
3. ⚠️ **Noise is the main enemy.** Accuracy falls quickly above about 1% gate error.
4. 🛡️ **Noise-aware training is a cheap, strong fix**: at 5% error, 44% → 63%.
5. 📈 **More qubits help**: 6 → 12 qubits gives +7 points. The cost is a simulation that doubles with every qubit.
6. 🔗 **Circuit design matters:** CZ-ring circuits stay robust under noise as they grow; CNOT-ring circuits do not.

*Footnote: all results come from simulations, using published device error rates. This is a research demo, not a diagnostic tool.*

---

## Key terms (small glossary box, optional)

- **Qubit:** can be 0, 1, or a mix of both (superposition).
- **Angle encoding:** a data value becomes a rotation angle.
- **Variational circuit:** a quantum circuit with trainable angles.
- **CNOT / CZ:** two-qubit gates that create entanglement.
- **⟨Z⟩:** the average measurement result, between −1 and +1.
- **Shots:** how many times the circuit is run.
- **Gate error:** the chance that a gate scrambles a qubit.
