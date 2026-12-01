---
title: Quantum Cancer Classifier
emoji: ⚛️
colorFrom: indigo
colorTo: pink
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
python_version: "3.12"
short_description: Hybrid ResNet18 + PennyLane quantum cancer classifier
pinned: false
---

Hybrid quantum-classical classifier (ResNet18 features → PCA → variational quantum circuit built with
PennyLane) on BreastMNIST and PathMNIST. Pick a test image or upload your own, compare classical, ideal-quantum
and noisy-quantum predictions, and step through the circuit in the Circuit Lab.

Inference only: the models were trained offline and are loaded from `artifacts/`. All quantum results come from
simulators, not real quantum hardware. Research demo, not a diagnostic tool.

The Space runs on ZeroGPU only because that is the free tier. No GPU is used: every circuit is simulated on the CPU.
