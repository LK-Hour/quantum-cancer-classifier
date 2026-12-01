#!/usr/bin/env bash
# Assemble a clean, self-contained Hugging Face Space folder in deploy/space/
# (Gradio SDK on the free ZeroGPU tier: app.py is deploy/space_entry.py, the real FastAPI app is qcancer_app.py)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=deploy/space
rm -rf "$OUT"; mkdir -p "$OUT/artifacts"
cp app.py "$OUT/qcancer_app.py"
cp deploy/space_entry.py "$OUT/app.py"
cp -r qcancer web "$OUT/"
cp artifacts/*.pkl artifacts/*.npz "$OUT/artifacts/"
[ -d artifacts/example_upload_images ] && cp -r artifacts/example_upload_images "$OUT/artifacts/"
cp deploy/requirements.txt "$OUT/"
cp deploy/SPACE_README.md "$OUT/README.md"
find "$OUT" -name __pycache__ -prune -exec rm -rf {} +
du -sh "$OUT"
