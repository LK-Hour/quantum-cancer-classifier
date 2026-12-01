"""Web UI for the hybrid quantum-classical cancer classifier.

    uv run python scripts/train_main_6qubit_models.py      # once: trains the models and runs the noise study
    uv run python app.py             # http://127.0.0.1:8000
    uv run python app.py --host 0.0.0.0 --port 8000   # reachable from other devices on your network

Serves the single-page frontend in web/ and a small JSON API:
    GET  /api/meta                  datasets, classes, metrics, noise study, device profiles
    GET  /api/samples               random test-set images with their true labels
    GET  /api/test-image/{task}/{i} one test-set image as PNG
    POST /api/classify              uploaded image  -> predictions, noise sweep, step-by-step circuit trace
    POST /api/classify-test         test-set image  -> same, plus the true label
    POST /api/run                   6 features (z) or 512 image features (x) -> same, without an image upload
                                    (qubits / ring pick a 6-12 qubit model from scripts/train_scaling_6to12_qubit_models.py; x is needed for those)
    POST /api/simulate              any small circuit (Circuit Lab presets) -> step-by-step trace
    POST /api/scaling               512 image features -> prediction at 6, 8, 10, 12 qubits (scripts/train_scaling_6to12_qubit_models.py)

Settings shared by the classify / run endpoints include `mitigation` = none | rem | zne | both
(readout-error mitigation and zero-noise extrapolation, qcancer/error_mitigation.py; 6-12 qubits, trained-ideal models).
"""
import argparse
import io

import numpy as np
import os
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from qcancer.core import DEVICE
from qcancer.inference_service import Service
from qcancer.circuit_lab_simulator import MAX_QUBITS, simulate

ROOT = Path(__file__).resolve().parent
ART = Path(os.environ.get("QCANCER_ARTIFACTS", ROOT / "artifacts"))
WEB = ROOT / "web"

if not (ART / "main_6qubit_models.pkl").exists():
    raise SystemExit(f"No trained models in {ART}.\nRun first:  uv run python scripts/train_main_6qubit_models.py")
print("Loading models and ResNet18 feature extractor on", DEVICE)
SERVICE = Service(ART)

app = FastAPI(title="Quantum Cancer Lab")


def get_task(key):
    if key not in SERVICE.tasks:
        raise HTTPException(404, f"unknown task '{key}'")
    return SERVICE.tasks[key]


class Settings(BaseModel):
    noise: float = Field(0.0, ge=0, le=20)            # two-qubit gate error, %
    p1: Optional[float] = Field(None, ge=0, le=5)     # one-qubit gate error, % (default noise/10)
    readout: float = Field(0.0, ge=0, le=20)          # readout (measurement) error, %
    shots: int = Field(1000, ge=0, le=100_000)
    model: Literal["ideal", "aware"] = "ideal"
    qubits: int = Field(6, ge=1, le=16)               # 6 + CNOT = the demo model; others need scripts/train_scaling_6to12_qubit_models.py
    ring: Literal["CNOT", "CZ"] = "CNOT"
    # error mitigation: readout-error mitigation, zero-noise extrapolation, or both (6-12 qubits)
    mitigation: Literal["none", "rem", "zne", "both"] = "none"


def run_with(t, z, s: Settings, true_label=None):
    return t.run(z, s.noise, s.shots, s.p1, s.readout, s.model, true_label, s.mitigation)


def predict(t, x, s: Settings, true_label=None, input_check=None):
    """512 image features -> prediction with the model chosen by s.qubits / s.ring (+ the features, for later calls).
    input_check: the out-of-distribution verdict for the image (the frontend withholds predictions when it fails)."""
    x = np.asarray(x, dtype=np.float32)
    z6 = t.d["pipeline"](x[None, :])[0]
    if s.qubits == 6 and s.ring == "CNOT":
        out = run_with(t, z6, s, true_label)
    else:
        sc = SERVICE.scaling.get(t.key)
        if sc is None or s.qubits not in sc.models:
            raise HTTPException(404, f"no {s.qubits}-qubit model for this task; run: uv run python scripts/train_scaling_6to12_qubit_models.py")
        out = sc.full_run(t, x, s.qubits, s.ring, s.noise, s.shots, s.p1, s.readout, true_label, s.mitigation)
    return {**out, "x": [round(float(v), 5) for v in x], "z6": [round(float(v), 4) for v in z6], "input_check": input_check}


def features_and_check(t, original_rgb, task_img):
    x = t.features(task_img)
    return x, t.check_input(original_rgb, task_img, x)


@app.get("/api/meta")
def meta():
    return {"device": str(DEVICE), "seed": SERVICE.bundle.get("seed", 0), "devices": SERVICE.devices,
            "tasks": [{**t.meta(), "scaling": SERVICE.scaling[k].meta() if k in SERVICE.scaling else None}
                      for k, t in SERVICE.tasks.items()]}


@app.get("/api/samples")
def samples(task: str = "breast", n: int = 12, cls: Optional[int] = None, seed: int = 0):
    t = get_task(task)
    if not 1 <= n <= 60:
        raise HTTPException(422, "n must be 1-60")
    return {"task": task, "items": [{**it, "url": f"/api/test-image/{task}/{it['id']}"} for it in t.samples(n, cls, seed)]}


@app.get("/api/test-image/{task}/{i}")
def test_image(task: str, i: int):
    t = get_task(task)
    if t.test_imgs is None or not 0 <= i < len(t.test_imgs):
        raise HTTPException(404, "no such test image")
    return Response(t.test_png(i), media_type="image/png", headers={"Cache-Control": "max-age=86400"})


@app.post("/api/classify")
async def classify(file: UploadFile = File(...), task: str = Form("breast"), noise: float = Form(0.0),
                   p1: Optional[float] = Form(None), readout: float = Form(0.0), shots: int = Form(1000),
                   model: str = Form("ideal"), qubits: int = Form(6), ring: str = Form("CNOT"),
                   mitigation: str = Form("none")):
    t = get_task(task)
    try:
        s = Settings(noise=noise, p1=p1, readout=readout, shots=shots, model=model, qubits=qubits, ring=ring,
                     mitigation=mitigation)
    except ValueError as e:
        raise HTTPException(422, str(e))
    data = await file.read()
    if len(data) > 15 * 1024 * 1024:
        raise HTTPException(413, "image too large (max 15 MB)")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(422, "could not read that file as an image")
    x, check = features_and_check(t, np.asarray(img.convert("RGB")), t.image_array(img))
    return predict(t, x, s, input_check=check)


class TestRequest(Settings):
    task: str = "breast"
    id: int


@app.post("/api/classify-test")
def classify_test(req: TestRequest):
    t = get_task(req.task)
    if t.test_imgs is None or not 0 <= req.id < len(t.test_imgs):
        raise HTTPException(404, "no such test image")
    arr = t.test_imgs[req.id]
    x, check = features_and_check(t, np.asarray(Image.fromarray(arr).convert("RGB")), arr)
    return predict(t, x, req, int(t.test_labels[req.id]), input_check=check)


class RunRequest(Settings):
    task: str = "breast"
    z: Optional[List[float]] = Field(None, min_length=6, max_length=6)      # 6 features (sliders, demo model only)
    x: Optional[List[float]] = Field(None, min_length=512, max_length=512)  # or the image's 512 features (any model)
    true_label: Optional[int] = None


@app.post("/api/run")
def run(req: RunRequest):
    t = get_task(req.task)
    if req.x is not None:
        return predict(t, req.x, req, req.true_label)
    if req.z is None:
        raise HTTPException(422, "send z (6 features) or x (512 image features)")
    return run_with(t, req.z, req, req.true_label)


class ScalingRequest(Settings):
    task: str = "breast"
    x: List[float] = Field(..., min_length=512, max_length=512)


@app.post("/api/scaling")
def scaling(req: ScalingRequest):
    get_task(req.task)
    sc = SERVICE.scaling.get(req.task)
    if sc is None or not sc.models:
        raise HTTPException(404, "no qubit-scaling models for this task; run: uv run python scripts/train_scaling_6to12_qubit_models.py")
    return sc.run(req.x, req.noise, req.shots, req.p1, req.readout)


class Gate(BaseModel):
    g: str
    q: List[int]
    theta: Optional[float] = None


class Column(BaseModel):
    label: str = ""
    kind: str = "custom"
    gates: List[Gate]


class SimRequest(Settings):
    n: int = Field(..., ge=1, le=MAX_QUBITS)
    columns: List[Column] = Field(..., max_length=64)


@app.post("/api/simulate")
def sim(req: SimRequest):
    cols = [c.model_dump() for c in req.columns]
    try:
        trace = simulate(req.n, cols, p=req.noise / 100.0, p1=None if req.p1 is None else req.p1 / 100.0,
                         readout=req.readout / 100.0, shots=req.shots, seed=0)
    except ValueError as e:
        raise HTTPException(422, str(e))
    trace["columns"] = cols
    return trace


app.mount("/static", StaticFiles(directory=WEB), name="static")


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
