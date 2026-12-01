"""Hugging Face Space entry point (becomes app.py in the Space).

The Space runs on the free ZeroGPU tier with the Gradio SDK, because Docker Spaces need a paid plan. The real
application is the FastAPI app in qcancer_app.py (the same app.py as locally). It is mounted next to a tiny
Gradio page that holds the no-op @spaces.GPU function ZeroGPU requires. No circuit ever runs on a GPU: every
quantum simulation is PennyLane on the CPU, and the feature extractor is forced to the CPU as well.
"""
import spaces  # must be imported before torch

import os
import sys
from pathlib import Path

os.environ["GRADIO_SSR_MODE"] = "False"   # the SSR node server would take port 7860 from our uvicorn
os.environ.setdefault("QCANCER_FORCE_CPU", "1")
os.environ.setdefault("QCANCER_AER_MAX_SHOTS", "1000")
os.environ.setdefault("QCANCER_WORKERS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import uvicorn

from qcancer_app import app as fastapi_app


@spaces.GPU(duration=1)
def gpu_placeholder(text: str) -> str:
    """Return the text unchanged. ZeroGPU needs one @spaces.GPU function; it never touches a GPU."""
    return text


with gr.Blocks(title="ZeroGPU placeholder") as placeholder:
    gr.Markdown("The quantum classifier is the main page of this Space. This page only exists to satisfy ZeroGPU.")
    box = gr.Textbox(label="Echo")
    gr.Button("Echo").click(gpu_placeholder, box, box)

app = gr.mount_gradio_app(fastapi_app, placeholder, path="/gradio", ssr_mode=False)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")), log_level="warning")
