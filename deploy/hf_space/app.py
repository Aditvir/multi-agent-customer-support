"""Entry point for a Hugging Face "Gradio" Space. Our system is a FastAPI app, so this prepares Postgres, Redis
and the data (start.sh --setup-only), then serves the FastAPI app with a tiny Gradio page mounted at /gradio.

ZeroGPU Spaces refuse to start unless a function decorated with @spaces.GPU exists inside a Gradio app. We never
use a GPU; the do-nothing function below only satisfies that check. Without the `spaces` package (a normal CPU
Space, or running locally) the decorator is replaced by a no-op."""
import os
import subprocess

import gradio as gr
import uvicorn

try:
    import spaces
    gpu = spaces.GPU
except Exception:                       # not running on Hugging Face ZeroGPU
    def gpu(fn):
        return fn


@gpu
def gpu_probe(text: str) -> str:
    return text


subprocess.run(["bash", "start.sh", "--setup-only"], check=True)
os.environ["DATABASE_URL"] = "postgresql+psycopg2://capstone@127.0.0.1:5432/capstone_db"
os.environ["REDIS_URL"] = "redis://127.0.0.1:6379/0"

from backend.main import app as api_app  # noqa: E402  (imported after the environment is set)

demo = gr.Interface(fn=gpu_probe, inputs=gr.Textbox(label="echo"), outputs=gr.Textbox(), title="Support agent")
app = gr.mount_gradio_app(api_app, demo, path="/gradio")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
