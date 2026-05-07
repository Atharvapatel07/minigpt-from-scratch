"""
MiniGPT Backend — FastAPI Server
Real-time token streaming via WebSocket
Production-grade REST API for inference & training
Author: Atharva Patel
"""

import asyncio
import json
import math
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import torch
import tiktoken
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

# ── Local imports ─────────────────────────────────────────────
import sys
sys.path.append(str(Path(__file__).parent.parent))
from model.transformer import MiniGPT, GPTConfig


# ──────────────────────────────────────────────────────────────
# GLOBAL STATE
# ──────────────────────────────────────────────────────────────

class AppState:
    model:   Optional[MiniGPT]  = None
    config:  Optional[GPTConfig] = None
    enc:     Optional[object]    = None
    device:  str                 = "cpu"
    is_ready: bool               = False

    # Training state
    is_training:  bool  = False
    current_step: int   = 0
    train_loss:   float = 0.0
    val_loss:     float = 0.0
    perplexity:   float = 0.0
    best_val_loss: float = float('inf')
    training_log: list  = []

state = AppState()


# ──────────────────────────────────────────────────────────────
# STARTUP / SHUTDOWN
# ──────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model on startup, cleanup on shutdown."""
    print("🚀 MiniGPT Backend starting...")
    state.device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {state.device}")

    # Load model
    cfg_path  = Path("checkpoints/config.json")
    ckpt_path = Path("checkpoints/best.pt")

    if cfg_path.exists() and ckpt_path.exists():
        state.config = GPTConfig.load(str(cfg_path))
        state.model  = MiniGPT(state.config).to(state.device)
        ckpt = torch.load(str(ckpt_path), map_location=state.device)
        state.model.load_state_dict(ckpt["model"])
        state.current_step = ckpt.get("step", 0)
        state.val_loss     = ckpt.get("val_loss", 0.0)
        state.perplexity   = math.exp(state.val_loss) if state.val_loss > 0 else 0.0
        print(f"   Model loaded ✅  ({state.config.model_name}, step {state.current_step})")
    else:
        # Initialize fresh model for demo
        state.config = GPTConfig()
        state.model  = MiniGPT(state.config).to(state.device)
        print(f"   Fresh model initialized ({state.config.model_name})")

    state.enc      = tiktoken.get_encoding("cl100k_base")
    state.is_ready = True
    print("   Server ready ✅")
    yield
    print("👋 Shutting down...")


# ──────────────────────────────────────────────────────────────
# APP
# ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="MiniGPT API",
    description="Production API for MiniGPT — Transformer LM from Scratch",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve frontend
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")


# ──────────────────────────────────────────────────────────────
# SCHEMAS
# ──────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt:             str   = Field(..., min_length=1, max_length=2000)
    max_new_tokens:     int   = Field(default=200, ge=1,   le=1000)
    temperature:        float = Field(default=0.8, ge=0.1, le=2.0)
    top_k:              int   = Field(default=50,  ge=1,   le=200)
    top_p:              float = Field(default=0.95, ge=0.1, le=1.0)
    repetition_penalty: float = Field(default=1.1, ge=1.0, le=2.0)

class GenerateResponse(BaseModel):
    prompt:        str
    generated:     str
    full_text:     str
    tokens_generated: int
    time_seconds:  float
    tokens_per_sec: float

class ModelInfo(BaseModel):
    model_name:    str
    total_params:  int
    n_layers:      int
    n_heads:       int
    d_model:       int
    context_len:   int
    vocab_size:    int
    device:        str
    flash_attn:    bool
    is_trained:    bool
    current_step:  int
    val_loss:      float
    perplexity:    float

class TrainingStatus(BaseModel):
    is_training:   bool
    current_step:  int
    max_steps:     int
    train_loss:    float
    val_loss:      float
    perplexity:    float
    best_val_loss: float
    progress_pct:  float
    recent_log:    list


# ──────────────────────────────────────────────────────────────
# ROUTES — Health & Info
# ──────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve frontend."""
    index = Path("frontend/index.html")
    if index.exists():
        return HTMLResponse(content=index.read_text())
    return HTMLResponse(content="<h1>MiniGPT API</h1><p>Visit /docs for API documentation.</p>")


@app.get("/health")
async def health():
    return {
        "status": "ok" if state.is_ready else "loading",
        "device": state.device,
        "timestamp": time.time(),
    }


@app.get("/model/info", response_model=ModelInfo)
async def model_info():
    if not state.is_ready:
        raise HTTPException(503, "Model not loaded")
    s = state.model.get_model_summary()
    return ModelInfo(
        **s,
        device=state.device,
        is_trained=state.current_step > 0,
        current_step=state.current_step,
        val_loss=state.val_loss,
        perplexity=state.perplexity,
    )


# ──────────────────────────────────────────────────────────────
# ROUTES — Generation
# ──────────────────────────────────────────────────────────────

@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    """Standard (non-streaming) text generation."""
    if not state.is_ready:
        raise HTTPException(503, "Model not loaded")

    tokens = state.enc.encode(req.prompt)
    idx    = torch.tensor([tokens], dtype=torch.long, device=state.device)

    t0 = time.perf_counter()
    _, new_tokens = state.model.generate(
        idx,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
    )
    elapsed = time.perf_counter() - t0

    generated_text = state.enc.decode(new_tokens)
    return GenerateResponse(
        prompt=req.prompt,
        generated=generated_text,
        full_text=req.prompt + generated_text,
        tokens_generated=len(new_tokens),
        time_seconds=round(elapsed, 3),
        tokens_per_sec=round(len(new_tokens) / elapsed, 1) if elapsed > 0 else 0,
    )


@app.websocket("/ws/generate")
async def ws_generate(websocket: WebSocket):
    """
    Streaming generation via WebSocket.
    Sends one token at a time for real-time UI updates.

    Protocol:
      Client → { prompt, max_new_tokens, temperature, top_k, top_p }
      Server → { type: "token", token: "..." }  (one per token)
      Server → { type: "done", stats: {...} }    (final)
      Server → { type: "error", message: "..." } (on error)
    """
    await websocket.accept()
    try:
        raw  = await websocket.receive_text()
        data = json.loads(raw)

        prompt      = data.get("prompt", "")
        max_tokens  = int(data.get("max_new_tokens", 200))
        temperature = float(data.get("temperature", 0.8))
        top_k       = int(data.get("top_k", 50))
        top_p       = float(data.get("top_p", 0.95))
        rep_penalty = float(data.get("repetition_penalty", 1.1))

        tokens = state.enc.encode(prompt)
        idx    = torch.tensor([tokens], dtype=torch.long, device=state.device)
        state.model.eval()

        t0 = time.perf_counter()
        n_generated = 0

        with torch.no_grad():
            for _ in range(max_tokens):
                ctx    = idx[:, -state.config.context_len:]
                logits, _ = state.model(ctx)
                logits = logits[:, -1, :].float() / temperature

                # Top-k
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float('-inf')

                probs    = torch.nn.functional.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
                idx      = torch.cat([idx, next_tok], dim=1)

                token_str = state.enc.decode([next_tok.item()])
                n_generated += 1

                await websocket.send_json({
                    "type": "token",
                    "token": token_str,
                    "token_id": next_tok.item(),
                })

                # Yield control to event loop every token
                await asyncio.sleep(0)

                if next_tok.item() == 100257:
                    break

        elapsed = time.perf_counter() - t0
        await websocket.send_json({
            "type": "done",
            "stats": {
                "tokens_generated": n_generated,
                "time_seconds":     round(elapsed, 3),
                "tokens_per_sec":   round(n_generated / elapsed, 1),
            }
        })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except:
            pass


# ──────────────────────────────────────────────────────────────
# ROUTES — Training
# ──────────────────────────────────────────────────────────────

@app.get("/training/status", response_model=TrainingStatus)
async def training_status():
    return TrainingStatus(
        is_training=state.is_training,
        current_step=state.current_step,
        max_steps=state.config.max_steps if state.config else 10000,
        train_loss=state.train_loss,
        val_loss=state.val_loss,
        perplexity=state.perplexity,
        best_val_loss=state.best_val_loss,
        progress_pct=round(state.current_step / (state.config.max_steps if state.config else 10000) * 100, 1),
        recent_log=state.training_log[-50:],
    )


@app.get("/training/checkpoints")
async def list_checkpoints():
    ckpt_dir = Path("checkpoints")
    if not ckpt_dir.exists():
        return {"checkpoints": []}
    files = sorted(ckpt_dir.glob("ckpt_*.pt"))
    return {
        "checkpoints": [
            {
                "path": str(f),
                "name": f.name,
                "size_mb": round(f.stat().st_size / 1e6, 1),
            }
            for f in files
        ]
    }


# ──────────────────────────────────────────────────────────────
# ROUTES — Tokenizer
# ──────────────────────────────────────────────────────────────

@app.post("/tokenize")
async def tokenize(body: dict):
    """Tokenize text and return token ids + decoded tokens."""
    text = body.get("text", "")
    tokens = state.enc.encode(text)
    decoded = [state.enc.decode([t]) for t in tokens]
    return {
        "text":    text,
        "n_tokens": len(tokens),
        "token_ids": tokens[:100],
        "tokens":   decoded[:100],
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
