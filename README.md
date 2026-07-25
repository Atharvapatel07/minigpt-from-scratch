# 🤖 MiniGPT — Transformer Language Model From Scratch

> A 22M parameter GPT-style transformer built **completely from scratch** in PyTorch.
> No nn.Transformer. No pre-built LLM libraries. Just math and matrices.

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-HuggingFace-orange)](https://huggingface.co/YOUR_USERNAME)
[![Model](https://img.shields.io/badge/🤗_Model-HuggingFace-yellow)](https://huggingface.co/YOUR_USERNAME/minigpt)

## 📊 Results
| Model | Params | Perplexity ↓ | Tokens Trained |
|-------|--------|-------------|----------------|
| Random Baseline | — | ~50,000 | — |
| GPT-2 Small | 117M | 29.4 | 40B |
| **MiniGPT (ours)** | **22M** | **[YOUR_PPL]** | **40M** |

## 🏗️ Architecture — Built From Scratch
- ✅ BPE Tokenizer (tiktoken cl100k, 100K vocab)
- ✅ Token + Positional Embeddings
- ✅ Causal Multi-Head Self-Attention + Flash Attention
- ✅ Pre-LayerNorm Transformer Blocks × 6
- ✅ GELU FeedForward Networks
- ✅ Cosine LR schedule + AdamW + Gradient Clipping

## 🔧 Full Stack
- **AI/ML:** PyTorch 2.0, trained on CodeParrot Python dataset
- **Backend:** FastAPI + WebSocket real-time token streaming
- **Frontend:** Vanilla JS, canvas architecture diagram, live demo UI
- **MLOps:** W&B experiment tracking, Docker, HuggingFace Hub

## 🚀 Run Locally
```bash
git clone https://github.com/Atharvapatel07/minigpt-from-scratch
cd minigpt-from-scratch
pip install -r requirements.txt
python scripts/prepare_data.py   # Download & tokenize dataset
python model/train.py            # Train (use Google Colab for GPU)
uvicorn backend.main:app --reload  # Start server → open localhost:8000
```

## 📈 Training Curves
[Insert W&B screenshot here]

## 📝 Author
**Atharva Patel** · B.E. Information Technology · I2IT Pune
[LinkedIn](www.linkedin.com/in/atharva-a-patel-772233296) · [HuggingFace](https://huggingface.co/atharvapatel)
