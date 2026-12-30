# AI2See Video Search

Semantic video retrieval using CLIP.

## Setup
pip install -r requirements.txt

## Decisions and results

- Hardware: Apple M3, PyTorch MPS
- ViT-B/32 (OpenAI weights) image encoding: 208 images/sec at batch size 32 (synthetic input, model only)
