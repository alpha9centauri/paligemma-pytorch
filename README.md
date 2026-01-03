# PaliGemma (PyTorch) From-Scratch Inference Reimplementation

Portfolio-ready implementation of a **PaliGemma-style multimodal inference stack** in pure PyTorch, built for learning and explainability.

This project reimplements the key inference components behind PaliGemma:

- A **SigLIP-based vision encoder** (`modeling_siglip.py`)
- A **Gemma-style causal decoder** with **RoPE** and **Grouped Query Attention** (`modeling_gemma.py`)
- A **multimodal projector** to align image features to the language model hidden size
- A **custom processor** that injects `<image>` tokens and prepares image tensors (`processing_paligemma.py`)
- A **KV-cache generation loop** for autoregressive decoding (`inference.py`)

## Why This Project Matters (Portfolio Summary)

This project demonstrates the ability to:

- Recreate a modern multimodal transformer inference pipeline from first principles
- Translate model architecture details into working PyTorch modules
- Handle multimodal input merging (image patch embeddings + text token embeddings)
- Implement efficient autoregressive decoding with a KV cache
- Load Hugging Face-compatible weights directly from `safetensors` without relying on `transformers` model classes

It is best viewed as an **educational / engineering deep-dive implementation** rather than a production package.

## Project Scope

This repository focuses on **inference**, not training or fine-tuning.

Implemented:

- Vision tower (SigLIP-style ViT blocks)
- Language tower (Gemma-style decoder)
- Multimodal projection and embedding merge
- Prompt + image preprocessing
- Greedy decoding and top-p sampling
- Device selection (`cpu`, `cuda`, `mps`)

Not implemented (yet):

- Training / finetuning loops
- Batched multimodal inference beyond single image + single prompt
- Robust padding support in the multimodal merge path
- Evaluation scripts / benchmarks / tests

## Repository Structure

- `inference.py` - End-to-end inference entrypoint with token-by-token generation
- `processing_paligemma.py` - Image preprocessing + prompt construction with `<image>` tokens
- `modeling_siglip.py` - SigLIP vision transformer implementation
- `modeling_gemma.py` - Gemma text decoder, RoPE, KV cache, multimodal model wrapper
- `utils.py` - Hugging Face tokenizer/config + `safetensors` weight loader
- `launch_inference.sh` - Example script to run inference locally
- `requirements.txt` - Python dependencies
- `notes/` - Supporting study notes used while building the implementation

## Architecture Overview

1. **Image preprocessing**
- Resize image to model image size
- Rescale to `[0, 1]`
- Normalize using mean/std = `[0.5, 0.5, 0.5]`
- Convert to `CHW` tensor format

2. **Prompt construction**
- Add repeated `<image>` tokens (one per image patch token)
- Prepend BOS token
- Append newline (`\n`) to match expected prompt formatting

3. **Vision encoding**
- Patch embedding via `Conv2d` with stride = patch size
- Positional embeddings over patch sequence
- Transformer encoder stack (self-attention + MLP + residuals + layer norm)

4. **Multimodal fusion**
- Project vision features into language hidden size
- Replace `<image>` token embeddings with projected image embeddings
- Keep text embeddings for normal tokens

5. **Language decoding**
- Gemma-style decoder with RMSNorm, RoPE, GQA
- KV cache for fast incremental generation
- Greedy or top-p token sampling

## Implementation Highlights

### 1) Custom KV Cache

`KVCache` in `modeling_gemma.py` stores per-layer keys and values and appends new states during generation. This enables incremental decoding without recomputing the full prefix on every step.

### 2) Multimodal Embedding Merge

`PaliGemmaForConditionalGeneration._merge_input_ids_with_image_features(...)` performs the central multimodal operation:

- identifies text/image/pad token positions
- scatters projected image embeddings into `<image>` token slots
- preserves text token embeddings
- builds the causal attention mask and position ids for both prefill and decode phases

### 3) Hugging Face Weight Loading Without HF Model Class

`utils.py` loads:

- tokenizer via `AutoTokenizer`
- model config from `config.json`
- weights from all `*.safetensors` files

The custom PyTorch model is then instantiated and populated with `load_state_dict(...)`.

### 4) Transparent Inference Loop

`inference.py` uses an explicit generation loop that is easy to inspect:

- forward pass
- logits extraction
- optional temperature + top-p sampling
- EOS stopping
- attention mask extension

This makes the decoding process easier to study than a high-level `generate(...)` call.

## How To Run

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Prepare model weights

Point `--model_path` to a local Hugging Face-style PaliGemma checkpoint directory containing:

- `config.json`
- tokenizer files
- one or more `*.safetensors` files

### 3) Run inference

```bash
python inference.py \
  --model_path /path/to/paligemma-checkpoint \
  --prompt "this building is " \
  --image_file_path /path/to/image.jpg \
  --max_tokens_to_generate 100 \
  --temperature 0.8 \
  --top_p 0.9 \
  --do_sample False \
  --only_cpu False
```

You can also adapt `launch_inference.sh` as a local convenience script.

## Notes on Current Constraints

- `PaliGemmaProcessor.__call__` currently asserts **exactly one image and one prompt**
- `PaliGemmaForConditionalGeneration.forward(...)` asserts no padding (`attention_mask == 1`)
- `launch_inference.sh` references local paths (weights + test image) that may not exist on another machine
- No automated tests are included yet

These are reasonable tradeoffs for a learning-focused implementation and make the core logic easier to follow.

## Included Study Notes (`notes/`)

The repository also includes PDF notes on the concepts used to build this implementation:

- `KV-Cache.pdf`
- `Normalization.pdf`
- `Multi-Head Attention.pdf`
- `From CLIP to SigLIP.pdf`

These complement the code by documenting the theoretical building blocks behind the model.

## What I Would Build Next

- Add unit tests for tensor shapes and masking logic
- Support batched prompts/images and padded inputs
- Add beam search / more sampling strategies
- Add benchmark script (latency + memory usage)
- Package the code as an installable module with a small CLI

## Tech Stack

- Python
- PyTorch
- Transformers (tokenizer only)
- safetensors
- Pillow / NumPy

## Author Notes (Portfolio Framing)

This project was built as a hands-on systems exercise in multimodal transformer inference. The emphasis is on:

- architectural clarity
- implementation correctness
- readability and learning value

If you are reviewing this for a portfolio, the most important files are:

- `modeling_gemma.py`
- `modeling_siglip.py`
- `processing_paligemma.py`
- `inference.py`
