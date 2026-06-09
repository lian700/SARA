# Environment setup

## 1. Python + CUDA

| Component | Version used in paper |
|---|---|
| Python     | 3.12 |
| CUDA       | 12.6 |
| cuDNN      | 9.x |
| GPUs       | 8x NVIDIA H800 80GB (Stage 2) / 8x H20 96GB (Stage 1) |

## 2. Create the environment

We recommend `uv` or vanilla `venv`. Conda also works; only the launch
scripts are vendor-neutral.

```bash
git clone https://github.com/lian700/SARA.git
cd SARA

python3.12 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -e .
```

The `pip install -e .` step pulls the dependencies pinned in
`requirements.txt`, including PyTorch 2.7.x, diffusers 0.34.x,
transformers 4.50.x, and accelerate 1.4.x.

## 3. Optional GPU extras

These wheels are CUDA-toolkit specific and not pip-installed automatically:

```bash
pip install flash-attn==2.6.* --no-build-isolation
pip install xformers==0.0.27.*
```

If you do not have a matching `flash-attn` / `xformers` wheel, the trainer
will fall back to PyTorch SDPA and run ~25 % slower.

## 4. Third-party model weights

You will need the following frozen backbones. Place them under
`${SARA_CKPT_ROOT}` (configured in `.env`).

| Component | Source | Default subpath |
|---|---|---|
| **Wan2.2 T2V-A14B** | https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B | `Wan2.2-T2V-A14B/` |
| **V-JEPA 2.1 ViT-G/16** | https://github.com/facebookresearch/jepa (v2.1 weights) | `vjepa-2-1/ViT-G16/vjepa2_1_vitG_384.pt` |
| **SAM 3.1 Multiplex** | https://github.com/facebookresearch/sam2 (3.1 release) | `sam3.1/sam3.1_multiplex.pt` |
| **Qwen3-VL-Embedding-2B / 8B** | https://huggingface.co/Qwen/Qwen3-VL-Embedding | `Qwen3-VL-Embedding-2B/` |
| **T5 (UMT5-XXL)** | distributed inside the Wan2.2 release | `Wan2.2-T2V-A14B/google/umt5-xxl/` |

You also need source clones (placed anywhere on disk; pointed at via env vars):

```bash
# V-JEPA 2.1 source (for the encoder definitions)
git clone https://github.com/facebookresearch/jepa.git ~/repos/jepa
export VJEPA2_ROOT=~/repos/jepa

# Wan2.2 source (the trainer imports a few leaf modules from it directly)
git clone https://github.com/Wan-Video/Wan2.2.git ~/repos/Wan2.2
export SARA_WAN_SRC=~/repos/Wan2.2
```

## 5. Environment variables

All paths are configured via environment variables, either exported in your
shell or set in the `.env` file at the repo root.

```bash
cp .env.example .env
```

Key variables:

| Variable | Description |
|---|---|
| `SARA_DATA_ROOT` | Root of training data (videos + manifests) |
| `SARA_CKPT_ROOT` | Root of frozen model weights |
| `SARA_OUTPUT_ROOT` | Training output directory (auto-set by scripts if unset) |
| `SARA_VJEPA_WEIGHTS` | Path to V-JEPA 2.1 checkpoint (`.pt`) |
| `SARA_SAM3_WEIGHTS` | Path to SAM 3.1 weights directory |
| `SARA_WAN_WEIGHTS` | Path to Wan2.2-T2V pretrained weights |
| `SARA_T5_WEIGHTS` | Path to UMT5-XXL weights |
| `SARA_QWEN_WEIGHTS` | Path to Qwen3-VL-Embedding weights directory |
| `SARA_STAGE1_CKPT` | Path to Stage 1 checkpoint directory (needed for Stage 2) |
| `VJEPA2_ROOT` | Path to V-JEPA 2.1 source code |
| `SARA_WAN_SRC` | Path to Wan2.2 source code |

## 6. Optional: Qwen3-VL prompt simplifier (sglang server)

Stage 1 can optionally rewrite long MTSS entity descriptions into short
SAM-friendly noun phrases using a Qwen3-VL chat model, queried over an
OpenAI-compatible HTTP API hosted by [sglang](https://github.com/sgl-project/sglang).
Loading Qwen in-process under FSDP is unstable, so we host it out of process.

```bash
export SARA_QWEN_WEIGHTS=${SARA_CKPT_ROOT}/Qwen3-VL-4B-Instruct
bash scripts/run_sglang_server.sh
```

Then point the trainer at the server (either via env var or by uncommenting
the `qwen_simplify_api` / `qwen_simplify_model` lines in
`configs/stage1_sara.yaml`):

```bash
export SARA_QWEN_SGLANG_API="http://<server-host>:8000/v1"
```

When `qwen_simplify_api` is unset, Stage 1 falls back to passing the raw
MTSS descriptions to SAM 3.1 unchanged.

## 7. Sanity-check the install

```bash
python -c "from sara.stage1.models import SAM3TextAligner; print('stage1 ok')"
python -c "from sara.stage2.models import TRDLoss, WanModelREPA; print('stage2 ok')"
```

If these two imports succeed you are ready to launch a training run with
`bash scripts/train_stage1.sh` or `bash scripts/train_stage2_sara.sh`; see
[`DATA.md`](DATA.md) for the dataset manifest format.
