# CoCoA: A Color Cue-guided Adaptive Cropping Framework for Fine-grained Perception in MLLMs

**Jihoon Park**¹† · **Junwoo Ha**²† · **Eunhong Park**¹ · **Ha Young Kim**¹*

¹ Graduate School of Information, Yonsei University<br>
² Department of AI, Yonsei University<br>
† Equal contribution · * Corresponding author

[**SSRN preprint**](https://ssrn.com/abstract=7112253) · [Method](#method) · [Results](#results) · [Environment](#environment) · [Windows setup](#windows-setup) · [Evaluation](#evaluation) · [Citation](#citation)

What color is the hat? Resizing a street scene to a single vision input can erase the detail needed to answer. CoCoA finds candidate regions at the original resolution, ranks them against the question and asks the multimodal model to verify the most promising crops.

![A hat in a street scene illustrates fixed cropping and CoCoA's adaptive search](assets/Fig1.webp)

## Method

![CoVEx clustering, region merging, textual targets, ranking and verification](assets/Fig3.webp)

1. **Propose regions.** [CoVEx](CoCoA/cocoa_utils.py) groups neighboring patches by color in Lab space and merges candidate boxes.
2. **Identify targets.** The [language model](CoCoA/cocoa_model.py) uses in-context examples to extract objects from the question.
3. **Rank and verify.** [RaViT](CoCoA/cocoa.py) scores crops with CLIP, then checks object visibility in ranked order.
4. **Answer.** The model uses a selected crop or combines the scene with local views.

## Results

V* Bench results from Figure 2 and Table 1 of the preprint. The values below have not been independently reproduced with this checkout.

| Backbone | Method | Overall ↑ | FPs ↓ | Cover ↑ |
|---|---|---:|---:|---:|
| LLaVA-v1.5-7B | Zoom Eye | 76.96 | 88.45 | 47.35 |
| | **CoCoA** | **80.63** | **19.08** | **80.82** |
| LLaVA-OV-7B | Zoom Eye | 87.96 | 78.14 | 59.56 |
| | **CoCoA** | **92.15** | **27.86** | **84.23** |

![Comparison across accuracy, localization and forward passes](assets/Fig2.webp)

The runner records one call per top-level forward or generation request. It excludes forward calls nested inside generation. This is not a token count or a latency measurement.

## Environment

| Goal | Platform | What is checked |
|---|---|---|
| Check scoring | Windows, Linux or WSL2 | Synthetic JSONL, NumPy only |
| Exercise inference on CPU | Linux, Python 3.10 | Tiny random LLaVA, Qwen and CLIP models |
| Evaluate 7B checkpoints | Linux or Windows via WSL2 with NVIDIA CUDA | Requires external models and benchmark data |

The manuscript used an NVIDIA A100 80 GB. The CPU tests do not establish the memory requirement or accuracy of a 7B run. Windows and WSL2 instructions have not been tested on a Windows host.

### Windows setup

**Native PowerShell · scoring only.** Install Git and Python 3.10 with the Python launcher. Run the following in a new working directory. Calling the interpreter directly avoids changing the PowerShell execution policy.

```powershell
git clone https://github.com/ziihun/CoCoA.git
cd CoCoA
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4
.\.venv\Scripts\python.exe tests\smoke.py
```

Expected output is `vstar OK` and `hr-bench OK`.

**Windows via WSL2 · full pipeline.** Install an NVIDIA driver on Windows for GPU runs. In Administrator PowerShell, install Ubuntu if needed, restart when prompted, then verify the distribution uses version 2.

```powershell
wsl --install -d Ubuntu-22.04
wsl --update
wsl -l -v
wsl -d Ubuntu-22.04
```

Inside Ubuntu, work under your Linux home directory. Use a separate Linux virtual environment. The Windows NVIDIA driver supplies GPU access to WSL2.

```bash
cd ~
sudo apt update
sudo apt install -y git python3.10-venv python3-pip
nvidia-smi  # required only for GPU evaluation
```

Continue with the Linux commands below. See [Microsoft WSL setup](https://learn.microsoft.com/windows/wsl/install) and [NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

### Linux and WSL2

Start with Git and Python 3.10. For a private checkout, authenticate with GitHub first.

```bash
git clone https://github.com/ziihun/CoCoA.git
cd CoCoA
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Choose **one** [PyTorch build](https://pytorch.org/get-started/previous-versions/).

```bash
# GPU example for a CUDA 12.1 compatible driver
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
```

```bash
# CPU integration tests
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cpu
```

Then install the shared dependencies, including the pinned ZoomEye source and English spaCy model.

```bash
python -m pip install -r requirements.txt
python -m pip check
python tests/smoke.py
python -m tests.tiny
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The tiny test uses a synthetic two-color image and random weights. It exercises text generation separately and supplies fixed search targets for repeatable crop selection. It runs both answer formats and a no-crop fallback without downloading pretrained weights. It bypasses checkpoint loading. The image-only tests can run without PyAV or OpenCLIP.

## Evaluation

Supply original LLaVA-format checkpoints with the tokenizer, config and corresponding vision tower. The runner reads `model_type` and `image_aspect_ratio` from `config.json`. It also loads `openai/clip-vit-large-patch14-336`. Use a CUDA device for 7B evaluation. The default attention backend is eager. Pass `--attention flash_attention_2` only with a compatible FlashAttention installation.


Prepare a JSON array at `data/<benchmark>/annotation_<benchmark>.json`. Each row needs `question`, `input_image` relative to the benchmark directory, `answer_type` and `options`. The examples in [ic_examples](CoCoA/ic_examples) are prompts, not evaluation data.

| Benchmark | Required fields and conventions |
|---|---|
| vstar | Set `answer_type` to `logits_match`. Provide `test_type` and answer strings in `options`. The scorer assumes the correct option is first. |
| hr-bench_4k, hr-bench_8k | Set `answer_type` to `option_list`. Provide `category`, formatted option blocks in `options` and matching letters in `answer`, one per block. |

```bash
# Validate paths and input schema without loading a model
bash scripts/evaluate.sh vstar models/llava-v1.5-7b data --check-only

# Run inference and score predictions
bash scripts/evaluate.sh vstar models/llava-v1.5-7b data
bash scripts/evaluate.sh hr-bench_4k models/llava-onevision-qwen2-7b-si data
bash scripts/evaluate.sh hr-bench_8k models/llava-onevision-qwen2-7b-si data
```

Each evaluation writes a distinct JSONL file under `outputs/` and prints scores. Table A.1 presets are selected automatically. Explicit CLI values override the corresponding columns.

| Backbone | Split | Patch | Cluster | Merge | Expansion | Confidence |
|---|---|---:|---:|---:|---:|---:|
| LLaVA-v1.5 | V* | 8 | 4 | 12 | 5 | 0.7 |
| LLaVA-v1.5 | HR 4K | 8 | 6 | 8 | 20 | 0.9 |
| LLaVA-v1.5 | HR 8K | 16 | 8 | 10 | 20 | 0.8 |
| OneVision | V* | 8 | 7 | 12 | 10 | 0.7 |
| OneVision | HR 4K | 8 | 6 | 8 | 20 | 0.7 |
| OneVision | HR 8K | 48 | 2 | 5 | 20 | 0.8 |

**Implementation notes.** The runner averages Lab values during merging by default. Use `--rgb-pooling` to average RGB before conversion. Each target is ranked against the original proposal set. If no candidate exceeds the threshold, the highest-confidence crop is used. If no target or crop exists, the runner uses the full image and records `fallback_global`. The corrected neighbor indexing and independent ranking can change predictions relative to the archived code. MME-RealWorld-Lite prompt examples were absent from the archive and that split is excluded.

## Qualitative examples

![Single-object and multi-object examples with LLaVA-v1.5 and OneVision](assets/qualitative.png)

## Acknowledgments

The implementation builds on [ZoomEye](https://github.com/om-ai-lab/ZoomEye/tree/ef0daf45ebe0e2ee8e6940e17a5e131be02c7350), [LLaVA](https://github.com/haotian-liu/LLaVA) and [CLIP](https://github.com/openai/CLIP). The LLaVA dependency is pinned to the ZoomEye revision used in development. Model weights, benchmark images, prepared annotations and original prediction logs are not distributed here.

## Citation

```bibtex
@misc{park_cocoa_7112253,
  title = {{CoCoA}: A Color Cue-guided Adaptive Cropping Framework for Fine-grained Perception in {MLLMs}},
  author = {Park, Jihoon and Ha, Junwoo and Park, Eunhong and Kim, Ha Young},
  note = {SSRN preprint 7112253},
  url = {https://ssrn.com/abstract=7112253}
}
```
