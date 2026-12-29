<p align="center">
  <img src="assets/cocoa.svg" width="100%" alt="CoCoA — training-free visual search through color-guided cropping">
</p>

<h2 align="center">A Color Cue-guided Adaptive Cropping Framework<br>for Fine-grained Perception in MLLMs</h2>

<p align="center">
  <strong>Jihoon Park</strong><sup>1,†</sup> &nbsp; · &nbsp; <strong>Junwoo Ha</strong><sup>2,†</sup> &nbsp; · &nbsp; Eunhong Park<sup>1</sup> &nbsp; · &nbsp; Ha Young Kim<sup>1,*</sup><br>
  <sup>1</sup> Graduate School of Information &nbsp; · &nbsp; <sup>2</sup> Department of AI &nbsp; · &nbsp; Yonsei University<br>
  <sub>† Equal contribution &nbsp; · &nbsp; * Corresponding author</sub>
</p>

<p align="center">
  <a href="https://ssrn.com/abstract=7112253"><img alt="Paper on SSRN" src="https://img.shields.io/badge/Paper-SSRN-cc5421?style=flat-square"></a>
  <a href="#environment"><img alt="Python 3.10" src="https://img.shields.io/badge/Python-3.10-36668a?style=flat-square"></a>
  <a href="#environment"><img alt="PyTorch 2.1.2" src="https://img.shields.io/badge/PyTorch-2.1.2-b8482b?style=flat-square"></a>
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp; · &nbsp; <a href="#method">Method</a> &nbsp; · &nbsp; <a href="#examples">Examples</a> &nbsp; · &nbsp; <a href="#environment">Setup</a> &nbsp; · &nbsp; <a href="#windows-setup">Windows</a> &nbsp; · &nbsp; <a href="#evaluation">Evaluation</a> &nbsp; · &nbsp; <a href="#citation">Citation</a>
</p>

**What color is the hat?** At 336 × 336 pixels, the hat almost disappears. CoCoA groups nearby patches by color at the original resolution, then uses the question to decide which crops the model should inspect.

![Fixed crops miss the white hat. CoCoA ranks a crop containing the person and verifies it before answering.](assets/Fig1.webp)

> On V* Bench, LLaVA-v1.5-7B with CoCoA used **78.43% fewer forward passes** than Zoom Eye (88.45 → 19.08) while improving accuracy by **3.67 percentage points** (76.96% → 80.63%).

## Results

**Accuracy (%) and mean forward passes (FPs)** from [Table 1 of the preprint](https://ssrn.com/abstract=7112253). These values have not been independently reproduced with this checkout.

| Backbone | Method | V* ↑ | V* FPs ↓ | HR 4K ↑ | HR 8K ↑ |
|:--|:--|--:|--:|--:|--:|
| LLaVA-v1.5-7B | Zoom Eye | 76.96 | 88.45 | 49.63 | 47.88 |
| | **CoCoA** | **80.63** | **19.08** | **50.25** | **49.50** |
| LLaVA-OV-7B | Zoom Eye | 87.96 | 78.14 | 70.25 | 69.25 |
| | **CoCoA** | **92.15** | **27.86** | **73.00** | **70.25** |

<details>
<summary>View localization scores and forward-pass counts for all three benchmarks</summary>

| Backbone | Method | V* Cover ↑ | V* IoU ↑ | HR 4K FPs ↓ | HR 8K FPs ↓ |
|:--|:--|--:|--:|--:|--:|
| LLaVA-v1.5-7B | Zoom Eye | 47.35 | 3.72 | 98.23 | 124.28 |
| | **CoCoA** | **80.82** | **8.35** | **28.41** | **23.11** |
| LLaVA-OV-7B | Zoom Eye | 59.56 | 1.92 | 77.56 | 100.00 |
| | **CoCoA** | **84.23** | **7.96** | **33.98** | **39.72** |

![Comparison across accuracy, localization and forward passes](assets/Fig2.webp)

The runner records one call per top-level forward or generation request. It excludes forward calls nested inside generation. This is not a token count or a latency measurement.

</details>

## Method

![CoVEx clustering, region merging, textual targets, ranking and verification](assets/Fig3.webp)

1. **Propose regions.** [CoVEx](CoCoA/cocoa_utils.py) groups neighboring patches by color in Lab space and merges candidate boxes.
2. **Identify targets.** The [language model](CoCoA/cocoa_model.py) uses in-context examples to extract objects from the question.
3. **Rank and verify.** [The ranking module](CoCoA/cocoa.py) scores crops with CLIP, then checks object visibility in ranked order.
4. **Answer.** The model uses a selected crop or combines the scene with local views.

## Examples

<details>
<summary>Compare single-object and multi-object predictions from both backbones</summary>

![Single-object and multi-object examples with LLaVA-v1.5 and OneVision](assets/qualitative.png)

</details>

## Environment

| Goal | Platform | What is checked |
|---|---|---|
| Check scoring | Windows, Linux or WSL2 | Synthetic JSONL, NumPy only |
| Exercise inference on CPU | Linux, Python 3.10 | Tiny random LLaVA, Qwen and CLIP models |
| Evaluate 7B checkpoints | Linux or Windows via WSL2 with NVIDIA CUDA | Requires external models and benchmark data |

The manuscript used an NVIDIA A100 80 GB. The CPU tests do not establish the memory requirement or accuracy of a 7B run. Windows and WSL2 instructions have not been tested on a Windows host.

### Windows setup

<details>
<summary>Native PowerShell · check scoring without a GPU</summary>

Install Git and Python 3.10 with the Python launcher. Run the following in a new working directory. Calling the interpreter directly avoids changing the PowerShell execution policy.

```powershell
git clone https://github.com/ziihun/CoCoA.git
cd CoCoA
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy==1.26.4
.\.venv\Scripts\python.exe tests\smoke.py
```

Expected output is `vstar OK` and `hr-bench OK`.

</details>

<details>
<summary>Windows via WSL2 · set up Ubuntu for inference</summary>

Install an NVIDIA driver on Windows for GPU runs. In Administrator PowerShell, install Ubuntu if needed, restart when prompted, then verify the distribution uses version 2.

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

</details>

### Linux and WSL2

Start with Git and Python 3.10.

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

<details>
<summary>Show the six paper presets and implementation notes</summary>

| Backbone | Split | Patch | Cluster | Merge | Expansion | Confidence |
|---|---|---:|---:|---:|---:|---:|
| LLaVA-v1.5 | V* | 8 | 4 | 12 | 5 | 0.7 |
| LLaVA-v1.5 | HR 4K | 8 | 6 | 8 | 20 | 0.9 |
| LLaVA-v1.5 | HR 8K | 16 | 8 | 10 | 20 | 0.8 |
| OneVision | V* | 8 | 7 | 12 | 10 | 0.7 |
| OneVision | HR 4K | 8 | 6 | 8 | 20 | 0.7 |
| OneVision | HR 8K | 48 | 2 | 5 | 20 | 0.8 |

**Implementation notes.** The runner averages Lab values during merging by default. Use `--rgb-pooling` to average RGB before conversion. Each target is ranked against the original proposal set. If no candidate exceeds the threshold, the highest-confidence crop is used. If no target or crop exists, the runner uses the full image and records `fallback_global`. The corrected neighbor indexing and independent ranking can change predictions relative to the archived code. MME-RealWorld-Lite prompt examples were absent from the archive and that split is excluded.

</details>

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
