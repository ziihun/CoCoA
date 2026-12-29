# CoCoA

**Training-free region selection for high-resolution visual question answering**

[Method](#method) · [Results](#results) · [Setup](#setup) · [Evaluation](#evaluation) · [Qualitative examples](#qualitative-examples)

What color is the hat? Resizing a street scene to a single vision input can erase the detail needed to answer. CoCoA finds candidate regions at the original resolution, ranks them against the question and asks the multimodal model to verify the most promising crops.

![A hat in a street scene illustrates fixed cropping and CoCoA's adaptive search](assets/Fig1.webp)

## Method

![CoVEx clustering, region merging, textual targets, ranking and verification](assets/Fig3.webp)

1. **Propose regions.** [CoVEx](CoCoA/cocoa_utils.py) groups neighboring patches by color in Lab space and merges candidate boxes.
2. **Identify targets.** The [language model](CoCoA/cocoa_model.py) uses in-context examples to extract objects from the question.
3. **Rank and verify.** [RaViT](CoCoA/cocoa.py) scores crops with CLIP, then checks object visibility in ranked order.
4. **Answer.** The model uses a selected crop or combines the scene with local views.

## Results

Reported values from Figure 2. These are manuscript results, not a fresh run of this repository.

| Backbone | Method | Overall ↑ | FPs ↓ | Cover ↑ |
|---|---|---:|---:|---:|
| LLaVA-v1.5-7B | Zoom Eye | 76.96 | 88.45 | 47.35 |
| | **CoCoA** | **80.63** | **19.08** | **80.82** |
| LLaVA-OV-7B | Zoom Eye | 87.96 | 78.14 | 59.56 |
| | **CoCoA** | **92.15** | **27.86** | **84.23** |

![Comparison across accuracy, localization and forward passes](assets/Fig2.webp)

The runner records one call per top-level forward or generation request. It excludes forward calls nested inside generation. This is not a token count or a latency measurement.

## Setup

Suggested starting environment for Linux with Python 3.10, Git and a FlashAttention-compatible CUDA toolchain. Full GPU installation and inference remain unverified.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel packaging ninja
python -m pip install -r requirements.txt
python -m pip install flash-attn==2.5.7 --no-build-isolation
python -m spacy download en_core_web_sm
python tests/smoke.py
```

The smoke test uses synthetic predictions and NumPy only. It checks both scoring scripts without downloading weights.

## Evaluation

Run from the repository root. Supply a local LLaVA checkpoint with its config and vision tower. Keep lowercase `qwen` in the OneVision checkpoint path and `v1.5` in the LLaVA-v1.5 path. The loader uses those strings for model selection. CLIP uses `openai/clip-vit-large-patch14-336`.

Prepare a JSON array at `data/<benchmark>/annotation_<benchmark>.json`. Each row needs `question`, `input_image` relative to the benchmark directory, `answer_type` and `options`. The examples in [ic_examples](CoCoA/ic_examples) are prompts, not evaluation data.

| Benchmark | Required fields and conventions |
|---|---|
| vstar | Set `answer_type` to `logits_match`. Provide `test_type` and answer strings in `options`. The scorer assumes the correct option is first. |
| hr-bench_4k, hr-bench_8k | Set `answer_type` to `option_list`. Provide `category`, formatted option blocks in `options` and matching letters in `answer`, one per block. |

```bash
bash scripts/evaluate.sh vstar models/llava-v1.5-7b data
bash scripts/evaluate.sh hr-bench_4k models/llava-onevision-qwen2-7b-si data --onevision-stratege
bash scripts/evaluate.sh hr-bench_8k models/llava-onevision-qwen2-7b-si data --onevision-stratege
```

Each run writes a distinct JSONL file under `outputs/` and prints scores. The original spelling of `--onevision-stratege` is intentional. For local-only runs with no verified crop, add `--fallback-global` to use the full image instead of failing. This optional behavior differs from the archived code. Record its use when comparing results.

## Qualitative examples

![Single-object and multi-object examples with LLaVA-v1.5 and OneVision](assets/qualitative.png)

## Acknowledgments

The implementation builds on [ZoomEye](https://github.com/om-ai-lab/ZoomEye/tree/ef0daf45ebe0e2ee8e6940e17a5e131be02c7350), [LLaVA](https://github.com/haotian-liu/LLaVA) and [CLIP](https://github.com/openai/CLIP). The LLaVA dependency is pinned to the ZoomEye revision used in development. Model weights, benchmark images, prepared annotations and original prediction logs are not distributed here.
