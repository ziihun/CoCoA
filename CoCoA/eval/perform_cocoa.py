"""Run the six V* / HR-Bench settings from Appendix A, Table A.1."""
import argparse
import json
import random
from pathlib import Path

# patch size, clustering threshold, merging threshold, expansion, verification
PRESETS = {
    "local": {"vstar": (8, 4, 12, 5, .7), "hr-bench_4k": (8, 6, 8, 20, .9),
              "hr-bench_8k": (16, 8, 10, 20, .8)},
    "onevision": {"vstar": (8, 7, 12, 10, .7), "hr-bench_4k": (8, 6, 8, 20, .7),
                  "hr-bench_8k": (48, 2, 5, 20, .8)},
}
FIELDS = ("patch_size", "cluster_threshold", "diff_thresholds", "expand_ratio", "confidence")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", required=True, type=Path)
    p.add_argument("--annotation_path", "--annotation-path", required=True, type=Path)
    p.add_argument("--benchmark", choices=PRESETS["local"], default="vstar")
    p.add_argument("--answers-file", type=Path)
    p.add_argument("--num-chunks", type=int, default=1)
    p.add_argument("--chunk-idx", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    for key in FIELDS:
        p.add_argument("--" + key.replace("_", "-"), type=int if key == "patch_size" else float)
    p.add_argument("--top-k", type=int, default=15)
    p.add_argument("--clip-batch-size", type=int, default=256)
    p.add_argument("--rgb-pooling", action="store_true", help="Average RGB before conversion to Lab")
    p.add_argument("--onevision", "--onevision-stratege", dest="onevision_stratege", action="store_true")
    p.add_argument("--attention", choices=["eager", "flash_attention_2"], default="eager")
    p.add_argument("--check-only", action="store_true", help="Validate inputs without loading weights")
    p.add_argument("--fallback-global", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not 0 <= args.chunk_idx < args.num_chunks:
        p.error("chunk index must be in [0, num-chunks)")
    config = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    args.onevision_stratege |= ("anyres" in str(config.get("image_aspect_ratio", ""))
                               or config.get("model_type") == "llava_qwen")
    family = "onevision" if args.onevision_stratege else "local"
    for key, default in zip(FIELDS, PRESETS[family][args.benchmark]):
        if getattr(args, key) is None:
            setattr(args, key, default)
    if min(args.top_k, args.clip_batch_size, args.patch_size, args.expand_ratio) <= 0:
        p.error("crop sizes, batch size and top-k must be positive")
    return args


def inputs(args):
    folder = args.annotation_path / args.benchmark
    rows = json.loads((folder / f"annotation_{args.benchmark}.json").read_text(encoding="utf-8"))
    examples = Path(__file__).resolve().parents[1] / "ic_examples" / (args.benchmark + ".json")
    prompts = json.loads(examples.read_text(encoding="utf-8"))
    rows = rows[args.chunk_idx::args.num_chunks]
    if not rows:
        raise ValueError("No examples in this split")
    for i, row in enumerate(rows):
        if not (folder / row["input_image"]).is_file():
            raise FileNotFoundError(folder / row["input_image"])
        if not row.get("question") or not isinstance(row.get("options"), list) or not row["options"]:
            raise ValueError(f"Invalid question or options at row {i}")
        vstar = args.benchmark == "vstar"
        expected = "logits_match" if vstar else "option_list"
        if row.setdefault("answer_type", expected) != expected or ("test_type" if vstar else "category") not in row:
            raise ValueError(f"Invalid benchmark schema at row {i}")
        if not vstar and len(row.get("answer", [])) != len(row["options"]):
            raise ValueError(f"Unmatched HR-Bench answers at row {i}")
    return folder, rows, prompts


def main():
    args = parse_args()
    folder, rows, prompts = inputs(args)
    print(len(rows), "examples", {k: getattr(args, k) for k in FIELDS})
    if args.check_only:
        return
    import numpy as np
    import torch
    from tqdm import tqdm
    if not torch.cuda.is_available():
        raise RuntimeError("Full evaluation requires CUDA. Use --check-only to validate data.")
    from CoCoA.cocoa_model import CoCoAModelGlobalLocal, CoCoAModelLocal
    from CoCoA.cocoa import get_cocoa_response
    from CoCoA.utils import language_model
    language_model()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    cls = CoCoAModelGlobalLocal if args.onevision_stratege else CoCoAModelLocal
    model = cls(model_path=str(args.model_path), conv_type="qwen_1_5" if args.onevision_stratege else "v1",
                attn_implementation=args.attention)
    args.max_size = model.input_size[0]
    path = args.answers_file or Path("outputs") / f"{args.benchmark}-{args.chunk_idx}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        raise FileExistsError(f"Choose a new --answers-file to preserve {path}")
    with path.open("w", encoding="utf-8") as out:
        for row in tqdm(rows):
            model.call_count = 0
            row["output"] = get_cocoa_response(model, args, row, prompts, model.device, str(folder))
            row["model_call_count"] = model.call_count
            print(json.dumps(row), file=out, flush=True)


if __name__ == "__main__":
    main()
