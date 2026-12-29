import sys
import argparse
import os
import json
import warnings
warnings.filterwarnings("ignore")
from tqdm import tqdm
from CoCoA.cocoa_model import CoCoAModelGlobalLocal, CoCoAModelLocal
from CoCoA.cocoa import get_cocoa_response

import random
import numpy as np
import torch


def get_chunk(lst, n, k):
    subarrays = [[] for _ in range(n)]
    for i in range(n):
        subarrays[i] = lst[i::n]
    return subarrays[k]

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[INFO] Global seed fixed to {seed}")

import os
    
    
def get_basename(path):
    return os.path.basename(path)

if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--answers-file", type=str, default=None)
    parser.add_argument("--model-path", type=str, default="./your_model_path")
    parser.add_argument("--annotation_path", type=str, default="./your_dataset")
    parser.add_argument("--benchmark",  type=str, choices=["vstar", "hr-bench_4k", "hr-bench_8k", "mme-realworld-lite"], default="vstar")
    parser.add_argument("--direct-answer", action="store_true")
    parser.add_argument('--seed', type=int, default=42)
    
    # cocoa
    parser.add_argument('--cocoa-method', action='store_true')
    
    # cocoa threshold 
    parser.add_argument('--patch-size', type=int, default=8)
    parser.add_argument('--cluster-threshold', type=float, default=4)
    parser.add_argument('--diff-thresholds', type=float, default=8)
    parser.add_argument('--max-size', type=int, default=336)
    parser.add_argument('--min-size', type=int, default=4)
    parser.add_argument('--expand-ratio', type=float, default=3.0)
    parser.add_argument('--clip-batch-size', type=int, default=256)
    parser.add_argument('--top-k', type=int, default=15)
    parser.add_argument('--confidence', type=float, default=0.5)
    parser.add_argument("--onevision-stratege", action="store_true")    
    parser.add_argument("--fallback-global", action="store_true", help="Use the full image if no crop is verified")
    args = parser.parse_args()

    set_seed(args.seed)
    
    model_path = args.model_path
    annoataion_path = args.annotation_path
    benchmark = args.benchmark
    
    base_dir = ["CoCoA", "eval", "answers", benchmark]

    if args.answers_file is None:

        base_dir.append("cocoa")
        base_dir.append(os.path.basename(args.model_path))
        answers_dir = os.path.join(*base_dir)

        os.makedirs(answers_dir, exist_ok=True)
        answers_filename = (
            f"patch_size_{args.patch_size}"
            f"_top_k_{args.top_k}"
            f"_cluster_{args.cluster_threshold}"
            f"_merge_{args.expand_ratio}"
            f"_conf_{args.confidence}"
            f"_margin_{args.diff_thresholds}"
            f"_min_${args.min_size}.jsonl"
        )
        answers_path = os.path.join(answers_dir, answers_filename)
        args.answers_file = os.path.join(answers_dir, answers_filename)
        print(args.answers_file)
            

    config_path = os.path.join(model_path, "config.json")
    config = json.load(open(config_path, "r"))
    if "anyres" in config['image_aspect_ratio']:
        cocoa_model = CoCoAModelGlobalLocal(model_path=model_path, conv_type="qwen_1_5")
    else:
        cocoa_model = CoCoAModelLocal(model_path=model_path, conv_type="v1")
    
    device = cocoa_model.device
    args.max_size = cocoa_model.input_size[0]
    ic_examples_path = f"CoCoA/ic_examples/{benchmark}.json"

    m = json.load(open(os.path.join(annoataion_path, f"{benchmark}/annotation_{benchmark}.json"), "r"))
    m = get_chunk(m, args.num_chunks, args.chunk_idx)

    results_file = open(args.answers_file, 'w')
    for annotation in tqdm(m):
        cocoa_model.call_count = 0 

        response = get_cocoa_response(
            cocoa_model=cocoa_model,
            args=args,
            annotation=annotation,
            ic_examples=json.load(open(ic_examples_path, "r")),
            image_folder=os.path.join(annoataion_path, f"{benchmark}"),
            device=device
        )
                
        annotation['output'] = response
        annotation['model_call_count'] = cocoa_model.call_count
        
        results_file.write(json.dumps(annotation) + "\n")
    results_file.close()

