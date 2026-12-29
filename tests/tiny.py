"""Offline CPU integration check using tiny random weights, no accuracy claims."""
import os
os.environ["HF_HUB_OFFLINE"] = "1"
from pathlib import Path
import tempfile
import json
import torch
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (CLIPConfig, CLIPImageProcessor, CLIPModel, PreTrainedTokenizerFast,
                          BatchEncoding)
from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM
from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from CoCoA.cocoa_model import CoCoAModelGlobalLocal, CoCoAModelLocal
from CoCoA.cocoa import covex, get_cocoa_response
from CoCoA.eval.perform_cocoa import parse_args, inputs, PRESETS
from CoCoA.utils import include_pronouns

torch.set_num_threads(1)
torch.manual_seed(42)
small = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4)
clip = CLIPModel(CLIPConfig(text_config=dict(**small, vocab_size=64),
                            vision_config=dict(**small, image_size=16, patch_size=8),
                            projection_dim=16)).eval()
processor = CLIPImageProcessor(size={"shortest_edge":16}, crop_size={"width":16,"height":16})
tok = Tokenizer(models.WordLevel({"?":0,"Yes":1,"No":2,"blue":3,"red":4,"car":5}, unk_token="?"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="?", model_input_names=["input_ids", "attention_mask"])


class Tower(torch.nn.Module):
    def forward(self, images):
        return clip.vision_model(pixel_values=images).last_hidden_state[:, 1:]


def process(text=None, images=None, **kwargs):
    if text:
        return tokenizer(text, **kwargs)
    return BatchEncoding(dict(processor(images=images, **kwargs)))


def run(root, family):
    ov = family == "onevision"
    cls, cfg, backbone = ((CoCoAModelGlobalLocal, LlavaQwenConfig, LlavaQwenForCausalLM)
                          if ov else (CoCoAModelLocal, LlavaConfig, LlavaLlamaForCausalLM))
    model = object.__new__(cls)
    model.device, model.dtype = "cpu", torch.float32
    model.conv_type = "qwen_1_5" if ov else "v1"
    model.model = backbone(cfg(**small, num_key_value_heads=4, vocab_size=64,
                               image_aspect_ratio="anyres" if ov else "pad", image_grid_pinpoints=[[16,16],[32,16]], max_position_embeddings=1024)).eval()
    model.model.get_model().vision_tower = Tower()
    model.model.get_model().mm_projector = torch.nn.Identity()
    model.image_processor = processor
    model.clip_model, model.clip_processor = clip, process
    model.tokenizer = tokenizer
    model.init_prompts()
    model.init_index_yes_no()
    model._wrap_model_calls(model.model)
    # Limit random decoding to two tokens for CI.
    generate = model.model.generate
    def short_generate(*args, **kwargs):
        kwargs["max_new_tokens"] = 2
        return generate(*args, **kwargs)
    model.model.generate = short_generate
    extract = model.generate_visual_cues_using_ic
    # Fixed targets isolate visual search from the random generator.
    model.generate_visual_cues_using_ic = lambda *_: ["red car", "blue car"]
    (root / "config.json").write_text(json.dumps({"model_type": cfg.model_type}))
    for bench in PRESETS[family]:
        folder = root / bench
        folder.mkdir(exist_ok=True)
        image = Image.new("RGB", (192, 96), "red")
        image.paste("blue", (96, 0, 192, 96))
        image.save(folder / "test.png")
        row = dict(input_image="test.png", question="Color?", options=["red","blue"],
                   test_type="attr", category="color", answer=["A","B"])
        (folder / f"annotation_{bench}.json").write_text(json.dumps([row]))
        args = parse_args(["--model-path", str(root), "--annotation-path", str(root), "--benchmark", bench])
        args.max_size = 336
        folder, rows, examples = inputs(args)
        assert args.onevision_stratege == ov
        assert len(covex(image, args, "cpu")) == 2
        if bench == "vstar":
            assert isinstance(extract(examples, row["question"]), list)
            out = get_cocoa_response(model, args, rows[0], examples, "cpu", str(folder))
            assert out in (0, 1) and rows[0]["searched_bbox"] and model.call_count > 0
            args.patch_size = 512
            get_cocoa_response(model, args, rows[0], examples, "cpu", str(folder))
            assert rows[0]["fallback_global"]
        else:
            out = get_cocoa_response(model, args, rows[0], examples, "cpu", str(folder))
            assert len(out) == 2 and all(isinstance(x, str) for x in out)
            assert rows[0]["searched_bbox"]
        print(family, bench, "OK")


assert include_pronouns("he")
with tempfile.TemporaryDirectory() as d:
    for family in PRESETS:
        run(Path(d), family)
