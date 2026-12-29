import torch
from torch.nn import CrossEntropyLoss
from abc import ABC, abstractmethod
from typing import List
from PIL import Image
import numpy as np

from transformers import AutoTokenizer
from transformers import CLIPModel, CLIPProcessor
from llava.model.language_model.llava_qwen import LlavaQwenForCausalLM
from llava.model.language_model.llava_llama import LlavaLlamaForCausalLM, LlavaConfig
from llava.utils import disable_torch_init
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token, process_images

from CoCoA.utils import *
from functools import wraps


class CoCoA(ABC):
    def __init__(self, model_path: str, conv_type: str = "qwen_1_5", device: str = "cuda:0", torch_dtype=torch.float16, attn_implementation="flash_attention_2", padding_side="left", **kwargs) -> None:
        disable_torch_init()
        self.device = device
        self.dtype = torch_dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, padding_side=padding_side)
        self.tokenizer.padding_side = padding_side
        print("padding side:", self.tokenizer.padding_side)
        
        if conv_type == "qwen_1_5":
            self.model = LlavaQwenForCausalLM.from_pretrained(
                model_path,
                low_cpu_mem_usage=True,
                torch_dtype=self.dtype,
                attn_implementation=attn_implementation,
            )
        else:
            llava_cfg = LlavaConfig.from_pretrained(model_path)
            if "v1.5" in model_path.lower():
                llava_cfg.delay_load = True
            self.model = LlavaLlamaForCausalLM.from_pretrained(
                model_path,
                low_cpu_mem_usage=True,
                torch_dtype=self.dtype,
                attn_implementation=attn_implementation,
                config=llava_cfg
            )
        print("model:", type(self.model))
        self.model.config.tokenizer_padding_side = padding_side
        if not getattr(self.model.config, "image_aspect_ratio", None):
            self.model.config.image_aspect_ratio = "pad"
        self.model.to(self.device)

        vision_tower = self.model.get_vision_tower()
        if not vision_tower.is_loaded:
            vision_tower.load_model(device_map=self.device)
            vision_tower.to(device=self.device, dtype=torch.float16)
        self.image_processor = vision_tower.image_processor

        self.conv_type = conv_type

        self.input_size = (self.image_processor.crop_size['width'], self.image_processor.crop_size['height'])
        print("input size:", self.input_size)
        
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14-336").to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14-336")
        
        self._wrap_model_calls(self.model)
        self.init_prompts()
        self.init_index_yes_no()

    @abstractmethod
    def init_prompts(self):
        pass

    def _wrap_model_calls(self, model):
        import types
        from functools import wraps
        from abc import ABC, abstractmethod
        self.call_count = 0
        self.forward_count = 0
        self.generate_count = 0
        self._in_generate = 0 

        orig_forward = getattr(model.__class__, "forward", None)
        orig_generate = getattr(model.__class__, "generate", None)

        # --- forward wrap ---
        if orig_forward:
            @wraps(orig_forward)
            def wrapped_forward(this, *args, **kwargs):
                if self._in_generate == 0:
                    self.forward_count += 1
                    self.call_count += 1
                return orig_forward(this, *args, **kwargs)
            model.forward = types.MethodType(wrapped_forward, model)

        # --- generate wrap ---
        if orig_generate:
            @wraps(orig_generate)
            def wrapped_generate(this, *args, **kwargs):
                self.generate_count += 1
                self.call_count += 1
                self._in_generate += 1
                try:
                    return orig_generate(this, *args, **kwargs)
                finally:
                    self._in_generate -= 1
            model.generate = types.MethodType(wrapped_generate, model)

    def init_index_yes_no(self):
        print("Yes:",self.tokenizer("Yes").input_ids)
        print("No:",self.tokenizer("No").input_ids)
        if len(self.tokenizer("Yes").input_ids) == 1 and len(self.tokenizer("No").input_ids) == 1: 
            self.index_yes = self.tokenizer("Yes").input_ids[0]
            self.index_no = self.tokenizer("No").input_ids[0]
        else:
            assert len(self.tokenizer("Yes").input_ids) == 2 and len(self.tokenizer("No").input_ids) == 2
            self.index_yes = self.tokenizer("Yes").input_ids[1]
            self.index_no = self.tokenizer("No").input_ids[1]
        print("index_yes:", self.index_yes)
        print("index_no:", self.index_no)
    
    @abstractmethod
    def get_prompt_tag(self, image_list: List[Image.Image]):
        pass

    @abstractmethod
    def process_image_list_to_tensor(self, image_list: List[Image.Image]):
        pass
    
    def get_prompt_from_qs(self, qs, response=None, show_prompt=False):
        conv = conv_templates[self.conv_type].copy()
        conv.append_message(conv.roles[0], qs)
        conv.append_message(conv.roles[1], response)
        prompt = conv.get_prompt()
        return prompt


    
    @torch.no_grad()
    def ravit_best_crop_finding(self, image_list, bboxes, obj, conf_thresh):
        confidence_type = "existence"
        prompt_tag = self.get_prompt_tag([image_list[0]])
        qs = (self.prompts[prompt_tag]["pre_information"]+ self.prompts[prompt_tag][f"{confidence_type}_prompt"].format(obj))
        prompt = self.get_prompt_from_qs(qs)

        best_crop, best_bbox = None, None
        best_conf = float("-inf")

        for idx, (img, bbox) in enumerate(zip(image_list, bboxes)):
            image_tensor, image_sizes = self.process_image_list_to_tensor([img])
            input_ids = tokenizer_image_token(
                prompt,
                self.tokenizer,
                IMAGE_TOKEN_INDEX,
                return_tensors="pt",
            ).unsqueeze(0).to(self.device)

            outputs = self.model(
                input_ids,
                images=image_tensor,
                image_sizes=image_sizes,
                modalities=["image"],
                return_dict=True,
            )

            conf = self._cal_confidence(outputs)

            if conf > best_conf:
                best_conf = conf
                best_crop = img
                best_bbox = bbox

            if conf >= conf_thresh:
                return best_crop, best_bbox

        return best_crop, best_bbox

    @torch.no_grad()
    def _cal_confidence(self, outputs):
        logits_yesno = outputs.logits[0, -1, [self.index_yes, self.index_no]]
        confidence = torch.softmax(logits_yesno, dim=-1)[0] 
        confidence = 2 * (confidence.item() - 0.5) # [-1, 1]
        return confidence
    

    @torch.inference_mode()
    def cocoa_free_form_using_nodes(self, image_list, question, annotation):
        
        prompt_tag = self.get_prompt_tag(image_list)
        
        if len(image_list) > 1:
            qs = self.prompts[prompt_tag]["basic"](image_list) + question
            prompt = self.get_prompt_from_qs(qs)
        else:
            qs = self.prompts[prompt_tag]["pre_information"] + question
            prompt = self.get_prompt_from_qs(qs)

        image_tensor, image_sizes = self.process_image_list_to_tensor(image_list)
        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)
        
        output_ids = self.model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                images=image_tensor,
                image_sizes=image_sizes,
                do_sample=False,
                temperature=0,
                max_new_tokens=256,
            )
        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
        
        return outputs

    @torch.inference_mode()
    def cocoa_multiple_choices_inference(self, image_list, question, options, annotation):
    
        if len(image_list) > 1:
            prompt_tag = self.get_prompt_tag(image_list)
            qs = self.prompts[prompt_tag]["basic"](image_list) + question
            prompt = self.get_prompt_from_qs(qs)
            image_tensor, image_sizes = self.process_image_list_to_tensor(image_list)
            
        else:
            prompt_tag = self.get_prompt_tag(image_list)
            qs = self.prompts[prompt_tag]["pre_information"] + question
            prompt = self.get_prompt_from_qs(qs)
            image_tensor, image_sizes = self.process_image_list_to_tensor(image_list)

        question_input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)

        output_question = self.model(
            question_input_ids,
            use_cache=True,
            images=image_tensor,
            image_sizes=image_sizes)

        question_logits = output_question.logits
        question_past_key_values = output_question.past_key_values

        loss_list = []

        for option in options:
            full_prompt = self.get_prompt_from_qs(qs, option)
            full_input_ids = tokenizer_image_token(full_prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(self.device)
            option_answer_input_ids = full_input_ids[:, question_input_ids.shape[1]:]

            output_option = self.model(input_ids=option_answer_input_ids,
                                use_cache=True,
                                attention_mask=torch.ones(1, question_logits.shape[1]+option_answer_input_ids.shape[1], device=full_input_ids.device),
                                past_key_values=question_past_key_values)
            
            logits = torch.cat([question_logits[:, -1:], output_option.logits[:, :-1]], 1)

            loss_fct = CrossEntropyLoss()
            logits = logits.view(-1, self.model.config.vocab_size)
            labels = option_answer_input_ids.view(-1)
            loss = loss_fct(logits, labels)
            loss_list.append(loss)

        option_chosen = torch.stack(loss_list).argmin()

        return option_chosen.cpu().item()

    @torch.no_grad()
    def generate_visual_cues_using_ic(self, ic_examples, question: str, split_tag = r' and |, '):
        ic_question_template = ic_examples["question_template"]
        ic_question_list = ic_examples["question_list"]
        ic_response_list = ic_examples["response_list"]
        fs_prompt = []
        for q, a in zip(ic_question_list, ic_response_list):
            fs_prompt.append((ic_question_template.format(q), a))
        conv = conv_templates[self.conv_type].copy()
        for qa in fs_prompt:
            conv.append_message(conv.roles[0], qa[0])
            conv.append_message(conv.roles[1], qa[1])
        conv.append_message(conv.roles[0], ic_question_template.format(question))
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        input_ids = self.tokenizer(prompt, return_tensors='pt').input_ids.to(self.device)

        output_ids = self.model.generate(
            input_ids,
            attention_mask=torch.ones_like(input_ids),
            images=None,
            do_sample=False,
            temperature=0,
            max_new_tokens=256,
        )
        outputs = self.tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0]
        targets_sentence = extract_targets(outputs)
        if targets_sentence is not None:
            targets = split_targets_sentence(targets_sentence, split_tag)
        else:
            targets = []
        
        return targets
    

class CoCoAModelLocal(CoCoA):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
    
    def init_prompts(self):
        self.prompts = {
            "local":{
                "pre_information": f"{DEFAULT_IMAGE_TOKEN}\n",
                "latent_prompt": "According to your common sense knowledge and the content of the image, is it possible to find a {} in the image? Answer Yes or No and tell the reason.",
                "existence_prompt": "Is a {} visible in the image? Answer only with 'Yes' or 'No'.",
                "answering_prompt": "Question: {}\nCould you answer the question based on the the available visual information? Answer Yes or No.",
            }
        }
    
    def get_prompt_tag(self, image_list):
        return "local"
    
    def process_image_list_to_tensor(self, image_list):
        image_tensor = process_images(image_list, self.image_processor, self.model.config)
        image_tensor = [_image.to(dtype=self.dtype, device=self.device) for _image in image_tensor]
        image_sizes = [image.size for image in image_list]
        return image_tensor, image_sizes
    

class CoCoAModelGlobalLocal(CoCoA):
    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.set_anyres_num(kwargs.get("max_anyres_num", 12))
    
    def set_anyres_num(self, max_anyres_num):
        patch_size = self.input_size[0]
        new_possible_resolutions = []
        for p in self.model.config.image_grid_pinpoints:
            x = p[0] // patch_size
            y = p[1] // patch_size
            if x * y <= max_anyres_num:
                new_possible_resolutions.append(p)
        self.model.config.image_grid_pinpoints = new_possible_resolutions
        print("new_image_grid_pinpoints:", self.model.config.image_grid_pinpoints)
        self.max_anyres_num = max_anyres_num
    
    def init_prompts(self):
        self.prompts = {
            "global":{
                "pre_information": f"{DEFAULT_IMAGE_TOKEN}\n",
                "latent_prompt": "According to your common sense knowledge and the content of image, is it possible to find a {} by further zooming in the image? Answer Yes or No and tell the reason.",
                "existence_prompt": "Is a {} visible in the image? Answer only with 'Yes' or 'No'.",       
                "answering_prompt": "Question: {}\nCould you answer the question based on the the available visual information? Answer Yes or No.",
            },
            "zoom":{
                "pre_information": f"{DEFAULT_IMAGE_TOKEN}\nThis is the main image, and the section enclosed by the red rectangle is the focus region.\n{DEFAULT_IMAGE_TOKEN}\nThis is the zoomed-in view of the focus region.\n",
                "latent_prompt": "According to your common sense knowledge and the content of the zoomed-in view, along with its location in the image, is it possible to find a {} by further zooming in the current view? Answer Yes or No and tell the reason.",
                "existence_prompt": "Is there a {} in the zoomed-in view? Answer Yes or No.",
                "answering_prompt": "Question: {}\nCould you answer the question based on the the available visual information? Answer Yes or No.",
                "basic": lambda image_list: f"{DEFAULT_IMAGE_TOKEN}\n" * len(image_list),
            },
        }
    
    def get_prompt_tag(self, image_list):
        if len(image_list) == 1:
            prompt_tag = "global"
        elif len(image_list) >= 2:
            prompt_tag = "zoom"
        else:
            raise ValueError(f"Invalid image_list length: {len(image_list)}")
        return prompt_tag

    def process_image_list_to_tensor(self, image_list):
        image_tensor = process_images(image_list, self.image_processor, self.model.config)
        image_tensor = [_image.to(dtype=self.dtype, device=self.device) for _image in image_tensor]
        image_tensor = [_image[[0], ...] if _image.shape[0]==2 else _image for _image in image_tensor]
        image_sizes = [image.size for image in image_list]
        return image_tensor, image_sizes



    