from CoCoA.cocoa_model import CoCoA
from CoCoA.utils import include_pronouns
from PIL import Image
import os

from skimage import color
import numpy as np

from CoCoA.cocoa_utils import *

def covex(img, config, device):

    rgb = np.array(img)
    
    patch_means_rgb = compute_patch_means(rgb, patch_size=config.patch_size)
    patch_means = color.rgb2lab(patch_means_rgb / 255.0)  
    
    cluster_map = cluster_similar_patches_lab(patch_means, threshold=config.cluster_threshold, device=device)
    bboxes = extract_bboxes(
        cluster_map,
        img,
        patch_size=config.patch_size,
        min_size=1,
        max_size=config.max_size,
        margin_ratio=0,
    )
    
    merged_bboxes = merge_bboxes_graph_by_color_similarity(
        bboxes=bboxes,
        config=config,
        rgb=rgb,
        threshold=config.diff_thresholds,
        device=device,
        max_size=config.max_size,
        min_size=1,
        expand_ratio=config.expand_ratio,
    )
    
    return merged_bboxes

def ravit(model, args, bboxes, images, obj, device):
    
    clip_sorted_results = {}
    
    if len(obj) == 1:
        single_obj = obj[0]
        crops, bboxes, scores = clip_rank_crops(
            images, bboxes, single_obj, 
            model.clip_model, model.clip_processor, device,
            top_k=args.top_k, batch_size=args.clip_batch_size
        )
        clip_sorted_results[single_obj] = {
            "crops": crops,
            "bboxes": bboxes,
            "scores": scores
        }
    else:
        for single_obj in obj:
            crops, bboxes, scores = clip_rank_crops(
                images, bboxes, single_obj, 
                model.clip_model, model.clip_processor, device,
                top_k=args.top_k, batch_size=args.clip_batch_size
            )
            
            clip_sorted_results[single_obj] = {
                "crops": crops,
                "bboxes": bboxes,
                "scores": scores
            }

    best_results = []
        
    for objs in obj:
        
        entry = clip_sorted_results[objs] 
        crops  = entry["crops"]
        bboxes = entry["bboxes"]

        best_crop, best_bbox = model.ravit_best_crop_finding(
            image_list=crops,
            bboxes=bboxes,
            obj = objs,
            conf_thresh = args.confidence
        )
        
        if best_crop is not None:
            best_results.append((best_crop, best_bbox, objs))
        else:
            print(f"[{objs}] ⚠️ no confident crop found.")
            
    return best_results

def get_cocoa_response(
        cocoa_model: CoCoA,
        args,
        annotation,
        ic_examples,
        device,
        image_folder: str = None,
    ):

    input_image = annotation['input_image']
    if image_folder is not None:
        input_image = os.path.join(image_folder, input_image)
    question = annotation['question']
    options = annotation.get('options', None)


    targets = cocoa_model.generate_visual_cues_using_ic(ic_examples, question)
    targets = [t for t in targets if not include_pronouns(t)]                
    global_image = Image.open(input_image).convert('RGB')
    
    bboxes = covex(global_image, args, device)

    if not bboxes or len(bboxes) == 0:
        best_crop = None
    else:
        best_crop = ravit(
            model = cocoa_model,
            args = args,
            bboxes = bboxes,
            images = global_image,
            obj = targets,
            device=device
        )

 
    annotation['targets'] = targets    
    answer_type = annotation.get('answer_type', 'free_form')

    image_list = []
    
    if not best_crop and getattr(args, "fallback_global", False):
        image_list = [global_image]
        annotation["fallback_global"] = True
    elif args.onevision_stratege:
        image_list = [global_image]
        
        if not best_crop:  
            union_bbox = None
            union_image = None


        elif len(best_crop) > 1:
            all_bboxes = [crop[1] for crop in best_crop]
            x1 = min(b[0] for b in all_bboxes)
            y1 = min(b[1] for b in all_bboxes)
            x2 = max(b[2] for b in all_bboxes)
            y2 = max(b[3] for b in all_bboxes)
            union_bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
            union_image = global_image.crop(union_bbox)
        else:
            union_bbox = tuple(int(round(v)) for v in best_crop[0][1])
            union_image = best_crop[0][0]


        if best_crop:
            if len(best_crop) > 1:
                image_list.append(union_image)
            image_list += [crop[0] for crop in best_crop]

        if best_crop is not None:
            annotation["searched_bbox"] = [crop[1] for crop in best_crop]
            annotation["union_bbox"] = [union_bbox]
        
    else:
        if len(best_crop) > 1:
            all_bboxes = [crop[1] for crop in best_crop]

            x1 = min(b[0] for b in all_bboxes)
            y1 = min(b[1] for b in all_bboxes)
            x2 = max(b[2] for b in all_bboxes)
            y2 = max(b[3] for b in all_bboxes)

            merged_bbox = (int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
            annotation['searched_bbox'] = [merged_bbox]
            image_list = global_image.crop(merged_bbox)

        else:
            single_bbox = tuple(int(round(v)) for v in best_crop[0][1])
            annotation['searched_bbox'] = [single_bbox]
            image_list = best_crop[0][0]


        image_list = [image_list]

        
    if answer_type == "logits_match":
        option_choose = cocoa_model.cocoa_multiple_choices_inference(image_list, question, options, annotation)
        return option_choose
    elif answer_type == "option_list":
        answers = []
        for option_str in options:
            question_input = format_question(question, option_str)
            answers.append(cocoa_model.cocoa_free_form_using_nodes(image_list, question_input, annotation))
        return answers
    elif args.benchmark=="mme-realworld-lite" :
        question_input = format_question_multichoice(question, options)
        response = cocoa_model.cocoa_free_form_using_nodes(image_list, question_input, annotation)
        return response
    else:
        raise NotImplementedError
    
def format_question(question, option_str):
    return question + '\n' + option_str + 'Answer the option letter directly.'

def format_question_multichoice(question, options):
    ret = question
    for o in options:
        ret += '\n'
        ret += o
    # This prompt is copied from the original paper of MME-RealWorld-lite
    ret += '\nSelect the best answer to the above multiple-choice question based on the image. Respond with only the letter (A, B, C, D, or E) of the correct option.\nThe best answer is:'
    return ret