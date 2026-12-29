import numpy as np
import torch
import math    
from concurrent.futures import ThreadPoolExecutor
from skimage import color

def compute_patch_means(arr, patch_size=8):
    h, w, c = arr.shape
    ph, pw = h // patch_size, w // patch_size
    patch_means = np.zeros((ph, pw, c), dtype=np.float32)
    for i in range(ph):
        for j in range(pw):
            patch = arr[i*patch_size:(i+1)*patch_size,
                        j*patch_size:(j+1)*patch_size]
            patch_means[i, j] = patch.reshape(-1, c).mean(axis=0)
    return patch_means


# ------------------------------------------------------------
# CIEDE 2000
# ------------------------------------------------------------
def ciede2000_torch(l1, a1, b1, l2, a2, b2, device=None):

    if device is None:
        device = l1.device if torch.is_tensor(l1) else "cpu"

    k_l = k_c = k_h = 1.0
    pi = math.pi
    rad30 = math.radians(30)
    rad6 = math.radians(6)
    rad63 = math.radians(63)

    l1 = torch.as_tensor(l1, dtype=torch.float32, device=device)
    a1 = torch.as_tensor(a1, dtype=torch.float32, device=device)
    b1 = torch.as_tensor(b1, dtype=torch.float32, device=device)
    l2 = torch.as_tensor(l2, dtype=torch.float32, device=device)
    a2 = torch.as_tensor(a2, dtype=torch.float32, device=device)
    b2 = torch.as_tensor(b2, dtype=torch.float32, device=device)

    C1 = torch.sqrt(a1**2 + b1**2)
    C2 = torch.sqrt(a2**2 + b2**2)
    C_bar = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt((C_bar**7) / (C_bar**7 + 25**7)))

    a1p = (1 + G) * a1
    a2p = (1 + G) * a2
    C1p = torch.sqrt(a1p**2 + b1**2)
    C2p = torch.sqrt(a2p**2 + b2**2)

    h1 = torch.atan2(b1, a1p)
    h2 = torch.atan2(b2, a2p)
    h1 = torch.where(h1 < 0, h1 + 2 * pi, h1)
    h2 = torch.where(h2 < 0, h2 + 2 * pi, h2)

    dh = h2 - h1
    dh = torch.where(dh > pi, dh - 2 * pi, dh)
    dh = torch.where(dh < -pi, dh + 2 * pi, dh)
    h_bar = (h1 + h2) / 2
    h_bar = torch.where(torch.abs(h1 - h2) > pi, h_bar + pi, h_bar)

    L_bar = (l1 + l2) / 2
    C_bar_p = (C1p + C2p) / 2

    delta_theta = 30 * torch.exp(-((h_bar * 180 / pi - 275) / 25) ** 2)
    Rc = 2 * torch.sqrt((C_bar_p**7) / (C_bar_p**7 + 25**7))
    RT = -Rc * torch.sin(torch.deg2rad(2 * delta_theta))

    T = (
        1
        - 0.17 * torch.cos(h_bar - rad30)
        + 0.24 * torch.cos(2 * h_bar)
        + 0.32 * torch.cos(3 * h_bar + rad6)
        - 0.20 * torch.cos(4 * h_bar - rad63)
    )

    Sl = 1 + (0.015 * (L_bar - 50) ** 2) / torch.sqrt(20 + (L_bar - 50) ** 2)
    Sc = 1 + 0.045 * C_bar_p
    Sh = 1 + 0.015 * C_bar_p * T

    dL = l2 - l1
    dC = C2p - C1p
    dH = 2 * torch.sqrt(C1p * C2p) * torch.sin(dh / 2)

    deltaE = torch.sqrt(
        (dL / (k_l * Sl)) ** 2
        + (dC / (k_c * Sc)) ** 2
        + (dH / (k_h * Sh)) ** 2
        + RT * (dC / (k_c * Sc)) * (dH / (k_h * Sh))
    )

    return deltaE

def precompute_deltaE_maps_batch(patch_means, device=None):

    ph, pw, _ = patch_means.shape
    Lab = torch.as_tensor(patch_means, dtype=torch.float32, device=device)

    directions = {
        (-1, 0): (-1, 0), 
        (1, 0): (1, 0),  
        (0, -1): (0, -1),  
        (0, 1): (0, 1),   
    }

    dE_maps = {}

    for (dy, dx), shift in directions.items():
        shifted = torch.roll(Lab, shifts=(-dy, -dx), dims=(0, 1))

        dE = ciede2000_torch(
            Lab[..., 0], Lab[..., 1], Lab[..., 2],
            shifted[..., 0], shifted[..., 1], shifted[..., 2],
            device=device
        )

        dE = dE.clone()
        if dy == -1:  # up
            dE[0, :] = float("inf")
        elif dy == 1:  # down
            dE[-1, :] = float("inf")
        if dx == -1:  # left
            dE[:, 0] = float("inf")
        elif dx == 1:  # right
            dE[:, -1] = float("inf")

        dE_maps[(dy, dx)] = dE.cpu().numpy()

    return dE_maps

def cluster_similar_patches_lab(patch_means, threshold=6.0, device=None):
    ph, pw, _ = patch_means.shape
    cluster_map = np.full((ph, pw), -1, dtype=int)
    dirs = [(-1,0),(1,0),(0,-1),(0,1)]
    cluster_id = 0

    dE_maps = precompute_deltaE_maps_batch(patch_means, device=device)

    for i in range(ph):
        for j in range(pw):
            if cluster_map[i, j] != -1:
                continue
            cluster_map[i, j] = cluster_id
            stack = [(i, j)]
            while stack:
                y, x = stack.pop()
                for dy, dx in dirs:
                    ny, nx = y + dy, x + dx
                    if not (0 <= ny < ph and 0 <= nx < pw):
                        continue
                    if cluster_map[ny, nx] != -1:
                        continue
                    dE = dE_maps[(dy, dx)][y, x]
                    if dE <= threshold:
                        cluster_map[ny, nx] = cluster_id
                        stack.append((ny, nx))
            cluster_id += 1

    return cluster_map


def extract_bboxes(
    cluster_map,
    img=None,
    patch_size=8,
    min_size=16,
    max_size=512,
    margin_ratio=0.2,
):
    ph, pw = cluster_map.shape
    num_clusters = int(np.max(cluster_map) + 1)
    bboxes = []
    
    W, H = img.size

    for cid in range(num_clusters):
        ys, xs = np.where(cluster_map == cid)
        if len(xs) == 0:
            continue

        x1, x2 = xs.min() * patch_size, (xs.max() + 1) * patch_size
        y1, y2 = ys.min() * patch_size, (ys.max() + 1) * patch_size

        w, h = x2 - x1, y2 - y1
        if w < min_size or h < min_size:
            continue
        if w > max_size or h > max_size:
            continue

        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        new_w = w * (1 + margin_ratio)
        new_h = h * (1 + margin_ratio)

        new_x1 = cx - new_w / 2
        new_y1 = cy - new_h / 2
        new_x2 = cx + new_w / 2
        new_y2 = cy + new_h / 2

        new_x1 = max(0, new_x1)
        new_y1 = max(0, new_y1)
        new_x2 = min(W, new_x2)
        new_y2 = min(H, new_y2)

        bboxes.append((int(new_x1), int(new_y1), int(new_x2), int(new_y2)))

    return bboxes


def merge_bboxes_graph_by_color_similarity(
    bboxes,
    config,
    rgb,
    threshold=8.0,
    max_size=336,
    min_size=8,
    device=None,
    eps=1e-3,
    expand_ratio=1.2,
):

    H, W = rgb.shape[:2]

    if len(bboxes) == 0:
        return []

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if getattr(config, "rgb_pooling", False):
        def bbox_mean_lab(b):
            x1, y1, x2, y2 = map(int, b)
            region = rgb[y1:y2, x1:x2]
            if region.size == 0:
                return np.zeros(3, dtype=np.float32)
            mean_rgb = region.reshape(-1, 3).mean(axis=0)
            mean_lab = color.rgb2lab(mean_rgb[np.newaxis, np.newaxis, :] / 255.0)[0, 0]
            return mean_lab.astype(np.float32)
    else:
        lab = color.rgb2lab(rgb.astype(np.float32) / 255.0)
        def bbox_mean_lab(b):
            x1, y1, x2, y2 = map(int, b)
            region = lab[y1:y2, x1:x2]
            if region.size == 0:
                return np.zeros(3, dtype=np.float32)
            return region.mean(axis=(0, 1)).astype(np.float32)

    boxes = np.array(bboxes, dtype=np.float32)
    means_np = np.stack([bbox_mean_lab(b) for b in boxes]).astype(np.float32)
    means = torch.tensor(means_np, dtype=torch.float32, device=device)

    boxes_t = torch.as_tensor(boxes, dtype=torch.float32, device=device)
    x1, y1, x2, y2 = boxes_t.T

    pairs_list = []
    max_elems = 2_000_000_000 
    chunk = 10000
    N = len(boxes)


    if chunk * N > max_elems:
        chunk = max(1000, max_elems // N)

    j_idx_global = torch.arange(N, device=device)

    for i_start in range(0, N, chunk):
        i_end = min(i_start + chunk, N)
        x1_i, y1_i, x2_i, y2_i = x1[i_start:i_end], y1[i_start:i_end], x2[i_start:i_end], y2[i_start:i_end]

        X1_i, X2_i = x1_i[:, None], x2_i[:, None]
        Y1_i, Y2_i = y1_i[:, None], y2_i[:, None]
        X1_j, X2_j = x1[None, :], x2[None, :]
        Y1_j, Y2_j = y1[None, :], y2[None, :]

        horiz_overlap = (X1_i < X2_j) & (X2_i > X1_j)
        vert_overlap  = (Y1_i < Y2_j) & (Y2_i > Y1_j)

        touching_lr = vert_overlap & (
            (torch.abs(X2_i - X1_j) < eps) | (torch.abs(X1_i - X2_j) < eps)
        )
        touching_tb = horiz_overlap & (
            (torch.abs(Y2_i - Y1_j) < eps) | (torch.abs(Y1_i - Y2_j) < eps)
        )

        touching = touching_lr | touching_tb

        i_idx_global = torch.arange(i_start, i_end, device=device)
        upper_mask = i_idx_global[:, None] <= j_idx_global[None, :]
        touching &= upper_mask
        touching.fill_diagonal_(False)

        nz = torch.nonzero(touching, as_tuple=False)
        if nz.numel() > 0:
            nz[:, 0] += i_start  
            pairs_list.append(nz)

        del touching, touching_lr, touching_tb, horiz_overlap, vert_overlap
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pairs = torch.cat(pairs_list, dim=0) if pairs_list else torch.empty((0, 2), dtype=torch.long)

    n = len(boxes)
    adj_np = np.zeros((n, n), dtype=bool)

    if pairs.shape[0] > 0:
        i_idx, j_idx = pairs[:, 0], pairs[:, 1]
        dE = ciede2000_torch(
            means[i_idx, 0], means[i_idx, 1], means[i_idx, 2],
            means[j_idx, 0], means[j_idx, 1], means[j_idx, 2],
            device=device
        )
        valid = dE < threshold
        i_valid, j_valid = i_idx[valid].cpu().numpy(), j_idx[valid].cpu().numpy()
        adj_np[i_valid, j_valid] = True
        adj_np[j_valid, i_valid] = True

    visited = np.zeros(n, dtype=bool)
    merged_boxes = []
    for i in range(n):
        if visited[i]:
            continue
        cluster = []
        queue = [i]
        while queue:
            idx = queue.pop()
            if visited[idx]:
                continue
            visited[idx] = True
            cluster.append(idx)
            neighbors = np.where(adj_np[idx])[0]
            for nb in neighbors:
                if not visited[nb]:
                    queue.append(nb)

        xs1 = boxes[cluster, 0]
        ys1 = boxes[cluster, 1]
        xs2 = boxes[cluster, 2]
        ys2 = boxes[cluster, 3]
        merged = (float(xs1.min()), float(ys1.min()), float(xs2.max()), float(ys2.max()))
        merged_boxes.append(merged)

    filtered_boxes = []
    for b in merged_boxes:
        w = b[2] - b[0]
        h = b[3] - b[1]
        if not ((min_size < w <= max_size) and (min_size < h <= max_size)):
            continue

        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        w2, h2 = w * expand_ratio / 2, h * expand_ratio / 2

        w2 = min(w2, max_size / 2)
        h2 = min(h2, max_size / 2)

        x1, y1 = cx - w2, cy - h2
        x2, y2 = cx + w2, cy + h2

        x1, y1 = np.clip(x1, 0, W), np.clip(y1, 0, H)
        x2, y2 = np.clip(x2, 0, W), np.clip(y2, 0, H)

        filtered_boxes.append((x1, y1, x2, y2))

    return filtered_boxes


def clip_rank_crops(img, bboxes, target_text, clip_model, clip_processor, device, top_k=30, batch_size=256):

    with ThreadPoolExecutor() as ex:
        crops = list(ex.map(lambda b: img.crop(b), bboxes))
        
    if isinstance(target_text, (list, tuple)):
        target_text = ", ".join(target_text)
    prompt = f"a photo of {target_text}"
    
    clip_model.eval()
    with torch.no_grad():
        text_inputs = clip_processor(text=[prompt], return_tensors="pt").to(device)
        text_emb = clip_model.get_text_features(**text_inputs)
        text_emb /= text_emb.norm(dim=-1, keepdim=True)
        image_embs = []
        for i in range(0, len(crops), batch_size):
            batch = crops[i:i + batch_size]
            inputs = clip_processor(images=batch, return_tensors="pt").to(device)
            img_emb = clip_model.get_image_features(**inputs)
            img_emb /= img_emb.norm(dim=-1, keepdim=True)
            image_embs.append(img_emb)
        image_embs = torch.cat(image_embs, dim=0)
        scores = (image_embs @ text_emb.T).squeeze(-1)
        sort_idx = torch.argsort(scores, descending=True)
        top_k = min(top_k, len(sort_idx))
        ranked_crops = [crops[i] for i in sort_idx[:top_k]]
        ranked_bboxes = [bboxes[i] for i in sort_idx[:top_k]]
        ranked_scores = [scores[i].item() for i in sort_idx[:top_k]]

    return ranked_crops, ranked_bboxes, ranked_scores