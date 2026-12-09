import numpy as np
import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights

COCO_CLASSES = FasterRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"]


def load_pretrained_detector(device: str = None):
    """Loads pretrained Faster R-CNN ResNet-50 FPN object detector."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    model.to(device).eval()
    return model


def load_detector(device: str = None):
    return load_pretrained_detector(device=device)


def match_orientation(img_to_align: np.ndarray, target_ref: np.ndarray) -> np.ndarray:
    """Ensures img_to_align has the same portrait/landscape orientation as target_ref."""
    h1, w1 = img_to_align.shape[:2]
    h2, w2 = target_ref.shape[:2]
    if (h1 > w1) != (h2 > w2):
        return np.rot90(img_to_align, k=-1).copy()
    return img_to_align


def find_upright_k(detector, image_rgb: np.ndarray, confidence_threshold: float = 0.5) -> int:
    """Finds the 90-degree counter-clockwise rotation k in {0, 1, 2, 3} that maximizes total detection confidence."""
    if detector is None:
        return 0
    best_k, best_score = 0, -1.0
    for k in range(4):
        rot_img = np.ascontiguousarray(np.rot90(image_rgb, k=k))
        res = run_detector_inference(detector, rot_img, confidence_threshold)
        score_sum = float(np.sum(res["scores"])) if res["count"] > 0 else 0.0
        if score_sum > best_score:
            best_score = score_sum
            best_k = k
    return best_k


@torch.no_grad()
def run_detector_inference(detector, image_rgb: np.ndarray, confidence_threshold: float = 0.5) -> dict:
    """Runs object detection on an HWC float32 RGB image array."""
    if detector is None:
        return {"boxes": np.zeros((0, 4)), "labels": np.array([], dtype=int), "scores": np.array([]), "count": 0}

    device = next(detector.parameters()).device
    img_tensor = torch.from_numpy(np.ascontiguousarray(image_rgb.transpose(2, 0, 1))).float().to(device)
    predictions = detector([img_tensor])[0]

    keep = predictions["scores"] >= confidence_threshold
    boxes = predictions["boxes"][keep].cpu().numpy()
    labels = predictions["labels"][keep].cpu().numpy()
    scores = predictions["scores"][keep].cpu().numpy()
    return {"boxes": boxes, "labels": labels, "scores": scores, "count": int(len(scores))}


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Computes pairwise IoU matrix between two sets of [x1, y1, x2, y2] boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

    inter_x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    inter_y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    inter_x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    inter_y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    union = area_a[:, None] + area_b[None, :] - inter_area
    return inter_area / np.maximum(union, 1e-6)


def compute_scene_agreement(pred_res: dict, ref_res: dict, iou_threshold: float = 0.5) -> float:
    """
    Computes greedy one-to-one F1 agreement (2 * TP / (N_pred + N_ref))
    requiring IoU >= iou_threshold and identical COCO class label.
    """
    n_pred = pred_res["count"]
    n_ref = ref_res["count"]
    if n_pred == 0 and n_ref == 0:
        return 1.0
    if n_pred == 0 or n_ref == 0:
        return 0.0

    iou_mat = compute_iou_matrix(pred_res["boxes"], ref_res["boxes"])
    same_class = pred_res["labels"][:, None] == ref_res["labels"][None, :]
    valid = (iou_mat >= iou_threshold) & same_class

    matched_pred = set()
    matched_ref = set()
    # Sort candidate pairs by descending IoU
    cand_indices = np.argwhere(valid)
    if len(cand_indices) > 0:
        ious = iou_mat[cand_indices[:, 0], cand_indices[:, 1]]
        for idx in np.argsort(-ious):
            pi, ri = int(cand_indices[idx, 0]), int(cand_indices[idx, 1])
            if pi not in matched_pred and ri not in matched_ref:
                matched_pred.add(pi)
                matched_ref.add(ri)

    tp = len(matched_pred)
    return float((2.0 * tp) / (n_pred + n_ref))


def evaluate_detector_comparison(
    detector,
    phone_jpegs: list,
    my_isp_rgbs: list,
    raw_minimal_rgbs: list,
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> tuple[dict, list]:
    """
    Evaluates 3-way object detection across all scenes, returning (results2_dict, per_scene_records).
    """
    if isinstance(phone_jpegs, np.ndarray) and phone_jpegs.ndim == 3:
        phone_jpegs = [phone_jpegs]
    if isinstance(my_isp_rgbs, np.ndarray) and my_isp_rgbs.ndim == 3:
        my_isp_rgbs = [my_isp_rgbs]
    if isinstance(raw_minimal_rgbs, np.ndarray) and raw_minimal_rgbs.ndim == 3:
        raw_minimal_rgbs = [raw_minimal_rgbs]

    phone_counts, isp_counts, min_counts = [], [], []
    phone_scores, isp_scores, min_scores = [], [], []
    agree_isp_vs_phone, agree_min_vs_phone = [], []
    per_scene = []

    for idx, (p_img, m_img, r_img) in enumerate(zip(phone_jpegs, my_isp_rgbs, raw_minimal_rgbs)):
        m_aligned = match_orientation(m_img, p_img)
        r_aligned = match_orientation(r_img, p_img)

        # Rotate all 3 images to the upright orientation determined by the detector
        best_k = find_upright_k(detector, p_img, confidence_threshold)
        if best_k != 0:
            p_img = np.ascontiguousarray(np.rot90(p_img, k=best_k))
            m_aligned = np.ascontiguousarray(np.rot90(m_aligned, k=best_k))
            r_aligned = np.ascontiguousarray(np.rot90(r_aligned, k=best_k))

        p_res = run_detector_inference(detector, p_img, confidence_threshold)
        m_res = run_detector_inference(detector, m_aligned, confidence_threshold)
        r_res = run_detector_inference(detector, r_aligned, confidence_threshold)

        phone_counts.append(p_res["count"])
        isp_counts.append(m_res["count"])
        min_counts.append(r_res["count"])

        phone_scores.extend(p_res["scores"].tolist())
        isp_scores.extend(m_res["scores"].tolist())
        min_scores.extend(r_res["scores"].tolist())

        ag_isp = compute_scene_agreement(m_res, p_res, iou_threshold)
        ag_min = compute_scene_agreement(r_res, p_res, iou_threshold)
        agree_isp_vs_phone.append(ag_isp)
        agree_min_vs_phone.append(ag_min)

        per_scene.append({
            "scene_idx": idx,
            "phone_img": p_img,
            "my_isp_img": m_aligned,
            "min_raw_img": r_aligned,
            "phone_res": p_res,
            "my_isp_res": m_res,
            "min_raw_res": r_res,
            "agree_isp": ag_isp,
            "agree_min": ag_min,
        })

    def _mean_sem(vals):
        arr = np.asarray(vals, dtype=np.float64)
        if len(arr) == 0:
            return [0.0, 0.0]
        sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        return [float(np.mean(arr)), sem]

    summary = {
        "detector_model": "torchvision fasterrcnn_resnet50_fpn",
        "detector_confidence_threshold": float(confidence_threshold),
        "n_detector_scenes": int(len(phone_jpegs)),
        "detections_phone_isp": int(np.sum(phone_counts)),
        "detections_my_isp": int(np.sum(isp_counts)),
        "detections_raw_minimal": int(np.sum(min_counts)),
        "detector_mean_confidence_phone_isp": _mean_sem(phone_scores),
        "detector_mean_confidence_my_isp": _mean_sem(isp_scores),
        "detector_mean_confidence_raw_minimal": _mean_sem(min_scores),
        "detector_agreement_my_isp_vs_phone": _mean_sem(agree_isp_vs_phone),
        "detector_agreement_raw_minimal_vs_phone": _mean_sem(agree_min_vs_phone),
        "detector_agreement_definition": f"One-to-one F1 match with IoU >= {iou_threshold} and identical COCO class against Phone JPEG reference",
    }
    return summary, per_scene


def evaluate_display_stages_on_detector(
    detector,
    isp_eng,
    bayer_raw: np.ndarray,
    phone_jpeg: np.ndarray,
    shading_map=None,
    defect_mask=None,
    denoiser_fn=None,
    confidence_threshold: float = 0.5,
) -> list[dict]:
    """
    Tests incremental display stages on a challenging scene (e.g., dim/backlit/high-ISO)
    to see which stages help, are neutral, or hurt object detection.
    """
    p_res = run_detector_inference(detector, phone_jpeg, confidence_threshold)
    variants = [
        ("1. Minimal Raw (Demosaic only)", ["black_level", "defect", "shading", "white_balance", "demosaic"]),
        ("2. + CCM (Linear sRGB)", ["black_level", "defect", "shading", "white_balance", "demosaic", "ccm"]),
        ("3. + sRGB Tone Curve", ["black_level", "defect", "shading", "white_balance", "demosaic", "ccm", "tone_curve"]),
        ("4. + Unsharp Mask", ["black_level", "defect", "shading", "white_balance", "demosaic", "ccm", "tone_curve", "sharpen"]),
        ("5. Full ISP (+ Denoise)", ["black_level", "defect", "shading", "white_balance", "demosaic", "denoise", "ccm", "tone_curve", "sharpen"]),
    ]

    stage_rows = []
    for label, stages in variants:
        rgb = isp_eng.run_custom_stages(
            bayer_raw,
            stages=stages,
            shading_map=shading_map,
            defect_mask=defect_mask,
            denoiser_fn=denoiser_fn,
        )
        rgb_aligned = match_orientation(rgb, phone_jpeg)
        res = run_detector_inference(detector, rgb_aligned, confidence_threshold)
        ag = compute_scene_agreement(res, p_res, iou_threshold=0.5)
        stage_rows.append({
            "variant": label,
            "detections": res["count"],
            "mean_conf": float(np.mean(res["scores"])) if res["count"] > 0 else 0.0,
            "agreement_vs_phone": ag,
        })
    return stage_rows
