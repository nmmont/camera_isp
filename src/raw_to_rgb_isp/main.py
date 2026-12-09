import argparse
import gc
import glob
import os
import sys

import cv2
import numpy as np
import rawpy
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch
from torch.utils.data import DataLoader

# Ensure `src` is importable regardless of current working directory
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_PATH = os.path.join(ROOT, "src") if os.path.exists(os.path.join(ROOT, "src")) else ROOT
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from raw_to_rgb_isp import (
    demosaic,
    denoiser_net,
    denoising_classical,
    deployment,
    detector_eval,
    isp_preprocessing,
    metrics,
    noise_dataset,
    pipeline,
    report_generator,
    utils,
)

LINEAR_STAGES = ["black_level", "defect", "shading", "white_balance", "demosaic"]


def _format_burst_log_label(stage_key: str, meta_lookup: dict) -> str:
    meta = meta_lookup.get(stage_key, {})
    isos = meta.get("isos", [])
    shutters = meta.get("shutter_speeds", [])

    iso_str = ", ".join(str(i) for i in isos) if isos else "N/A"
    shutter_str = ", ".join(str(s) for s in shutters) if shutters else "N/A"
    return f"{stage_key}, ISO: {iso_str}, Shutter Speed: {shutter_str}"


def _mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return None
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return [float(np.mean(arr)), std]


def _mean_sem(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return [float(np.mean(arr)), sem]



def parse_args():
    parser = argparse.ArgumentParser(description="EE 513 Project 2: Fast JSON Population Runner")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--p1-results",
        default="data/camera_characterization.json",
        help="Path to Project 1 characterization JSON",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Denoiser U-Net training epochs")
    parser.add_argument("--num-patches", type=int, default=1500, help="Synthetic training patch count")
    parser.add_argument("--conf-thresh", type=float, default=0.5, help="Object detector score threshold")
    parser.add_argument("--iou-thresh", type=float, default=0.5, help="Object detector IoU threshold")
    parser.add_argument(
        "--project1-repo",
        default="https://github.com/nmmont/camera_characterization/",
        help="Project 1 repository URL for results2.json",
    )
    parser.add_argument("--skip-detector", action="store_true", help="Skip Faster R-CNN 3-way evaluation")
    parser.add_argument("--skip-report", action="store_true", help="Skip Markdown report generation")
    return parser.parse_args()


def main():
    args = parse_args()
    os.chdir(ROOT)
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # 1. Load calibration & config
    cfg = utils.load_config(args.config)
    p1_params = utils.load_project1_results(args.p1_results)

    camera_name = p1_params.get("camera", "Google Pixel 9")
    black_level = float(p1_params.get("black_level_dn", [0])[0])
    white_level = float(p1_params.get("white_level_dn", 0))
    gain_k = float(p1_params.get("conversion_gain_dn_per_e", [0])[0])
    read_noise = float(p1_params.get("read_noise_e", [0])[0])
    cfa_pattern = p1_params.get("cfa_pattern", "GBRG")

    wb_gains = cfg.get("preprocessing", {}).get("wb_gains", [1.0, 1.0, 1.0])
    ccm_matrix = cfg.get("color", {}).get("ccm_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    exposure_scale = float(cfg.get("color", {}).get("exposure_scale", 1.0))

    device = "cuda" if torch.cuda.is_available() else "cpu"

    captures_cfg = cfg.get("captures", {})
    burst_cfg = captures_cfg.get("burst", {})
    ladder_cfg = burst_cfg.get("mid_iso_ladder", {})

    pipeline_directories = {
        "Burst: High ISO": (os.path.join(ROOT, burst_cfg.get("high_iso", "images/burst/high_iso")), ".dng"),
        "Burst: Mid ISO": (os.path.join(ROOT, burst_cfg.get("mid_iso", "images/burst/mid_iso")), ".dng"),
        "Burst: Low ISO": (os.path.join(ROOT, burst_cfg.get("low_iso", "images/burst/low_iso")), ".dng"),
        "Detail Scene": (os.path.join(ROOT, captures_cfg.get("detail", "images/detail")), ".dng"),
        "Flat Fields": (os.path.join(ROOT, captures_cfg.get("flat_fields", "images/flat_fields")), ".dng"),
        "Dark Frames": (os.path.join(ROOT, captures_cfg.get("dark_frames", "images/dark_frames")), ".dng"),
        "Train": (os.path.join(ROOT, captures_cfg.get("train", "images/train_clean")), ".dng"),
        "Detector Scenes": (os.path.join(ROOT, captures_cfg.get("objects", "images/objects")), ".dng"),
    }

    for key, rel_path in ladder_cfg.items():
        if key == "dir":
            continue
        label = f"Burst: Mid ISO Ladder ({key.removeprefix('ladder_')})"
        pipeline_directories[label] = (os.path.join(ROOT, rel_path), ".dng")

    _, exposure_summary = utils.run_cross_directory_audit(pipeline_directories, config=cfg)

    target_stages = {
        stage: {
            "isos": info["isos"],
            "shutter_speeds": info["shutter_speeds"],
            "exposure_seconds": info["exposure_seconds"],
        }
        for stage, info in exposure_summary.items()
        if stage == "Detail Scene" or stage.startswith("Burst:")
    }

    # 2. Defect mask & per-channel lens shading map
    dark_dir, dark_ext = pipeline_directories["Dark Frames"]
    dark_paths = sorted(glob.glob(os.path.join(dark_dir, f"*{dark_ext}")))
    defect_mask, _ = isp_preprocessing.build_multi_exposure_defect_mask(
        dark_paths,
        target_iso=22,
        stuck_sigma=6.0,
        hot_slope_sigma=8.0,
        min_hot_slope_dn_per_s=5.0,
    )

    flat_dir, flat_ext = pipeline_directories["Flat Fields"]
    flat_paths = sorted(glob.glob(os.path.join(flat_dir, f"*{flat_ext}")))
    flat_avg_raw, _ = isp_preprocessing.average_matched_dngs(flat_paths, match_exposure=True)
    flat_sub = isp_preprocessing.subtract_black_level(flat_avg_raw, black_level)
    flat_norm = isp_preprocessing.clip_saturation(flat_sub, white_level, black_level)
    shading_map_full, _ = isp_preprocessing.build_per_channel_shading_map(
        flat_norm, cfa_pattern=cfa_pattern
    )

    # 3. Demosaicing benchmark across ISO bursts
    iso_keys = ["Burst: Low ISO", "Burst: Mid ISO", "Burst: High ISO"]
    iso_burst_dirs = {
        _format_burst_log_label(stage_key, target_stages): pipeline_directories[stage_key][0]
        for stage_key in iso_keys
    }
    demo_results = demosaic.evaluate_demosaic_methods_on_bursts(
        burst_dirs=iso_burst_dirs,
        black_level=black_level,
        white_level=white_level,
        defect_mask=defect_mask,
        shading_map=shading_map_full,
        wb_gains=wb_gains,
        cfa_pattern=cfa_pattern,
    )

    # 4. Stage ablations on low-ISO burst
    isp_config = {
        **p1_params,
        "black_level_dn": black_level,
        "white_level_dn": white_level,
        "wb_gains": wb_gains,
        "cfa_pattern": cfa_pattern,
        "exposure_scale": exposure_scale,
        "ccm_matrix": ccm_matrix,
    }
    isp_eng = pipeline.ISPPipeline(isp_config)
    tuned_denoiser = lambda img: denoising_classical.denoise_nlm(img, h_param=0.005)

    stack_low = demosaic.load_burst_bayer_stack(pipeline_directories["Burst: Low ISO"][0])
    stack_low_aligned, _ = demosaic.align_and_check_bayer_burst(stack_low, apply_alignment=True)
    gt_bayer_low = np.mean(stack_low_aligned, axis=0)
    gt_rgb_low = isp_eng.run(
        gt_bayer_low,
        demosaic_method="mhc",
        shading_map=shading_map_full,
        defect_mask=defect_mask,
        include_denoise=True,
        denoiser_fn=tuned_denoiser,
    )

    ablation_specs = [
        {
            "name": "No Black Level",
            "change": f"Removed black level subtraction ({black_level:.2f} DN pedestal left in)",
            "stages": ["defect", "shading", "white_balance", "demosaic", "ccm", "tone_curve", "sharpen"],
        },
        {
            "name": "No Lens Shading",
            "change": "Removed per-channel flat-field vignetting correction",
            "stages": ["black_level", "defect", "white_balance", "demosaic", "ccm", "tone_curve", "sharpen"],
        },
        {
            "name": "Post-Demosaic WB",
            "change": "Moved white balance after MHC demosaicing",
            "stages": ["black_level", "defect", "shading", "demosaic", "white_balance", "ccm", "tone_curve", "sharpen"],
        },
    ]

    n_abl_frames = min(4, len(stack_low_aligned))
    all_frame_results = [
        pipeline.run_stage_ablation(
            isp_eng,
            stack_low_aligned[f_idx],
            gt_rgb_low,
            ablation_specs,
            shading_map=shading_map_full,
            defect_mask=defect_mask,
            include_denoise=True,
            denoiser_fn=tuned_denoiser,
        )
        for f_idx in range(n_abl_frames)
    ]

    ablation_by_name = {}
    for idx, spec in enumerate(ablation_specs):
        name = spec["name"]
        d_psnr = [f[idx]["psnr_cost_db"] for f in all_frame_results]
        ablation_by_name[name] = [float(np.mean(d_psnr)), float(np.std(d_psnr, ddof=1))]

    del stack_low, stack_low_aligned, gt_rgb_low
    gc.collect()

    # 5. Burst references, learned denoiser training & held-out evaluation
    burst_dirs = {
        "low_iso": pipeline_directories["Burst: Low ISO"][0],
        "mid_iso": pipeline_directories["Burst: Mid ISO"][0],
        "high_iso": pipeline_directories["Burst: High ISO"][0],
    }
    aligned_bursts = {}
    clean_bayers = {}
    noise_floors = {}

    for level, bdir in burst_dirs.items():
        if not os.path.exists(bdir):
            continue
        raw_stack = demosaic.load_burst_bayer_stack(bdir)
        aligned, _ = denoising_classical.align_bayer_burst(raw_stack)
        del raw_stack
        gc.collect()

        clean_bayer, n_stats = denoising_classical.build_burst_reference_and_noise_floor(
            aligned, black_level=black_level, white_level=white_level
        )
        clean_bayers[level] = clean_bayer
        noise_floors[level] = n_stats

        if level == "high_iso":
            aligned_bursts[level] = aligned[:5].copy()

        del aligned
        gc.collect()

    train_clean_dir = pipeline_directories["Train"][0]
    raw_train_stack = demosaic.load_burst_bayer_stack(train_clean_dir)
    assert len(raw_train_stack) > 0, f"No raw frames found in {train_clean_dir}"

    train_clean_linear_list = [
        isp_eng.run_custom_stages(
            raw_frame,
            stages=LINEAR_STAGES,
            shading_map=shading_map_full,
            defect_mask=defect_mask,
        )
        for raw_frame in raw_train_stack
    ]
    del raw_train_stack
    gc.collect()

    smoke_info = denoiser_net.smoke_test_model(in_channels=3, base_channels=16)
    train_patches = noise_dataset.build_synthetic_training_pairs(
        train_clean_linear_list, patch_size=128, num_patches=args.num_patches, seed=42
    )
    base_iso = float(p1_params.get("iso_of_noise_measurement", 22))
    train_isos = [22, 100, 200, 400, 800, 1600]
    iso_multipliers = tuple(iso / base_iso for iso in train_isos)

    train_ds = noise_dataset.SyntheticNoiseDataset(
        train_patches,
        gain_k=gain_k,
        read_noise=read_noise,
        black_level=black_level,
        white_level=white_level,
        iso_multipliers=iso_multipliers,
    )
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)

    model = denoiser_net.DenoiserUNet(in_channels=3, base_channels=16)
    model, _ = denoiser_net.train_denoiser(
        model,
        train_loader,
        epochs=args.epochs,
        lr=1e-3,
        device=device,
        save_path="models/denoiser_best.pt",
    )

    y0, x0, size = 1400, 1900, 256
    gt_high_linear = isp_eng.run_custom_stages(
        clean_bayers["high_iso"],
        stages=LINEAR_STAGES,
        shading_map=shading_map_full,
        defect_mask=defect_mask,
    )
    gt_crop_patch = gt_high_linear[y0 : y0 + size, x0 : x0 + size]

    noisy_crops, classical_crops, learned_crops, gt_crops = [], [], [], []
    for frame_idx in range(1, min(5, len(aligned_bursts["high_iso"]))):
        frame_lin = isp_eng.run_custom_stages(
            aligned_bursts["high_iso"][frame_idx],
            stages=LINEAR_STAGES,
            shading_map=shading_map_full,
            defect_mask=defect_mask,
        )
        n_crop = frame_lin[y0 : y0 + size, x0 : x0 + size]
        c_crop = denoising_classical.denoise_nlm(n_crop, h_param=0.02)
        l_crop = denoiser_net.predict_rgb(model, n_crop, device=device)

        noisy_crops.append(n_crop)
        classical_crops.append(c_crop)
        learned_crops.append(l_crop)
        gt_crops.append(gt_crop_patch)

    eval_summary = metrics.evaluate_denoiser_suite(noisy_crops, classical_crops, learned_crops, gt_crops)

    # 6. ONNX export & latency benchmarks
    onnx_path = deployment.export_to_onnx(model, "models/denoiser.onnx")
    ort_bench = deployment.benchmark_onnx_latency(
        model, onnx_path, height=512, width=512, n_runs=10
    )
    onnx_denoiser_fn = deployment.ONNXDenoiserWrapper(onnx_path)

    full_res_bayer = aligned_bursts["high_iso"][0]
    _ = deployment.benchmark_full_pipeline_stages(
        isp_eng,
        full_res_bayer,
        shading_map=shading_map_full,
        defect_mask=defect_mask,
        denoiser_fn=onnx_denoiser_fn,
    )

    tot_runs, frac_runs = [], []
    last_bench = None
    for _ in range(3):
        last_bench = deployment.benchmark_full_pipeline_stages(
            isp_eng,
            full_res_bayer,
            shading_map=shading_map_full,
            defect_mask=defect_mask,
            denoiser_fn=onnx_denoiser_fn,
        )
        tot_runs.append(last_bench["total_ms"])
        frac_runs.append(last_bench["slowest_fraction"])

    n_train_scenes = len(train_clean_linear_list)
    del aligned_bursts, clean_bayers, train_clean_linear_list, gt_high_linear
    gc.collect()

    # 7. 3-way object detector evaluation
    det_summary = {}
    if not args.skip_detector:
        objects_dir = pipeline_directories["Detector Scenes"][0]
        dng_files = sorted(
            glob.glob(os.path.join(objects_dir, "*.dng")) + glob.glob(os.path.join(objects_dir, "*.DNG"))
        )
        dng_files = sorted(list({os.path.abspath(p): p for p in dng_files}.values()))

        detector = detector_eval.load_pretrained_detector()
        phone_counts, isp_counts, min_counts = [], [], []
        phone_scores, isp_scores, min_scores = [], [], []
        agree_isp_vs_phone, agree_min_vs_phone = [], []

        for dng_path in dng_files:
            base = os.path.splitext(dng_path)[0]
            jpg_candidates = [
                base + ext for ext in [".jpg", ".JPG", ".jpeg", ".JPEG"] if os.path.exists(base + ext)
            ]
            if not jpg_candidates:
                continue

            bgr = cv2.imread(jpg_candidates[0])
            p_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

            with rawpy.imread(dng_path) as raw:
                bayer = raw.raw_image_visible.astype(np.float32)

            m_rgb = isp_eng.run(
                bayer,
                demosaic_method="mhc",
                shading_map=shading_map_full,
                defect_mask=defect_mask,
                include_denoise=True,
                denoiser_fn=onnx_denoiser_fn,
            )
            r_rgb = isp_eng.run_minimal_raw(bayer, shading_map=shading_map_full)

            m_aligned = detector_eval.match_orientation(m_rgb, p_rgb)
            r_aligned = detector_eval.match_orientation(r_rgb, p_rgb)

            #best_k = _find_upright_k(detector, p_rgb, args.conf_thresh)
            best_k = detector_eval.find_upright_k(detector, p_rgb, args.conf_thresh)
            if best_k != 0:
                p_rgb = np.ascontiguousarray(np.rot90(p_rgb, k=best_k))
                m_aligned = np.ascontiguousarray(np.rot90(m_aligned, k=best_k))
                r_aligned = np.ascontiguousarray(np.rot90(r_aligned, k=best_k))

            p_res = detector_eval.run_detector_inference(detector, p_rgb, args.conf_thresh)
            m_res = detector_eval.run_detector_inference(detector, m_aligned, args.conf_thresh)
            r_res = detector_eval.run_detector_inference(detector, r_aligned, args.conf_thresh)

            phone_counts.append(p_res["count"])
            isp_counts.append(m_res["count"])
            min_counts.append(r_res["count"])

            phone_scores.extend(p_res["scores"].tolist())
            isp_scores.extend(m_res["scores"].tolist())
            min_scores.extend(r_res["scores"].tolist())

            agree_isp_vs_phone.append(detector_eval.compute_scene_agreement(m_res, p_res, args.iou_thresh))
            agree_min_vs_phone.append(detector_eval.compute_scene_agreement(r_res, p_res, args.iou_thresh))

            del bgr, p_rgb, bayer, m_rgb, r_rgb, m_aligned, r_aligned
            gc.collect()

        det_summary = {
            "detector_model": "torchvision fasterrcnn_resnet50_fpn",
            "detector_confidence_threshold": float(args.conf_thresh),
            "n_detector_scenes": int(len(phone_counts)),
            "detections_phone_isp": int(np.sum(phone_counts)),
            "detections_my_isp": int(np.sum(isp_counts)),
            "detections_raw_minimal": int(np.sum(min_counts)),
            "detector_mean_confidence_phone_isp": _mean_sem(phone_scores),
            "detector_mean_confidence_my_isp": _mean_sem(isp_scores),
            "detector_mean_confidence_raw_minimal": _mean_sem(min_scores),
            "detector_agreement_my_isp_vs_phone": _mean_sem(agree_isp_vs_phone),
            "detector_agreement_raw_minimal_vs_phone": _mean_sem(agree_min_vs_phone),
            "detector_agreement_definition": (
                f"One-to-one F1 match with IoU >= {args.iou_thresh} and identical COCO class "
                "against Phone JPEG reference"
            ),
        }

    # 8. Populate & export outputs/results2.json
    hi_nf = noise_floors["high_iso"]
    s1, s2, s3 = ablation_specs[0], ablation_specs[1], ablation_specs[2]
    high_iso_list = target_stages.get("Burst: High ISO", {}).get("isos", [])
    high_iso_value = high_iso_list[0] if len(high_iso_list) == 1 else (high_iso_list or 800)

    base_payload = utils.build_results2_payload(
    camera_model=p1_params.get("camera", "Google Pixel 9"),
    project1_repo_url="https://github.com/nmmont/camera_characterization/",
    )
    full_results2_updates = {
        **base_payload,
        "demosaic_reference": "2x2 block quarter resolution of the averaged burst, re-mosaicked",
        "demosaic_reference_frames_averaged": int(next(iter(demo_results["per_burst"].values()))["n_frames"]),
        "n_demosaic_test_images": int(len(demo_results["per_burst"])),
        "demosaic_psnr_bilinear_db": demo_results["bilinear_psnr_db"],
        "demosaic_psnr_mhc_db": demo_results["mhc_psnr_db"],
        "demosaic_ssim_bilinear": demo_results["bilinear_ssim"],
        "demosaic_ssim_mhc": demo_results["mhc_ssim"],
        "ablation_stage_1_name": s1["name"],
        "ablation_stage_1_change": s1["change"],
        "ablation_stage_1_psnr_cost_db": ablation_by_name[s1["name"]],
        "ablation_stage_2_name": s2["name"],
        "ablation_stage_2_change": s2["change"],
        "ablation_stage_2_psnr_cost_db": ablation_by_name[s2["name"]],
        "ablation_stage_3_name": s3["name"],
        "ablation_stage_3_change": s3["change"],
        "ablation_stage_3_psnr_cost_db": ablation_by_name[s3["name"]],
        "denoise_reference": "mean of N aligned frames of a static scene",
        "denoise_ground_truth_frames_averaged": int(hi_nf["n_frames"]),
        "denoise_reference_residual_noise_dn": [hi_nf["residual_mad_dn"], hi_nf["residual_uncertainty_dn"]],
        "denoise_test_iso": high_iso_value,
        "n_denoise_test_pairs": int(len(noisy_crops)),
        "denoise_psnr_noisy_db": eval_summary["psnr_noisy"],
        "denoise_classical_method": "non-local means",
        "denoise_psnr_classical_db": eval_summary["psnr_classical"],
        "denoise_ssim_classical": eval_summary["ssim_classical"],
        "denoise_psnr_learned_db": eval_summary["psnr_learned"],
        "denoise_ssim_learned": eval_summary["ssim_learned"],
        "perceptual_metric_name": "LPIPS",
        "perceptual_classical": eval_summary["lpips_classical"],
        "perceptual_learned": eval_summary["lpips_learned"],
        "learned_model_architecture": "Compact Residual U-Net, 16 base channels",
        "learned_model_parameters": int(smoke_info["parameters"]),
        "training_pairs_source": f"synthetic, from the Project 1 noise model on {n_train_scenes} clean base-ISO scenes",
        "n_training_pairs": int(len(train_patches)),
        "training_noise_levels_iso": train_isos,
        "training_loss": "L1",
        "conversion_gain_used_dn_per_e": p1_params["conversion_gain_dn_per_e"],
        "read_noise_used_e": p1_params["read_noise_e"],
        "export_format": "ONNX",
        "latency_image_size_px": ort_bench["image_size_px"],
        "latency_learned_stage_cpu_ms": ort_bench["cpu_ms"],
        "latency_learned_stage_gpu_ms": ort_bench["gpu_ms"],
        "gpu_device": ort_bench["gpu_device"],
        "latency_full_pipeline_ms": _mean_std(tot_runs),
        "slowest_stage_name": last_bench["slowest_stage"],
        "slowest_stage_fraction": _mean_std(frac_runs),
        **det_summary,
    }

    out_json = os.path.join(ROOT, "outputs", "results2.json")
    if os.path.exists(out_json):
        os.remove(out_json)

    results2_final = utils.update_results2_json(
        full_results2_updates,
        out_path=out_json,
        template_path=os.path.join(ROOT, "results2.template.json"),
    )
    print(f"Exported {out_json} successfully!")

    if not args.skip_report:
        report_generator.generate_markdown_report(results2_final, os.path.join(ROOT, "outputs", "isp_report.md"))


if __name__ == "__main__":
    main()