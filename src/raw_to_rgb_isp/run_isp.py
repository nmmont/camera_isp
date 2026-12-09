import argparse
import glob
import os
import sys

import cv2
import numpy as np


def _setup_sys_path():
    curr = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(curr, "src"),
        curr,
        os.path.join(curr, "..", ".."),
        os.path.join(curr, "..", "..", "src"),
        "/workspace/scratch/src",
        "/workspace/artifacts",
        "/workspace/scratch",
        os.getcwd(),
    ]
    for p in candidates:
        if os.path.exists(p) and p not in sys.path:
            sys.path.insert(0, p)


_setup_sys_path()

try:
    from raw_to_rgb_isp import (
        denoiser_net,
        denoising_classical,
        deployment,
        isp_preprocessing,
        pipeline,
        utils,
    )
except ImportError:
    import denoiser_net
    import denoising_classical
    import deployment
    import isp_preprocessing
    import pipeline
    import utils

DEFAULT_ISP_STAGES = [
    "black_level",
    "defect",
    "shading",
    "white_balance",
    "demosaic",
    "denoise",
    "ccm",
    "tone_curve",
    "sharpen",
]

STAGE_ALIASES = {
    # 1. Black Level Subtraction
    "1": "black_level",
    "bl": "black_level",
    "black": "black_level",
    "black_level": "black_level",
    "black level": "black_level",
    "black_level_subtraction": "black_level",
    # 2. Defective Pixel Correction
    "2": "defect",
    "defects": "defect",
    "defect_correction": "defect",
    "defective_pixel": "defect",
    "defective pixel": "defect",
    # 3. Lens Shading Correction
    "3": "shading",
    "lens_shading": "shading",
    "lens shading": "shading",
    "vignetting": "shading",
    # 4. White Balance
    "4": "white_balance",
    "wb": "white_balance",
    "whitebalance": "white_balance",
    "white_balance": "white_balance",
    "white balance": "white_balance",
    # 5. Demosaicing
    "5": "demosaic",
    "demosaic": "demosaic",
    "demosaicing": "demosaic",
    "mhc": "demosaic",
    "bilinear": "demosaic",
    # 6. Denoising
    "6": "denoise",
    "denoise": "denoise",
    "denoising": "denoise",
    "nlm": "denoise",
    "classical": "denoise",
    "learned": "denoise",
    "unet": "denoise",
    # 7. CCM Color Mapping
    "7": "ccm",
    "ccm": "ccm",
    "color": "ccm",
    "ccm_color_mapping": "ccm",
    "color_correction": "ccm",
    "color correction": "ccm",
    # 8. sRGB Gamma Tone Curve
    "8": "tone_curve",
    "tone": "tone_curve",
    "tone_curve": "tone_curve",
    "tone curve": "tone_curve",
    "srgb": "tone_curve",
    "srgb_gamma_curve": "tone_curve",
    "gamma": "tone_curve",
    # 9. Unsharp Masking / Sharpening
    "9": "sharpen",
    "sharpen": "sharpen",
    "sharpening": "sharpen",
    "unsharp": "sharpen",
    "unsharp_mask": "sharpen",
    "unsharp mask": "sharpen",
    "unsharp_masking": "sharpen",
}

STAGE_DESCRIPTIONS = [
    ("1", "black_level", "Black Level Subtraction & Normalization"),
    ("2", "defect", "Defective Pixel Correction"),
    ("3", "shading", "Lens Shading / Vignetting Correction"),
    ("4", "white_balance", "White Balance (Bayer or RGB depending on order)"),
    ("5", "demosaic", "Demosaicing (MHC or Bilinear)"),
    ("6", "denoise", "Denoising (Classical NLM or Learned U-Net)"),
    ("7", "ccm", "Color Correction Matrix (CCM: RGB -> XYZ -> sRGB)"),
    ("8", "tone_curve", "sRGB Gamma Tone Curve"),
    ("9", "sharpen", "Unsharp Masking / Sharpening"),
]


def parse_stage_list(stage_input: str) -> list[str]:
    """Parses a comma- or space-separated string of stages/aliases into canonical stage names."""
    if not stage_input:
        return []

    cleaned = stage_input.replace(",", " ").replace(";", " ")
    raw_tokens = [t.strip().lower() for t in cleaned.split() if t.strip()]

    parsed_stages = []
    for token in raw_tokens:
        if token in STAGE_ALIASES:
            parsed_stages.append(STAGE_ALIASES[token])
        else:
            print(f"[WARN] Unrecognized stage name or alias '{token}', ignoring.")
    return parsed_stages


def _resolve_path(root: str, path_str: str) -> str:
    return path_str if os.path.isabs(path_str) else os.path.join(root, path_str)


def _prompt_exposure_scale(default_scale: float) -> float:
    """Prompts the user for an exposure scale override, defaulting to config.yaml."""
    try:
        raw_input = input(
            f"\nEnter exposure scale factor [Press Enter for config default: {default_scale}]: "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        return default_scale

    if not raw_input:
        return default_scale

    try:
        val = float(raw_input)
        if val <= 0:
            print(f"[WARN] Exposure scale must be positive; keeping default {default_scale}.")
            return default_scale
        return val
    except ValueError:
        print(f"[WARN] Invalid number '{raw_input}'; keeping default {default_scale}.")
        return default_scale


def _prompt_stages_demosaic_and_denoiser(
    default_demosaic: str = "mhc",
    default_denoiser: str = "classical",
) -> tuple[list[str], str, str]:
    print("\nAvailable ISP Stages:")
    for num, name, desc in STAGE_DESCRIPTIONS:
        print(f"  [{num}] {name:<15} - {desc}")

    print("\nDefault Project 2 Order: 1, 2, 3, 4, 5, 6, 7, 8, 9")
    print(
        "(Specify stage numbers or names in order, e.g. "
        "'1, 2, 3, 4, 5, 6, 7, 8, 9' or 'black_level,white_balance,demosaic,denoise,ccm,tone_curve,sharpen')."
    )

    try:
        stages_choice = input(
            "\nEnter stages to implement in desired order [Press Enter for default full pipeline]: "
        ).strip()
    except (EOFError, KeyboardInterrupt):
        stages_choice = ""

    if not stages_choice:
        selected_stages = list(DEFAULT_ISP_STAGES)
    else:
        selected_stages = parse_stage_list(stages_choice)
        if not selected_stages:
            print("[WARN] No valid stages recognized. Falling back to default full pipeline.")
            selected_stages = list(DEFAULT_ISP_STAGES)

    demosaic_method = default_demosaic
    if "demosaic" in selected_stages:
        try:
            demo_input = input(
                f"\nSelect demosaicing method [1] MHC (Malvar-He-Cutler) or [2] Bilinear [default: {default_demosaic.upper()}]: "
            ).strip().lower()
            if demo_input in ("2", "bilinear"):
                demosaic_method = "bilinear"
            elif demo_input in ("1", "mhc"):
                demosaic_method = "mhc"
        except (EOFError, KeyboardInterrupt):
            pass

    denoiser_type = default_denoiser
    if "denoise" in selected_stages:
        try:
            den_input = input(
                f"\nSelect denoiser engine [1] Classical NLM or [2] Learned U-Net (ONNX/PyTorch) [default: {default_denoiser.capitalize()}]: "
            ).strip().lower()
            if den_input in ("2", "learned", "unet"):
                denoiser_type = "learned"
            elif den_input in ("1", "classical", "nlm"):
                denoiser_type = "classical"
        except (EOFError, KeyboardInterrupt):
            pass

    return selected_stages, demosaic_method, denoiser_type


def interactive_selection(
    default_demosaic: str = "mhc",
    default_denoiser: str = "classical",
) -> tuple[str, list[str], str, str, float | None]:
    """Interactively prompts user for image path, stages, demosaic method, denoiser type, and exposure scale."""
    print("==========================================================")
    print("   EE 513 Project 2: Custom ISP Pipeline Image Runner     ")
    print("==========================================================")

    image_path = ""
    while not image_path:
        try:
            image_path = input("Enter the path to the DNG image: ").strip().strip("'\"")
        except (EOFError, KeyboardInterrupt):
            print("\n[CANCELLED] No input provided. Exiting.")
            sys.exit(1)
        if image_path and not os.path.exists(image_path):
            print(f"[ERROR] File does not exist: {image_path}. Please try again.")
            image_path = ""

    selected_stages, demosaic_method, denoiser_type = _prompt_stages_demosaic_and_denoiser(
        default_demosaic=default_demosaic,
        default_denoiser=default_denoiser,
    )

    exposure_override = None
    try:
        raw_exp = input("\nEnter custom exposure scale [Press Enter to use config.yaml]: ").strip()
        if raw_exp:
            val = float(raw_exp)
            if val > 0:
                exposure_override = val
            else:
                print("[WARN] Exposure scale must be positive; using config.yaml value.")
    except (EOFError, KeyboardInterrupt):
        pass
    except ValueError:
        print("[WARN] Invalid exposure scale input; using config.yaml value.")

    return image_path, selected_stages, demosaic_method, denoiser_type, exposure_override


def load_denoiser_function(
    denoiser_type: str = "classical",
    model_path: str | None = None,
    denoise_h: float = 0.005,
    cfg: dict | None = None,
):
    """Loads classical NLM or Learned U-Net (ONNX / PyTorch) denoiser callable."""
    if denoiser_type.lower() in ("classical", "nlm"):
        print(f"[DENOISER] Selected engine: Classical Non-Local Means (NLM, h={denoise_h})")
        return lambda img: denoising_classical.denoise_nlm(img, h_param=denoise_h)

    print("[DENOISER] Selected engine: Learned Compact Residual U-Net")
    root = utils.find_project_root()

    learned_cfg = (cfg or {}).get("denoising", {}).get("learned", {})
    cfg_onnx = learned_cfg.get("onnx_path")
    cfg_pt = learned_cfg.get("model_path")

    candidates = []
    if model_path:
        candidates.append(_resolve_path(root, model_path))
    if cfg_onnx:
        candidates.append(_resolve_path(root, cfg_onnx))
    if cfg_pt:
        candidates.append(_resolve_path(root, cfg_pt))
    candidates.extend([
        os.path.join(root, "models", "denoiser.onnx"),
        os.path.join(root, "models", "denoiser_best.pt"),
        os.path.join(root, "denoiser.onnx"),
        os.path.join(root, "denoiser_best.pt"),
    ])

    onnx_path = None
    pt_path = None
    for cand in candidates:
        if cand and os.path.exists(cand):
            if cand.endswith(".onnx") and onnx_path is None:
                onnx_path = cand
            elif cand.endswith(".pt") and pt_path is None:
                pt_path = cand

    # Try ONNX first
    if onnx_path:
        try:
            wrapper = deployment.ONNXDenoiserWrapper(onnx_path, provider="CPUExecutionProvider")
            print(f"[DENOISER] Successfully loaded ONNX model from: {onnx_path}")
            return wrapper
        except TypeError:
            try:
                wrapper = deployment.ONNXDenoiserWrapper(onnx_path)
                print(f"[DENOISER] Successfully loaded ONNX model from: {onnx_path}")
                return wrapper
            except Exception as exc:
                print(f"[WARN] Failed to load ONNX session ({exc}), falling back to PyTorch...")
        except Exception as exc:
            print(f"[WARN] Failed to load ONNX session ({exc}), falling back to PyTorch...")

    # Fallback to PyTorch checkpoint
    if pt_path:
        try:
            import torch

            model = denoiser_net.DenoiserUNet(in_channels=3, base_channels=16)
            checkpoint = torch.load(pt_path, map_location="cpu")
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
            elif isinstance(checkpoint, dict):
                model.load_state_dict(checkpoint)
            else:
                model = checkpoint
            model.eval()

            def pytorch_denoiser_fn(rgb_img: np.ndarray) -> np.ndarray:
                t = torch.from_numpy(rgb_img.astype(np.float32)).permute(2, 0, 1).unsqueeze(0)
                with torch.no_grad():
                    out_t = model(t)
                out_np = out_t.squeeze(0).permute(1, 2, 0).cpu().numpy()
                return np.clip(out_np, 0.0, 1.0)

            print(f"[DENOISER] Successfully loaded PyTorch model from: {pt_path}")
            return pytorch_denoiser_fn
        except Exception as exc:
            print(f"[WARN] Failed to load PyTorch checkpoint ({exc}).")

    print("[WARN] No trained learned denoiser weights found. Using classical NLM fallback.")
    return lambda img: denoising_classical.denoise_nlm(img, h_param=denoise_h)


def _match_reference_orientation(rgb_out: np.ndarray, ref_path: str | None, rotate_k: int) -> np.ndarray:
    """Aligns rgb_out orientation to match a reference image (if provided) and/or explicit rot90 steps."""
    out = rgb_out
    if ref_path and os.path.exists(ref_path):
        ref_bgr = cv2.imread(ref_path)
        if ref_bgr is not None:
            ref_h, ref_w = ref_bgr.shape[:2]
            out_h, out_w = out.shape[:2]
            if (ref_h > ref_w) != (out_h > out_w):
                out = np.ascontiguousarray(np.rot90(out, k=1))
        else:
            print(f"[WARN] Could not read reference image '{ref_path}' for orientation matching.")
    elif ref_path:
        print(f"[WARN] Reference image not found at '{ref_path}'; skipping orientation match.")

    if rotate_k % 4 != 0:
        out = np.ascontiguousarray(np.rot90(out, k=rotate_k % 4))

    return out


def _build_calibration_maps(root: str, cfg: dict, black_level: float, white_level: float, cfa_pattern: str):
    captures_cfg = cfg.get("captures", {})
    defect_mask = None
    shading_map_full = None

    dark_dir = _resolve_path(root, captures_cfg.get("dark_frames", "images/dark_frames"))
    dark_paths = sorted(glob.glob(os.path.join(dark_dir, "*.dng")) + glob.glob(os.path.join(dark_dir, "*.DNG")))
    if dark_paths:
        defect_mask, _ = isp_preprocessing.build_multi_exposure_defect_mask(
            dark_paths,
            target_iso=22,
            stuck_sigma=6.0,
            hot_slope_sigma=8.0,
            min_hot_slope_dn_per_s=5.0,
        )
    else:
        print(f"[WARN] No dark frames found in {dark_dir}; skipping defect mask.")

    flat_dir = _resolve_path(root, captures_cfg.get("flat_fields", "images/flat_fields"))
    flat_paths = sorted(glob.glob(os.path.join(flat_dir, "*.dng")) + glob.glob(os.path.join(flat_dir, "*.DNG")))
    if flat_paths:
        flat_avg_raw, _ = isp_preprocessing.average_matched_dngs(flat_paths, match_exposure=True)
        flat_sub = isp_preprocessing.subtract_black_level(flat_avg_raw, black_level)
        flat_norm = isp_preprocessing.clip_saturation(flat_sub, white_level, black_level)
        shading_map_full, _ = isp_preprocessing.build_per_channel_shading_map(
            flat_norm, cfa_pattern=cfa_pattern
        )
    else:
        print(f"[WARN] No flat fields found in {flat_dir}; skipping lens shading map.")

    return defect_mask, shading_map_full


def print_isp_config(cfg: dict, denoiser_type: str = "classical") -> None:
    """Prints calibrated ISP parameters in a clean console dashboard."""
    camera = cfg.get("camera", cfg.get("camera_model", "Google Pixel 9"))
    bl = cfg.get("black_level_dn", 63.98)
    wl = cfg.get("white_level_dn", 1023.0)
    cfa = cfg.get("cfa_pattern", "GBRG")
    wb = cfg.get("wb_gains", (1.0, 1.0, 1.0))
    exp_scale = cfg.get("exposure_scale", 1.0)
    ccm = cfg.get("ccm_matrix", [])

    cg_raw = cfg.get("conversion_gain_dn_per_e")
    gain_k = cg_raw[0] if isinstance(cg_raw, (list, tuple)) and len(cg_raw) > 0 else cg_raw

    rn_raw = cfg.get("read_noise_e")
    read_noise = rn_raw[0] if isinstance(rn_raw, (list, tuple)) and len(rn_raw) > 0 else rn_raw

    print("\n" + "=" * 62)
    print("         CALIBRATED ISP PIPELINE CONFIGURATION          ")
    print("=" * 62)
    print(f"  • Hardware Profile : {camera}")
    print(f"  • CFA Pattern      : {cfa}")
    print(f"  • Black Level      : {bl:.2f} DN" if isinstance(bl, (int, float)) else f"  • Black Level      : {bl}")
    print(f"  • White Ceiling    : {wl:.1f} DN" if isinstance(wl, (int, float)) else f"  • White Ceiling    : {wl}")
    print(f"  • Exposure Scale   : {exp_scale:.2f}" if isinstance(exp_scale, (int, float)) else f"  • Exposure Scale   : {exp_scale}")
    print(f"  • Denoiser Engine  : {denoiser_type.upper()}")

    if isinstance(gain_k, (int, float)):
        print(f"  • Conversion Gain  : {gain_k:.5f} DN/e-")
    if isinstance(read_noise, (int, float)):
        print(f"  • Read Noise Floor : {read_noise:.2f} e-")

    if isinstance(wb, (list, tuple)) and len(wb) >= 3:
        print(f"  • White Balance    : Red={wb[0]:.4f} | Green={wb[1]:.4f} | Blue={wb[2]:.4f}")
    else:
        print(f"  • White Balance    : {wb}")

    print("  • CCM Matrix (3x3) :")
    if isinstance(ccm, (list, tuple, np.ndarray)) and len(ccm) == 3:
        for row in ccm:
            print(f"      [ {row[0]:+8.4f},  {row[1]:+8.4f},  {row[2]:+8.4f} ]")
    else:
        print(f"      {ccm}")

    print("=" * 62 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Run a configurable ISP pipeline on a DNG image using Project 1 calibration and config.yaml."
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        type=str,
        default=None,
        help="Path to the input DNG image file.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml).",
    )
    parser.add_argument(
        "--p1-results",
        type=str,
        default="data/camera_characterization.json",
        help="Path to Project 1 characterization JSON (default: data/camera_characterization.json).",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        help='Comma- or space-separated list of stages in execution order (e.g. "black_level,white_balance,demosaic,denoise,ccm,tone_curve,sharpen").',
    )
    parser.add_argument(
        "--demosaic-method",
        type=str,
        choices=["mhc", "bilinear"],
        default="mhc",
        help="Demosaicing algorithm: 'mhc' or 'bilinear' (default: mhc).",
    )
    parser.add_argument(
        "--denoiser-type",
        type=str,
        choices=["classical", "learned"],
        default="classical",
        help="Denoiser engine: 'classical' (NLM) or 'learned' (U-Net) (default: classical).",
    )
    parser.add_argument(
        "--denoiser-model",
        type=str,
        default=None,
        help="Optional custom path to trained ONNX or PyTorch weights file.",
    )
    parser.add_argument(
        "--exposure-scale",
        type=float,
        default=None,
        help="Exposure scale multiplier applied during CCM/color stage (overrides config.yaml).",
    )
    parser.add_argument(
        "--denoise-h",
        type=float,
        default=0.005,
        help="Classical NLM filter strength h_param when 'denoise' stage is active (default: 0.005).",
    )
    parser.add_argument(
        "--match-image",
        type=str,
        default=None,
        help="Optional reference image (e.g., phone JPEG) whose aspect/orientation the output should match.",
    )
    parser.add_argument(
        "--rotate-k",
        type=int,
        default=0,
        help="Additional 90-degree counter-clockwise rotations (0, 1, 2, or 3) to apply.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Target directory for output image (default: outputs).",
    )
    args = parser.parse_args()

    root = utils.find_project_root()
    image_path = args.image_path
    selected_stages = parse_stage_list(args.stages) if args.stages is not None else None
    demosaic_method = args.demosaic_method
    denoiser_type = args.denoiser_type
    exposure_override = args.exposure_scale
    was_full_interactive = False

    if not image_path or selected_stages is None:
        if not image_path and args.stages:
            print("[ERROR] Please provide an image_path when using --stages.")
            sys.exit(1)
        elif image_path and selected_stages is None:
            print(f"[INIT] Loaded input image path: {image_path}")
            selected_stages, demosaic_method, denoiser_type = _prompt_stages_demosaic_and_denoiser(
                default_demosaic=demosaic_method,
                default_denoiser=denoiser_type,
            )
        else:
            was_full_interactive = True
            image_path, selected_stages, demosaic_method, denoiser_type, exposure_override = interactive_selection(
                default_demosaic=demosaic_method,
                default_denoiser=denoiser_type,
            )

    image_path = _resolve_path(root, image_path.strip("'\""))
    if not os.path.exists(image_path):
        print(f"[ERROR] DNG image file not found: {image_path}")
        sys.exit(1)

    print(f"\n[1/4] Loading DNG Image: {image_path}")
    bayer_raw, dng_black, dng_white = utils.load_real_dng_raw(image_path)
    print(f"      Sensor Data Loaded: Shape={bayer_raw.shape}, Rawpy DNG Black={dng_black:.2f}, Rawpy DNG White={dng_white:.1f}")

    print("[2/4] Initializing ISPPipeline from Project 1 results and config.yaml...")
    cfg = utils.load_config(_resolve_path(root, args.config))
    p1_params = utils.load_project1_results(_resolve_path(root, args.p1_results))

    config_exposure_scale = float(cfg.get("color", {}).get("exposure_scale", 1.0))
    if exposure_override is not None:
        exposure_scale = float(exposure_override)
    elif not was_full_interactive and args.exposure_scale is None:
        exposure_scale = _prompt_exposure_scale(config_exposure_scale)
    else:
        exposure_scale = config_exposure_scale

    black_level = float(p1_params.get("black_level_dn", [dng_black])[0])
    white_level = float(p1_params.get("white_level_dn", dng_white))
    cfa_pattern = p1_params.get("cfa_pattern", "GBRG")
    wb_gains = cfg.get("preprocessing", {}).get("wb_gains", [1.0, 1.0, 1.0])
    ccm_matrix = cfg.get("color", {}).get("ccm_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])

    isp_config = {
        **p1_params,
        "black_level_dn": black_level,
        "white_level_dn": white_level,
        "wb_gains": wb_gains,
        "cfa_pattern": cfa_pattern,
        "ccm_matrix": ccm_matrix,
        "exposure_scale": exposure_scale,
    }
    isp = pipeline.ISPPipeline(isp_config)

    print_isp_config(isp_config, denoiser_type=denoiser_type)

    defect_mask = None
    shading_map_full = None
    if "defect" in selected_stages or "shading" in selected_stages:
        defect_mask, shading_map_full = _build_calibration_maps(
            root=root,
            cfg=cfg,
            black_level=black_level,
            white_level=white_level,
            cfa_pattern=cfa_pattern,
        )

    denoiser_fn = None
    if "denoise" in selected_stages:
        denoiser_fn = load_denoiser_function(
            denoiser_type=denoiser_type,
            model_path=args.denoiser_model,
            denoise_h=args.denoise_h,
            cfg=cfg,
        )

    print("[3/4] Running Configured ISP Pipeline...")
    print(f"      Selected Stage Order: {' -> '.join(selected_stages)}")
    print(f"      Demosaicing Method:   {demosaic_method.upper()}")
    if "denoise" in selected_stages:
        print(f"      Denoising Engine:    {denoiser_type.upper()}")
    print(f"      Exposure Scale:       {exposure_scale}")

    processed_img = isp.run_custom_stages(
        bayer_raw,
        stages=selected_stages,
        demosaic_method=demosaic_method,
        shading_map=shading_map_full,
        defect_mask=defect_mask,
        denoiser_fn=denoiser_fn,
    )

    print("[4/4] Exporting processed image...")
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    out_dir = _resolve_path(root, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    out_filepath = os.path.join(out_dir, f"{base_name}_processed.png")

    if processed_img.ndim == 2:
        rgb_out = np.stack([processed_img] * 3, axis=-1)
    else:
        rgb_out = processed_img

    ref_path = _resolve_path(root, args.match_image) if args.match_image else None
    rgb_out = _match_reference_orientation(rgb_out, ref_path=ref_path, rotate_k=args.rotate_k)

    rgb_uint8 = (np.clip(rgb_out, 0.0, 1.0) * 255.0).astype(np.uint8)
    bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(out_filepath, bgr_uint8)

    print(f"\n[SUCCESS] Custom ISP output saved to: {out_filepath}")
    return out_filepath


if __name__ == "__main__":
    main()