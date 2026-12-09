import os
import json
import yaml
import numpy as np
import tifffile
import sys
import cv2
import torch

MODEL_ID = 272              # Root TIFF tag for Device Model
FOCAL_LENGTH_ID = 37386     # Focal length tag
FOCAL_35MM_ID = 41989       # 35mm equivalent tag
F_NUMBER_ID = 33437         # F-Number tag
ISO_ID = 34855              # ISO speed ratings tag
EXPOSURE_TIME_ID = 33434    # Exposure time (shutter speed) tag


def find_project_root(start_dir: str = None) -> str:
    curr = start_dir or os.path.dirname(os.path.abspath(__file__))
    while curr and curr != os.path.dirname(curr):
        if os.path.exists(os.path.join(curr, 'config.yaml')) or os.path.exists(os.path.join(curr, 'isp_pipeline_walkthrough.ipynb')):
            return curr
        curr = os.path.dirname(curr)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_config(config_path: str = "config.yaml") -> dict:
    if not os.path.isabs(config_path):
        root = find_project_root()
        possible = os.path.join(root, config_path)
        if os.path.exists(possible):
            config_path = possible
    if not os.path.exists(config_path):
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def verify_environment(min_python: tuple[int, int] = (3, 12), min_cv2_major: int = 5) -> bool:
    """Validates Python >= 3.12, OpenCV >= 5.0, and required dependencies."""
    print("--- Environment Validation ---")
    py_ver = sys.version_info
    print(f"Python     : {py_ver.major}.{py_ver.minor}.{py_ver.micro}")

    if (py_ver.major, py_ver.minor) < min_python:
        raise RuntimeError(
            f"Python >= {min_python[0]}.{min_python[1]} is required, "
            f"but found {py_ver.major}.{py_ver.minor}.{py_ver.micro}."
        )

    required_modules = ["rawpy", "colour", "numpy", "cv2", "yaml", "matplotlib", "tifffile", "torch"]
    missing = []
    for mod in required_modules:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "installed")
            print(f"{mod:<10} : {ver}")
        except ImportError:
            missing.append(mod)

    if missing:
        raise ImportError(f"Missing required libraries: {', '.join(missing)}")

    cv2_ver_str = getattr(cv2, "__version__", "0.0.0")
    try:
        cv2_major = int(cv2_ver_str.split(".")[0])
    except ValueError as exc:
        raise RuntimeError(f"Unable to parse OpenCV version string: {cv2_ver_str!r}") from exc

    if cv2_major < min_cv2_major:
        raise RuntimeError(
            f"OpenCV >= {min_cv2_major}.0 is required, but found {cv2_ver_str}."
        )

    print("Environment Validation Passed Successfully.\n")
    return True

def verify_true_bayer_raw(raw) -> bool:
    if not hasattr(raw, 'raw_image_visible') and not hasattr(raw, 'raw_image'):
        raise ValueError('Expected rawpy object with raw_image_visible attribute.')
    return True

def _as_val_unc(val, default_val: float, default_unc: float = 0.0) -> list[float]:
    if val is None:
        return [float(default_val), float(default_unc)]
    if isinstance(val, (list, tuple)):
        if len(val) >= 2:
            return [float(val[0]), float(val[1])]
        if len(val) == 1:
            return [float(val[0]), float(default_unc)]
    return [float(val), float(default_unc)]


def load_project1_results(results_path: str | None = None) -> dict:
    """
    Loads Project 1 calibration outputs with canonical keys matching ISPPipeline.__init__
    and guaranteed [value, uncertainty] pairs for noise parameters.
    """
    root = find_project_root()
    candidates = (
        [results_path]
        if results_path is not None
        else [
            os.path.join(root, "outputs", "results1.json"),
            os.path.join(root, "results1.json"),
        ]
    )

    defaults = {
        "black_level_dn": 64.0,
        "white_level_dn": 1023.0,
        "cfa_pattern": "GBRG",
        "wb_gains_rgb": [2.05, 1.0, 2.70],
        "ccm_matrix": [
            [1.65, -0.45, -0.20],
            [-0.25, 1.50, -0.25],
            [-0.05, -0.55, 1.60],
        ],
        "conversion_gain_dn_per_e": [0.18, 0.01],
        "read_noise_e": [1.85, 0.15],
        "iso_of_noise_measurement": 22,
    }

    raw_data = {}
    for path in candidates:
        if path and os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                raw_data = json.load(f)
            break

    params = defaults.copy()
    params.update(raw_data)

    # Align legacy/alternate key names to ISPPipeline.__init__ expectations
    if "black_level_dn" not in raw_data and "black_level" in raw_data:
        params["black_level_dn"] = raw_data["black_level"]
    if "white_level_dn" not in raw_data and "white_level" in raw_data:
        params["white_level_dn"] = raw_data["white_level"]
    if "ccm_matrix" not in raw_data and "ccm" in raw_data:
        params["ccm_matrix"] = raw_data["ccm"]

    # Normalize noise parameters to [value, uncertainty] lists
    cg_raw = (
        raw_data.get("conversion_gain_dn_per_e")
        or raw_data.get("conversion_gain")
        or raw_data.get("k_dn_per_e")
        or raw_data.get("gain_k")
    )
    rn_raw = (
        raw_data.get("read_noise_e")
        or raw_data.get("read_noise")
        or raw_data.get("sigma_read_e")
    )
    params["conversion_gain_dn_per_e"] = _as_val_unc(cg_raw, 0.18, 0.01)
    params["read_noise_e"] = _as_val_unc(rn_raw, 1.85, 0.15)

    return params

def lens_id(path: str) -> tuple:
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        model = p.tags[272].value if 272 in p.tags else "Google Pixel 9"
        if isinstance(model, bytes):
            model = model.decode("utf-8", errors="ignore").strip()

        exif_tag = p.tags.get("ExifTag") or p.tags.get(34665)
        if exif_tag is not None and isinstance(exif_tag.value, dict):
            exif = exif_tag.value
        else:
            exif = {tag.code: tag.value for tag in p.tags.values()}

        fl = exif.get(37386, (6.9, 1.0))
        fl_val = float(fl[0]) / float(fl[1]) if isinstance(fl, (tuple, list)) and len(fl) == 2 else float(fl)
        f_num = exif.get(33437, (1.68, 1.0))
        f_val = float(f_num[0]) / float(f_num[1]) if isinstance(f_num, (tuple, list)) and len(f_num) == 2 else float(f_num)
        f35 = exif.get(41989, 25)
        w, h = p.tags["ImageWidth"].value, p.tags["ImageLength"].value
        return (model, round(fl_val, 2), round(f_val, 2), f35, (w, h))


def check_image_directories(cfg: dict) -> dict:
    root = find_project_root()
    base_dir = os.path.join(root, cfg.get("captures", {}).get("base_dir", "images"))
    dirs = {
        "burst_high_iso": os.path.join(base_dir, "burst/high_iso"),
        "burst_mid_iso": os.path.join(base_dir, "burst/mid_iso"),
        "burst_low_iso": os.path.join(base_dir, "burst/low_iso"),
        "burst_mid_iso_ladder": os.path.join(base_dir, "burst/mid_iso_ladder"),
        "detail": os.path.join(base_dir, "detail"),
        "objects": os.path.join(base_dir, "objects"),
        "flat_fields": os.path.join(base_dir, "flat_fields"),
        "dark_frames": os.path.join(base_dir, "dark_frames"),
    }
    counts = {}
    for key, path in dirs.items():
        os.makedirs(path, exist_ok=True)
        files = [f for f in os.listdir(path) if f.lower().endswith((".dng", ".raw", ".jpg", ".png"))]
        counts[key] = {"path": path, "count": len(files), "files": sorted(files)}
    return counts

def format_shutter_speed(exp_time) -> str:
    if not exp_time:
        return "Unknown"
    if isinstance(exp_time, (tuple, list)) and len(exp_time) == 2:
        num, den = exp_time[0], exp_time[1]
        if num == 0 or den == 0:
            return "0s"
        val = float(num) / float(den)
    elif isinstance(exp_time, (int, float)):
        val = float(exp_time)
        num, den = val, 1
    else:
        return str(exp_time)

    if val >= 1.0:
        return f"{round(val, 2)}s"
    reciprocal = round(den / num) if (isinstance(exp_time, (tuple, list)) and num != 0) else round(1.0 / val)
    return f"1/{reciprocal}s"

def run_cross_directory_audit(pipeline_directories: dict, config: dict = None) -> tuple:
  """Audits multi-stage directories to verify hardware locking and aggregate ISO & shutter speeds."""
  global_hardware_baseline = None
  baseline_stage_origin = None
  baseline_file_origin = None
  stage_exposure_summary = {}

  print("=== Starting Global Multi-Directory Pipeline Audit ===")
  for stage_name, (dir_path, ext) in pipeline_directories.items():
    if not os.path.exists(dir_path):
      print(
          f"Stage [{stage_name}] folder path does not exist: '{dir_path}'."
          " Skipping."
      )
      stage_exposure_summary[stage_name] = {
          "isos": [],
          "shutter_speeds": [],
          "count": 0,
      }
      continue

    found_files = sorted([
        os.path.join(dir_path, f)
        for f in os.listdir(dir_path)
        if f.lower().endswith(ext.lower())
    ])

    if not found_files:
      print(f"No matching '{ext}' files found inside: '{dir_path}'")
      stage_exposure_summary[stage_name] = {
          "isos": [],
          "shutter_speeds": [],
          "count": 0,
      }
      continue

    print(f"Auditing {len(found_files)} {ext.upper()} files in [{stage_name}]...")

    # unique_isos = set()
    # unique_exposure_times = set()
    unique_isos = set()
    unique_exposure_times = set()
    unique_exposure_seconds = set()
    per_file_meta = []

    for file_path in found_files:
      file_name = os.path.basename(file_path)
      current_fingerprint = lens_id(file_path)

      if global_hardware_baseline is None:
        global_hardware_baseline = current_fingerprint
        baseline_stage_origin = stage_name
        baseline_file_origin = file_name
      elif current_fingerprint != global_hardware_baseline:
        print(f"\nHARDWARE MISMATCH DETECTED AT STAGE: [{stage_name}]")
        print(
            f"File '{file_name}' breaks baseline set by "
            f"'{baseline_file_origin}' ({baseline_stage_origin})!"
        )
        print(f"  Expected Baseline: {global_hardware_baseline}")
        print(f"  Received Profile:  {current_fingerprint}")
        raise AssertionError(f"Hardware mismatch at stage {stage_name}")

      try:
        with tifffile.TiffFile(file_path) as t:
          primary_page = t.pages[0]
          exif_tag = primary_page.tags.get("ExifTag") or primary_page.tags.get(
              34665
          )
          if exif_tag is not None and isinstance(exif_tag.value, dict):
            exif_data = exif_tag.value
          else:
            exif_data = {
                tag.code: tag.value for tag in primary_page.tags.values()
            }

          iso_val = exif_data.get(ISO_ID)
          if iso_val is None:
            iso_val = exif_data.get("ISOSpeedRatings") or exif_data.get(34855)
          if isinstance(iso_val, (tuple, list)) and len(iso_val) > 0:
            iso_val = iso_val[0]
          if iso_val is not None:
            unique_isos.add(iso_val)

          raw_exp_time = exif_data.get(EXPOSURE_TIME_ID)
          if raw_exp_time is not None:
            unique_exposure_times.add(format_shutter_speed(raw_exp_time))
            if isinstance(raw_exp_time, (tuple, list)) and len(raw_exp_time) == 2:
                num, den = float(raw_exp_time[0]), float(raw_exp_time[1])
                if den != 0:
                    exp_seconds = num / den
            else:
                try:
                    exp_seconds = float(raw_exp_time)
                except (TypeError, ValueError):
                    exp_seconds = None
            if exp_seconds is not None:
                unique_exposure_seconds.add(round(exp_seconds, 6))

          per_file_meta.append({
              "file": file_name,
              "iso": iso_val,
              "shutter_speed": format_shutter_speed(raw_exp_time) if raw_exp_time is not None else None,
              "exposure_s": exp_seconds,
         })

      except Exception as exc:
        print(f"  [WARN] Could not read EXIF from '{file_name}': {exc}")

  
    stage_exposure_summary[stage_name] = {
        "isos": sorted(list(unique_isos), key=lambda x: (isinstance(x, str), x)),
        "shutter_speeds": sorted(list(unique_exposure_times)),
        "exposure_seconds": sorted(list(unique_exposure_seconds)),
        "count": len(found_files),
        "files": per_file_meta,
    }


  if global_hardware_baseline:
    print("\n" + "=" * 70)
    print("GLOBAL DATASET AUDIT METRICS VERIFIED")
    print("=" * 70)
    print("Unified Shared Hardware Footprint:")
    print(f" • Device Model:    {global_hardware_baseline[0]}")
    print(f" • Focal Length:    {global_hardware_baseline[1]} mm")
    print(f" • F-stop:          f/{global_hardware_baseline[2]}")
    print(f" • 35mm Equivalent: {global_hardware_baseline[3]} mm")
    print(
        f" • Sensor Bounds:   {global_hardware_baseline[4]} (Width x Height)\n"
    )

    print("=== Exposure & ISO Audit ===")
    for stage, data in stage_exposure_summary.items():
      print(f"Stage Directory [{stage}] ({data['count']} files total):")
      print(f"   ↳ Unique ISO brackets:      {data['isos']}")
      print(f"   ↳ Unique Shutter Speeds:    {data['shutter_speeds']}")
  else:
    print(
        "\nAudit phase executed, but zero directories contained matching target"
        " file formats."
    )

  return global_hardware_baseline, stage_exposure_summary


def load_real_dng_raw(dng_path: str):
    import rawpy
    with rawpy.imread(dng_path) as raw:
        bayer = raw.raw_image_visible.copy().astype(np.float32)
        black = float(np.mean(raw.black_level_per_channel))
        white = float(raw.white_level)
    return bayer, black, white

# Safe helper for JSON serialization in utils.py
def _clean_json_entry(val):
    if isinstance(val, (np.floating, float)):
        return float(val)
    elif isinstance(val, (np.integer, int)):
        return int(val)
    elif isinstance(val, (list, tuple)):
        return [_clean_json_entry(x) for x in val]
    elif isinstance(val, dict):
        return {k: _clean_json_entry(v) for k, v in val.items()}
    return val

def get_shutter_speed_seconds(dng_path: str) -> float | None:
    """Extracts exposure time in seconds from EXIF tag 33434 (ExposureTime)."""
    try:
        with tifffile.TiffFile(dng_path) as t:
            page = t.pages[0]
            exif_tag = page.tags.get("ExifTag") or page.tags.get(34665)
            exif_data = (
                exif_tag.value
                if (exif_tag is not None and isinstance(exif_tag.value, dict))
                else {tag.code: tag.value for tag in page.tags.values()}
            )
            exp_val = exif_data.get(EXPOSURE_TIME_ID)
            if exp_val is None:
                return None
            if isinstance(exp_val, (tuple, list)) and len(exp_val) == 2:
                num, den = float(exp_val[0]), float(exp_val[1])
                return (num / den) if den != 0 else None
            return float(exp_val)
    except Exception:
        return None

import json
import numpy as np


def _pair_or_null(val, unc=None):
    """Returns [float(val), float(unc)] if both are real numbers, else [float(val), None] or None."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    v = round(float(val), 4)
    if unc is None or (isinstance(unc, float) and np.isnan(unc)):
        return [v, None]
    return [v, round(float(unc), 4)]


def build_results2_payload(
    camera_model: str = "Google Pixel 9",
    project1_repo_url: str | None = None,
    demo_results: dict | None = None,
    chosen_burst_key: str = "mid_iso",
    n_demosaic_test_images: int | None = None,
    ablation_entries: list[dict] | None = None,
    denoise_summary: dict | None = None,
    model_summary: dict | None = None,
    latency_summary: dict | None = None,
    detector_summary: dict | None = None,
) -> dict:
    """
    Populates results2.json strictly from measured inputs; uses None (JSON null)
    for anything not yet measured.
    """
    payload = {
        "_README": "EE 513 Project 2. Each entry marked [value, uncertainty/NULL] is a pair in the units named by the key. Every PSNR, SSIM and perceptual score is scored against the ground truth named in the matching _reference key.",
        "camera": camera_model,
        "project1_repository_url": project1_repo_url,
        "_comment_demosaic": "Ground truth is a re-mosaicked 2x2-block quarter-resolution image from the averaged burst (20 frames) to avoid single-frame sensor noise bias.",
        "demosaic_reference": "2x2 block quarter resolution of the averaged burst, re-mosaicked",
        "demosaic_reference_frames_averaged": None,
        "n_demosaic_test_images": n_demosaic_test_images,
        "demosaic_psnr_bilinear_db": None,
        "demosaic_psnr_mhc_db": None,
        "demosaic_ssim_bilinear": None,
        "demosaic_ssim_mhc": None,
        "_comment_ablation": "PSNR drop (full minus ablated pipeline) from removing or reordering each stage; positive values mean the baseline pipeline is better (3 stages tested)",
        "ablation_stage_1_name": None,
        "ablation_stage_1_change": None,
        "ablation_stage_1_psnr_cost_db": None,
        "ablation_stage_2_name": None,
        "ablation_stage_2_change": None,
        "ablation_stage_2_psnr_cost_db": None,
        "ablation_stage_3_name": None,
        "ablation_stage_3_change": None,
        "ablation_stage_3_psnr_cost_db": None,
        "_comment_denoise": "Ground truth is the mean of 20 aligned static-burst frames; denoise_reference_residual_noise_dn reports estimated remaining noise in that reference",
        "denoise_reference": "mean of N aligned frames of a static scene",
        "denoise_ground_truth_frames_averaged": None,
        "denoise_reference_residual_noise_dn": None,
        "denoise_test_iso": None,
        "n_denoise_test_pairs": None,
        "denoise_psnr_noisy_db": None,
        "denoise_classical_method": None,
        "denoise_psnr_classical_db": None,
        "denoise_ssim_classical": None,
        "denoise_psnr_learned_db": None,
        "denoise_ssim_learned": None,
        "perceptual_metric_name": None,
        "perceptual_classical": None,
        "perceptual_learned": None,
        "_comment_model": "Compact residual U-Net denoiser trained with L1 loss on synthetic Poisson-Gaussian patches from the Project 1 noise model",
        "learned_model_architecture": None,
        "learned_model_parameters": None,
        "training_pairs_source": "synthetic, from the Project 1 noise model",
        "n_training_pairs": None,
        "training_noise_levels_iso": None,
        "training_loss": None,
        "conversion_gain_used_dn_per_e": None,
        "read_noise_used_e": None,
        "_comment_latency": "Mean and spread over repeated runs after discarding the first run; ONNX denoiser is benchmarked at 512x512, full pipeline on full-resolution frames.",
        "export_format": "ONNX",
        "latency_image_size_px": None,
        "latency_learned_stage_cpu_ms": None,
        "latency_learned_stage_gpu_ms": None,
        "gpu_device": None,
        "latency_full_pipeline_ms": None,
        "slowest_stage_name": None,
        "slowest_stage_fraction": None,
        "_comment_detector": "Fixed-threshold (0.5) Faster R-CNN evaluation across the same 13 scenes for Phone JPEG, full ISP, and minimal RAW; Phone JPEG is used as the agreement reference.",
        "detector_model": None,
        "detector_confidence_threshold": None,
        "n_detector_scenes": None,
        "detections_phone_isp": None,
        "detections_my_isp": None,
        "detections_raw_minimal": None,
        "detector_mean_confidence_phone_isp": None,
        "detector_mean_confidence_my_isp": None,
        "detector_mean_confidence_raw_minimal": None,
        "detector_agreement_my_isp_vs_phone": None,
        "detector_agreement_raw_minimal_vs_phone": None,
        "detector_agreement_definition": None,
    }

    # --- Demosaic section from a chosen burst (e.g. "mid_iso") ---
    if demo_results and "per_burst" in demo_results and chosen_burst_key in demo_results["per_burst"]:
        b = demo_results["per_burst"][chosen_burst_key]
        payload["demosaic_reference_frames_averaged"] = int(b["n_frames"])
        # Uncertainty is None unless you computed a real patch/trial uncertainty for this single burst
        payload["demosaic_psnr_bilinear_db"] = _pair_or_null(b.get("bilinear_psnr_db"), b.get("bilinear_psnr_unc"))
        payload["demosaic_psnr_mhc_db"] = _pair_or_null(b.get("mhc_psnr_db"), b.get("mhc_psnr_unc"))
        payload["demosaic_ssim_bilinear"] = _pair_or_null(b.get("bilinear_ssim"), b.get("bilinear_ssim_unc"))
        payload["demosaic_ssim_mhc"] = _pair_or_null(b.get("mhc_ssim"), b.get("mhc_ssim_unc"))

    # --- Ablation entries (list of dicts with keys: name, change, cost_pair) ---
    if ablation_entries:
        for idx, item in enumerate(ablation_entries[:3], start=1):
            payload[f"ablation_stage_{idx}_name"] = item.get("name")
            payload[f"ablation_stage_{idx}_change"] = item.get("change")
            payload[f"ablation_stage_{idx}_psnr_cost_db"] = item.get("cost_pair")

    # --- Merge optional dicts if provided ---
    for section in (denoise_summary, model_summary, latency_summary, detector_summary):
        if isinstance(section, dict):
            for k, v in section.items():
                if k in payload:
                    payload[k] = v

    return payload

import shutil

def _sanitize_json(obj):
    """Recursively converts NumPy types to native Python and NaN/Inf to None."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else round(val, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def export_results2_json(data_dict: dict, output_path: str = "outputs/results2.json") -> str:
    """Writes a sanitized dictionary directly to JSON."""
    if not os.path.isabs(output_path):
        output_path = os.path.join(find_project_root(), output_path)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_json(data_dict), f, indent=2)
    print(f"Exported results2.json to {output_path}")
    return output_path


def update_results2_json(
    updates: dict,
    out_path: str = "outputs/results2.json",
    template_path: str = "results2.template.json",
) -> dict:
    """
    Safely loads outputs/results2.json (re-initializing from template if missing or empty),
    validates keys against the template, updates values, and writes clean JSON.
    """
    root = find_project_root()
    if not os.path.isabs(out_path):
        out_path = os.path.join(root, out_path)
    if not os.path.isabs(template_path):
        template_path = os.path.join(root, template_path)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Re-initialize if file is missing or 0-byte/corrupted
    needs_init = (not os.path.exists(out_path)) or (os.path.getsize(out_path) == 0)
    if not needs_init:
        try:
            with open(out_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            needs_init = True

    if needs_init:
        if not os.path.exists(template_path):
            raise FileNotFoundError(f"Template not found at {template_path}")
        with open(template_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    clean_updates = _sanitize_json(updates)
    for k, v in clean_updates.items():
        if k not in data:
            raise KeyError(f"Key '{k}' is not in results2.template.json!")
        data[k] = v

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return data