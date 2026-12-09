import os
import numpy as np
from scipy.ndimage import median_filter
import glob
import os
import rawpy
import tifffile
import cv2
import re
import struct


def _parse_rational(val) -> float | None:
    """Converts TIFF rational tuples (num, den), Fractions, or numbers to float."""
    if val is None:
        return None
    if isinstance(val, (tuple, list)):
        if len(val) == 2:
            num, den = float(val[0]), float(val[1])
            return (num / den) if den != 0 else None
        if len(val) == 1:
            return float(val[0])
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _parse_int(val) -> int | None:
    """Converts TIFF integer or 1-element tuple/list tags (like ISOSpeedRatings) to int."""
    if val is None:
        return None
    if isinstance(val, (tuple, list)):
        val = val[0] if len(val) > 0 else None
    try:
        return int(round(float(val))) if val is not None else None
    except (TypeError, ValueError):
        return None


def _read_raw_exif_ifd(filehandle, offset: int, byteorder: str) -> dict[int, object]:
    """Reads tag 33434 (ExposureTime), 37377 (ShutterSpeedValue), and 34855 (ISO) from a raw Exif IFD offset."""
    out = {}
    endian = "<" if byteorder in ("<", "II") else ">"
    try:
        filehandle.seek(offset)
        count_bytes = filehandle.read(2)
        if len(count_bytes) < 2:
            return out
        n_entries = struct.unpack(f"{endian}H", count_bytes)[0]
        for _ in range(n_entries):
            entry = filehandle.read(12)
            if len(entry) < 12:
                break
            tag, dtype, count, val_offset = struct.unpack(f"{endian}HHII", entry)
            if tag in (33434, 37377, 34855):
                if dtype == 3 and count == 1:  # SHORT
                    out[tag] = struct.unpack(f"{endian}H", entry[8:10])[0]
                elif dtype == 4 and count == 1:  # LONG
                    out[tag] = val_offset
                elif dtype in (5, 10) and count == 1:  # RATIONAL / SRATIONAL
                    pos = filehandle.tell()
                    filehandle.seek(val_offset)
                    fmt = f"{endian}II" if dtype == 5 else f"{endian}ii"
                    num, den = struct.unpack(fmt, filehandle.read(8))
                    out[tag] = (num, den)
                    filehandle.seek(pos)
    except Exception:
        pass
    return out


def _read_dng_exposure_meta(dng_path: str) -> dict:
    """
    Extracts ISO, exposure time (seconds), and sensor shape from a DNG file,
    handling unpacked ExifTag dicts, raw Exif IFD offsets, SubIFDs, and APEX shutter speed.
    """
    iso = None
    exposure_s = None
    shape = None

    with tifffile.TiffFile(dng_path) as tif:
        pages = [tif.pages[0]]
        if getattr(tif.pages[0], "subifds", None):
            pages.extend(tif.pages[0].subifds)

        for page in pages:
            if shape is None and getattr(page, "shape", None):
                if len(page.shape) >= 2 and page.shape[0] > 512:
                    shape = tuple(page.shape[:2])

            tags = page.tags
            exif_dict = {}

            exif_tag = tags.get("ExifTag") or tags.get(34665)
            if exif_tag is not None:
                if isinstance(exif_tag.value, dict):
                    exif_dict.update(exif_tag.value)
                elif isinstance(exif_tag.value, int):
                    exif_dict.update(_read_raw_exif_ifd(tif.filehandle, exif_tag.value, tif.byteorder))

            for tag in tags.values():
                exif_dict.setdefault(tag.code, tag.value)

            if iso is None:
                iso = _parse_int(exif_dict.get(34855) or exif_dict.get(34866))

            if exposure_s is None:
                exposure_s = _parse_rational(exif_dict.get(33434))
                if exposure_s is None and 37377 in exif_dict:
                    apex_tv = _parse_rational(exif_dict.get(37377))
                    if apex_tv is not None:
                        exposure_s = float(2.0 ** (-apex_tv))

        if shape is None:
            shape = tuple(tif.pages[0].shape[:2])

    # Fallback: parse filename tokens (e.g., iso22, 1_60s, 0.5s, 200ms) if EXIF tags were stripped
    fname = os.path.basename(dng_path).lower()
    if iso is None:
        m_iso = re.search(r"iso[_-]?(\d+)", fname)
        if m_iso:
            iso = int(m_iso.group(1))
    if exposure_s is None:
        m_frac = re.search(r"(\d+)[_-](\d+)s\b", fname)
        m_ms = re.search(r"(\d+(?:\.\d+)?)ms\b", fname)
        m_sec = re.search(r"(\d+(?:\.\d+)?)s\b", fname)
        if m_frac and float(m_frac.group(2)) > 0:
            exposure_s = float(m_frac.group(1)) / float(m_frac.group(2))
        elif m_ms:
            exposure_s = float(m_ms.group(1)) / 1000.0
        elif m_sec:
            exposure_s = float(m_sec.group(1))

    return {"iso": iso, "exposure_s": exposure_s, "shape": shape}


def average_matched_dngs(
    dng_paths: list[str],
    match_exposure: bool = True,
    exp_rel_tol: float = 1e-3,
) -> tuple[np.ndarray, list[str]]:
    """
    Averages DNG raw Bayer frames in float32. When `match_exposure=True`, filters to
    frames matching the first capture's ISO and exposure time (within `exp_rel_tol`)
    when EXIF tags are present.
    """
    if not dng_paths:
        raise FileNotFoundError("No DNG paths provided for averaging.")

    valid_paths = []
    ref_meta = None
    for p in sorted(dng_paths):
        if not os.path.exists(p):
            continue
        m = _read_dng_exposure_meta(p)
        if ref_meta is None:
            ref_meta = m
            valid_paths.append(p)
            continue

        if m["shape"] != ref_meta["shape"]:
            continue

        if match_exposure:
            iso_ok = (ref_meta["iso"] is None) or (m["iso"] is None) or (m["iso"] == ref_meta["iso"])
            if ref_meta["exposure_s"] is not None and m["exposure_s"] is not None:
                exp_ok = abs(m["exposure_s"] - ref_meta["exposure_s"]) <= exp_rel_tol * max(abs(ref_meta["exposure_s"]), 1e-9)
            else:
                exp_ok = True
            if not (iso_ok and exp_ok):
                continue

        valid_paths.append(p)

    if not valid_paths:
        raise ValueError("No compatible DNG frames remained after filtering.")

    stack = []
    for p in valid_paths:
        with rawpy.imread(p) as raw:
            stack.append(raw.raw_image_visible.astype(np.float32))

    avg_bayer = np.mean(np.stack(stack, axis=0), axis=0).astype(np.float32)
    return avg_bayer, valid_paths



def build_multi_exposure_defect_mask(
    dark_dng_paths: list[str],
    target_iso: int | None = None,
    stuck_sigma: float = 6.0,
    hot_slope_sigma: float = 8.0,
    min_hot_slope_dn_per_s: float = 5.0,
    exp_round_decimals: int = 4,
) -> tuple[np.ndarray, dict]:
    """
    Builds a boolean defect mask (stuck/dead + hot pixels) using dark frames
    across multiple exposure times at a matched ISO.
    """
    if not dark_dng_paths:
        raise FileNotFoundError("No dark-frame DNG paths provided.")

    records = []
    for p in sorted(dark_dng_paths):
        meta = _read_dng_exposure_meta(p)
        if meta.get("exposure_s") is not None:
            iso_val = int(meta["iso"]) if meta.get("iso") is not None else None
            records.append((p, iso_val, float(meta["exposure_s"])))

    if not records:
        sample_meta = _read_dng_exposure_meta(sorted(dark_dng_paths)[0])
        raise ValueError(f"No dark frames had a valid ExposureTime. Sample metadata: {sample_meta}")

    iso_counts: dict[int | None, int] = {}
    for _, iso_val, _ in records:
        iso_counts[iso_val] = iso_counts.get(iso_val, 0) + 1

    known_isos = {k: v for k, v in iso_counts.items() if k is not None}
    if target_iso is not None and int(target_iso) in known_isos:
        chosen_iso = int(target_iso)
    elif known_isos:
        chosen_iso = max(known_isos, key=known_isos.get)
        if target_iso is not None:
            print(
                f"Note: No dark frames found at ISO {target_iso} "
                f"(available ISOs: {known_isos}). Using ISO {chosen_iso}."
            )
    else:
        chosen_iso = None

    groups: dict[float, list[str]] = {}
    for p, iso_val, exp_s in records:
        if chosen_iso is not None and iso_val is not None and iso_val != chosen_iso:
            continue
        t_key = round(exp_s, exp_round_decimals)
        groups.setdefault(t_key, []).append(p)

    if not groups:
        raise ValueError(f"No dark frames remained after filtering for ISO {chosen_iso}.")

    exposures = sorted(groups.keys())
    mean_frames = []
    ref_shape = None
    for t in exposures:
        stack = []
        for p in groups[t]:
            with rawpy.imread(p) as raw:
                arr = raw.raw_image_visible.astype(np.float32)
            if ref_shape is None:
                ref_shape = arr.shape
            if arr.shape == ref_shape:
                stack.append(arr)
        if stack:
            mean_frames.append(np.mean(stack, axis=0).astype(np.float32))

    mean_stack = np.stack(mean_frames, axis=0)  # (M, H, W)
    t_arr = np.asarray(exposures, dtype=np.float64)
    h, w = mean_stack.shape[1:]

    stuck_mask = np.zeros((h, w), dtype=bool)
    hot_mask = np.zeros((h, w), dtype=bool)

    if len(exposures) >= 2:
        t_centered = t_arr - np.mean(t_arr)
        denom = float(np.sum(t_centered ** 2))
        y_centered = mean_stack.astype(np.float64) - np.mean(mean_stack, axis=0, keepdims=True, dtype=np.float64)
        slope_map = (np.sum(t_centered[:, None, None] * y_centered, axis=0) / max(denom, 1e-12)).astype(np.float32)
    else:
        slope_map = np.zeros((h, w), dtype=np.float32)

    shortest_frame = mean_stack[0]
    for r_off in range(2):
        for c_off in range(2):
            sub_short = shortest_frame[r_off::2, c_off::2]
            med_s = float(np.median(sub_short))
            mad_s = float(np.median(np.abs(sub_short - med_s)))
            sigma_s = max(1.4826 * mad_s, 1e-3)
            stuck_mask[r_off::2, c_off::2] = np.abs(sub_short - med_s) > (stuck_sigma * sigma_s)

            if len(exposures) >= 2:
                sub_slope = slope_map[r_off::2, c_off::2]
                med_m = float(np.median(sub_slope))
                mad_m = float(np.median(np.abs(sub_slope - med_m)))
                sigma_m = max(1.4826 * mad_m, 1e-3)
                hot_mask[r_off::2, c_off::2] = (
                    (sub_slope > (med_m + hot_slope_sigma * sigma_m))
                    & (sub_slope > min_hot_slope_dn_per_s)
                )

    combined_mask = stuck_mask | hot_mask
    stats = {
        "target_iso": chosen_iso,
        "exposures_s": exposures,
        "frames_per_exposure": {t: len(groups[t]) for t in exposures},
        "n_stuck_dead": int(np.sum(stuck_mask)),
        "n_hot": int(np.sum(hot_mask)),
        "n_total_defects": int(np.sum(combined_mask)),
        "defect_fraction_pct": float(100.0 * np.mean(combined_mask)),
        "slope_map": slope_map,
    }
    return combined_mask, stats

# def detect_and_correct_defective_pixels(
#     bayer: np.ndarray,
#     threshold_std: float = 5.0,
#     defect_mask: np.ndarray | None = None,
# ) -> tuple[np.ndarray, np.ndarray]:
#     """
#     Replaces defective pixels using a 3x3 local median computed PER BAYER CHANNEL
#     so R, G, and B channels never bleed into one another.
#     """
#     arr = np.asarray(bayer, dtype=np.float32)
#     corrected = arr.copy()
#     local_median = np.empty_like(arr)

#     for r_off in range(2):
#         for c_off in range(2):
#             sub = arr[r_off::2, c_off::2]
#             local_median[r_off::2, c_off::2] = median_filter(sub, size=3, mode="reflect")

#     if defect_mask is None:
#         mask = np.zeros_like(arr, dtype=bool)
#         for r_off in range(2):
#             for c_off in range(2):
#                 diff_sub = np.abs(arr[r_off::2, c_off::2] - local_median[r_off::2, c_off::2])
#                 med_d = float(np.median(diff_sub))
#                 mad_d = float(np.median(np.abs(diff_sub - med_d)))
#                 robust_sigma = max(1.4826 * mad_d, 1e-6)
#                 mask[r_off::2, c_off::2] = diff_sub > (float(threshold_std) * robust_sigma)
#     else:
#         mask = np.asarray(defect_mask, dtype=bool)
#         if mask.shape != arr.shape:
#             raise ValueError(f"defect_mask shape {mask.shape} != bayer shape {arr.shape}.")

#     corrected[mask] = local_median[mask]
#     return corrected, mask


def detect_and_correct_defective_pixels(
    bayer: np.ndarray,
    threshold_std: float = 5.0,
    defect_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Replaces defective pixels using a 3x3 local median computed PER BAYER CHANNEL
    so R, G, and B channels never bleed into one another.
    """
    arr = np.asarray(bayer, dtype=np.float32)
    corrected = arr.copy()

    if defect_mask is not None:
        mask = np.asarray(defect_mask, dtype=bool)
        if mask.shape != arr.shape:
            raise ValueError(f"defect_mask shape {mask.shape} != bayer shape {arr.shape}.")

        # Only compute 3x3 per-channel medians at locations flagged in defect_mask
        for r_off in range(2):
            for c_off in range(2):
                sub = arr[r_off::2, c_off::2]
                sub_mask = mask[r_off::2, c_off::2]
                rows, cols = np.nonzero(sub_mask)
                if len(rows) == 0:
                    continue

                padded = np.pad(sub, pad_width=1, mode="reflect")
                replacements = np.empty(len(rows), dtype=np.float32)
                for i, (r, c) in enumerate(zip(rows, cols)):
                    patch_3x3 = padded[r : r + 3, c : c + 3]
                    replacements[i] = np.median(patch_3x3)

                corr_sub = corrected[r_off::2, c_off::2]
                corr_sub[rows, cols] = replacements
        return corrected, mask

    local_median = np.empty_like(arr)
    for r_off in range(2):
        for c_off in range(2):
            sub = arr[r_off::2, c_off::2]
            local_median[r_off::2, c_off::2] = median_filter(sub, size=3, mode="reflect")

    mask = np.zeros_like(arr, dtype=bool)
    for r_off in range(2):
        for c_off in range(2):
            diff_sub = np.abs(arr[r_off::2, c_off::2] - local_median[r_off::2, c_off::2])
            med_d = float(np.median(diff_sub))
            mad_d = float(np.median(np.abs(diff_sub - med_d)))
            robust_sigma = max(1.4826 * mad_d, 1e-6)
            mask[r_off::2, c_off::2] = diff_sub > (float(threshold_std) * robust_sigma)

    corrected[mask] = local_median[mask]
    return corrected, mask

def subtract_black_level(bayer: np.ndarray, black_level: float = 63.9841) -> np.ndarray:
    """Subtracts black level DN pedestal while preserving floating-point precision."""
    return np.maximum(bayer.astype(np.float32) - float(black_level), 0.0)


def clip_saturation(bayer: np.ndarray, white_level: float = 1023.0, black_level: float = 63.9841) -> np.ndarray:
    """Normalizes raw DN to [0.0, 1.0] relative to usable sensor dynamic range."""
    span = max(float(white_level) - float(black_level), 1e-5)
    return np.clip(bayer.astype(np.float32) / span, 0.0, 1.0)


def apply_bayer_shading_correction(
    bayer_norm: np.ndarray, shading_map: np.ndarray, clip_output: bool = False
) -> np.ndarray:
    """Applies per-channel flat-field vignetting gain map."""
    arr = bayer_norm.astype(np.float32)
    g_map = np.asarray(shading_map, dtype=np.float32)
    if g_map.shape != arr.shape:
        raise ValueError(f"Shading map shape {g_map.shape} mismatch with Bayer shape {arr.shape}.")
    corrected = arr * g_map
    return np.clip(corrected, 0.0, 1.0) if clip_output else corrected


def apply_predemosaic_white_balance(
    bayer: np.ndarray, wb_gains: tuple = (1.3718, 1.0, 2.7042), cfa_pattern: str = "GBRG"
) -> np.ndarray:
    """
    Applies von Kries neutral gains to pre-demosaic Bayer pattern.
    FIX: Removed upper hard-clipping at 1.0 to prevent highlight truncation.
    """
    wb_bayer = bayer.copy().astype(np.float32)
    r_gain, g_gain, b_gain = wb_gains
    pattern = cfa_pattern.upper()

    if pattern == "GBRG":
        wb_bayer[0::2, 0::2] *= g_gain
        wb_bayer[0::2, 1::2] *= b_gain
        wb_bayer[1::2, 0::2] *= r_gain
        wb_bayer[1::2, 1::2] *= g_gain
    elif pattern == "RGGB":
        wb_bayer[0::2, 0::2] *= r_gain
        wb_bayer[0::2, 1::2] *= g_gain
        wb_bayer[1::2, 0::2] *= g_gain
        wb_bayer[1::2, 1::2] *= b_gain
    elif pattern == "BGGR":
        wb_bayer[0::2, 0::2] *= b_gain
        wb_bayer[0::2, 1::2] *= g_gain
        wb_bayer[1::2, 0::2] *= g_gain
        wb_bayer[1::2, 1::2] *= r_gain
    elif pattern == "GRBG":
        wb_bayer[0::2, 0::2] *= g_gain
        wb_bayer[0::2, 1::2] *= r_gain
        wb_bayer[1::2, 0::2] *= b_gain
        wb_bayer[1::2, 1::2] *= g_gain
    else:
        raise ValueError(f"Unsupported CFA pattern: {cfa_pattern}")

    # Clamp negative values only; preserve highlights in linear float
    return np.maximum(wb_bayer, 0.0)
###





def check_dataset_clipping(
    directories_dict: dict,
    black_level: float = 63.95,
    white_level: float = 1023.0,
    sat_margin: float = 5.0
) -> dict:
    """
    Step 1 Preflight Audit: Checks DNG captures across directories for
    highlight saturation (raw >= white_level - sat_margin) and shadow clipping (raw <= black_level).
    Prints per-directory and overall clipping statistics.
    """
    try:
        import rawpy
    except ImportError:
        rawpy = None

    print('==================================================')
    print('             Directory DN Audit')
    print(f"Black Pedestal: {black_level:.2f} DN | Ceiling: {white_level:.2f} DN")
    print('==================================================')

    audit_summary = {}
    any_clipping = False

    for label, info in directories_dict.items():
        if isinstance(info, tuple):
            dir_path, ext = info[0], info[1]
        elif isinstance(info, dict):
            dir_path, ext = info.get('path', ''), info.get('ext', '.dng')
        else:
            dir_path, ext = str(info), '.dng'

        files = []
        if os.path.exists(dir_path):
            files = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.lower().endswith(ext.lower())])

        dir_results = []
        dir_clipped_count = 0

        for fpath in files:
            fname = os.path.basename(fpath)
            if rawpy is not None:
                try:
                    with rawpy.imread(fpath) as raw:
                        bayer_raw = raw.raw_image_visible.astype(float)
                        b_level = float(np.mean(raw.black_level_per_channel)) if black_level is None else black_level
                        w_level = float(raw.white_level) if white_level is None else white_level

                    min_dn = float(np.min(bayer_raw))
                    max_dn = float(np.max(bayer_raw))
                    total_px = bayer_raw.size

                    high_clip_px = int(np.sum(bayer_raw >= (w_level - sat_margin)))
                    low_clip_px = int(np.sum(bayer_raw <= b_level))

                    high_pct = (high_clip_px / total_px) * 100.0
                    low_pct = (low_clip_px / total_px) * 100.0

                    is_clipped = (high_clip_px > 0) or (low_clip_px > 0)
                    if is_clipped:
                        dir_clipped_count += 1
                        any_clipping = True

                    dir_results.append({
                        'filename': fname,
                        'is_clipped': is_clipped,
                        'min_dn': min_dn,
                        'max_dn': max_dn,
                        'high_clip_px': high_clip_px,
                        'high_clip_pct': high_pct,
                        'low_clip_px': low_clip_px,
                        'low_clip_pct': low_pct
                    })
                except Exception:
                    pass

        #status_str = f'{dir_clipped_count}/{len(files)} files clipped' if dir_clipped_count > 0 else '✅ CLEAN'
        print(f'Directory [{label}] ({len(files)} files)')#: {status_str}')
        if dir_results:
            min_all = min(r['min_dn'] for r in dir_results)
            max_all = max(r['max_dn'] for r in dir_results)
            print(f'   ↳ Global DN Range: [{min_all:.1f}, {max_all:.1f}] DN')

        audit_summary[label] = {
            'dir_path': dir_path,
            'total_files': len(files),
            'clipped_files': dir_clipped_count,
            'results': dir_results
        }

    return {
        'all_clean': not any_clipping,
        'summary': audit_summary
    }

def build_per_channel_shading_map(
    flat_2d: np.ndarray,
    cfa_pattern: str = "GBRG",
    smooth_sigma: float = 15.0,
    center_half_px: int = 16,
    min_gain: float = 0.5,
    max_gain: float = 4.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    pattern = cfa_pattern.upper()
    assert len(pattern) == 4 and sorted(pattern) == ["B", "G", "G", "R"], f"Unsupported CFA: {cfa_pattern}"

    full_gain = np.ones_like(flat_2d, dtype=np.float32)
    channel_gains: dict[str, np.ndarray] = {}
    green_idx = 1

    for r_off in range(2):
        for c_off in range(2):
            ch_char = pattern[r_off * 2 + c_off]
            key = ch_char if ch_char != "G" else f"G{green_idx}"
            if ch_char == "G":
                green_idx += 1

            sub_plane = flat_2d[r_off::2, c_off::2]
            sh, sw = sub_plane.shape
            cy, cx = sh // 2, sw // 2
            center_patch = sub_plane[
                max(0, cy - center_half_px) : min(sh, cy + center_half_px),
                max(0, cx - center_half_px) : min(sw, cx + center_half_px),
            ]
            center_val = max(float(np.median(center_patch)), 1e-6)

            smoothed = cv2.GaussianBlur(sub_plane.astype(np.float32), (0, 0), sigmaX=smooth_sigma, sigmaY=smooth_sigma)
            gain_plane = np.clip(center_val / np.maximum(smoothed, 1e-6), min_gain, max_gain).astype(np.float32)

            channel_gains[key] = gain_plane
            full_gain[r_off::2, c_off::2] = gain_plane

    return full_gain, channel_gains
