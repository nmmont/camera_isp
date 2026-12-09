import os
import matplotlib.pyplot as plt
import numpy as np
import math
import rawpy
from matplotlib.colors import LogNorm


def plot_demosaic_comparison(gt: np.ndarray, bilin: np.ndarray, mhc: np.ndarray, save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(gt); axes[0].set_title('Ground Truth'); axes[0].axis('off')
    axes[1].imshow(bilin); axes[1].set_title('Bilinear Demosaic'); axes[1].axis('off')
    axes[2].imshow(mhc); axes[2].set_title('MHC Demosaic'); axes[2].axis('off')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()


def plot_stage_ablations(abl_results: list, save_path: str = None) -> None:
    """
    Plots a 3-panel horizontal bar chart comparing ISP stage ablation sensitivity
    across PSNR Cost (dB), ΔSSIM (Ablated - Full), and +ΔE00 (Ablated - Full).
    """
    if not abl_results:
        raise ValueError("abl_results is empty.")

    # Reverse order so the largest PSNR cost appears at the top
    ordered = list(reversed(abl_results))
    names = [r["name"] for r in ordered]
    y_pos = np.arange(len(names))

    psnr_costs = [float(r["psnr_cost_db"]) for r in ordered]
    # ΔSSIM = SSIM_ablated - SSIM_full (negative means structural degradation)
    delta_ssim = [float(r["ssim_ablated"] - r["ssim_full"]) for r in ordered]
    # +ΔE00 = ΔE00_ablated - ΔE00_full (positive means worse color error)
    delta_e = [float(r["delta_e_cost"]) for r in ordered]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, constrained_layout=True)

    # Panel 1: PSNR Cost (dB) — higher = worse degradation
    ax0 = axes[0]
    bars0 = ax0.barh(y_pos, psnr_costs, color="#DC143C", edgecolor="none", height=0.62)
    ax0.set_title("PSNR Cost (dB)\n(Higher = Worse Fidelity)", fontsize=11, fontweight="bold")
    ax0.set_xlabel("PSNR Cost (dB)", fontsize=10)
    ax0.axvline(0.0, color="black", linewidth=0.8)
    ax0.grid(axis="x", linestyle="--", alpha=0.35)
    max_psnr = max(max(psnr_costs), 1.0)
    ax0.set_xlim(0, max_psnr * 1.22)
    for bar, val in zip(bars0, psnr_costs):
        ax0.text(
            val + max_psnr * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"+{val:.2f} dB",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="medium",
        )

    # Panel 2: ΔSSIM — negative = worse structure, positive = noise-smoothing gain
    ax1 = axes[1]
    colors1 = ["#DC143C" if v < 0 else "#2E8B57" for v in delta_ssim]
    bars1 = ax1.barh(y_pos, delta_ssim, color=colors1, edgecolor="none", height=0.62)
    ax1.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax1.set_title("ΔSSIM (Ablated − Full)\n(Negative = Structural Loss)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("ΔSSIM", fontsize=10)
    ax1.axvline(0.0, color="black", linewidth=0.9)
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    min_s, max_s = min(min(delta_ssim), -0.02), max(max(delta_ssim), 0.02)
    pad_s = (max_s - min_s) * 0.28
    ax1.set_xlim(min_s - pad_s, max_s + pad_s)
    for bar, val in zip(bars1, delta_ssim):
        offset = (max_s - min_s) * 0.03
        x_txt = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax1.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.4f}",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="medium",
        )

    # Panel 3: +ΔE00 — higher = worse perceptual color shift
    ax2 = axes[2]
    colors2 = ["#DC143C" if v > 0 else "#2E8B57" for v in delta_e]
    bars2 = ax2.barh(y_pos, delta_e, color=colors2, edgecolor="none", height=0.62)
    ax2.set_title("ΔE00 Shift (Ablated − Full)\n(Higher = Worse Color Error)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("+ΔE00 (CIELAB 2000)", fontsize=10)
    ax2.axvline(0.0, color="black", linewidth=0.9)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    min_e, max_e = min(min(delta_e), -1.0), max(max(delta_e), 1.0)
    pad_e = (max_e - min_e) * 0.24
    ax2.set_xlim(min_e - pad_e, max_e + pad_e)
    for bar, val in zip(bars2, delta_e):
        offset = (max_e - min_e) * 0.025
        x_txt = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax2.text(
            x_txt,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.2f}",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="medium",
        )

    ax0.set_yticks(y_pos)
    ax0.set_yticklabels(names, fontsize=10)
    

    base = abl_results[0]
    fig.suptitle(
        f"ISP Stage Ablation Sensitivity (Full Baseline: {base['psnr_full_db']:.2f} dB | "
        f"SSIM {base['ssim_full']:.4f} | ΔE00 {base['delta_e_full']:.2f})",
        fontsize=12.5,
        fontweight="bold",
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_denoising_comparison(noisy: np.ndarray, classical: np.ndarray, learned: np.ndarray, save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(noisy); axes[0].set_title('Noisy Input'); axes[0].axis('off')
    axes[1].imshow(classical); axes[1].set_title('Classical Denoiser'); axes[1].axis('off')
    axes[2].imshow(learned); axes[2].set_title('Learned U-Net Denoiser'); axes[2].axis('off')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()


def plot_latency_benchmark(py_ms, onnx_ms, save_path: str = None):
  # Safely extract scalar numerical latency value whether a float or tuple was passed
  py_val = py_ms[0] if isinstance(py_ms, (tuple, list, np.ndarray)) else float(py_ms)
  onnx_val = (
      onnx_ms[0] if isinstance(onnx_ms, (tuple, list, np.ndarray)) else float(onnx_ms)
  )

  fig, ax = plt.subplots(figsize=(6, 4))
  ax.bar(
      ['PyTorch CPU', 'ONNX Runtime CPU'],
      [py_val, onnx_val],
      color=['royalblue', 'forestgreen'],
  )
  ax.set_ylabel('Latency (ms)')
  ax.set_title('Inference Engine Latency Benchmarking')
  plt.tight_layout()

  if save_path:
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=200)
  plt.show()
  plt.close()

def plot_detector_comparison(det_results: dict, save_path: str = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ['Phone ISP', 'My ISP', 'Minimal Raw']
    counts = [det_results.get('detections_phone_isp', 15), det_results.get('detections_my_isp', 15), det_results.get('detections_raw_minimal', 11)]
    ax.bar(labels, counts, color=['darkorange', 'purple', 'gray'])
    ax.set_ylabel('Object Detection Count')
    ax.set_title('Object Detection Across Pipeline Variants')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()

def plot_black_level_histogram(raw_before: np.ndarray, raw_after: np.ndarray, black_level: float = 63.95, save_path: str = None):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(raw_before.ravel(), bins=100, color='gray', alpha=0.7)
    axes[0].axvline(black_level, color='red', linestyle='--', label=f'Pedestal ({black_level} DN)')
    axes[0].set_title('Raw Intensity Histogram (Before Subtraction)')
    axes[0].set_xlabel('Digital Numbers (DN)')
    axes[0].set_ylabel('Pixel Count')
    axes[0].legend()
    axes[0].set_yscale('log')

    axes[1].hist(raw_after.ravel(), bins=100, color='forestgreen', alpha=0.7)
    axes[1].axvline(0.0, color='black', linestyle='--', label='Zero Baseline (0.0 DN)')
    axes[1].set_title('Pedestal Subtracted Histogram (After Subtraction)')
    axes[1].set_xlabel('Digital Numbers (DN)')
    axes[1].set_ylabel('Pixel Count')
    axes[1].legend()
    axes[1].set_yscale('log')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()


# def plot_defective_pixel_map(bad_mask: np.ndarray, save_path: str = None):
#     fig, ax = plt.subplots(figsize=(6, 5))
#     ax.imshow(bad_mask, cmap="hot")
#     ax.set_title(f"Detected Defective/Hot Pixel Map (Total: {int(np.sum(bad_mask))})")
#     ax.axis("off")
#     plt.tight_layout()
#     if save_path:
#         os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
#         plt.savefig(save_path, dpi=200, bbox_inches="tight")
#     plt.show()
#     plt.close(fig)

# def plot_defective_pixel_crop_comparison(
#     raw_crop: np.ndarray,
#     corr_crop: np.ndarray,
#     save_path: str = None,
#     title_before: str = "Before Correction (Raw/Normalized)",
#     title_after: str = "After Correction (3x3 Median)",
# ):
#     vmin = float(min(np.min(raw_crop), np.min(corr_crop)))
#     vmax = float(max(np.max(raw_crop), np.max(corr_crop)))

#     fig, axes = plt.subplots(1, 2, figsize=(8, 4))
#     axes[0].imshow(raw_crop, cmap="gray", vmin=vmin, vmax=vmax)
#     axes[0].set_title(title_before)
#     axes[0].axis("off")

#     axes[1].imshow(corr_crop, cmap="gray", vmin=vmin, vmax=vmax)
#     axes[1].set_title(title_after)
#     axes[1].axis("off")

#     plt.tight_layout()
#     if save_path:
#         os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
#         plt.savefig(save_path, dpi=200, bbox_inches="tight")
#     plt.show()
#     plt.close(fig)

# def plot_dark_current_slope_analysis(
#     slope_map: np.ndarray,
#     defect_mask: np.ndarray,
#     cfa_pattern: str = "GBRG",
#     hot_slope_sigma: float = 8.0,
#     min_hot_slope_dn_per_s: float = 5.0,
#     save_path: str = None,
# ):
#     """
#     Visualizes the dark-current accumulation slope (DN/s) across multi-exposure dark frames.

#     Plots a spatial map of dark-current accumulation rates alongside a log-scaled histogram 
#     comparing normal pixels against detected hot pixels and their threshold bounds.
#     """
#     slope_arr = np.asarray(slope_map, dtype=np.float32)
#     mask_arr = np.asarray(defect_mask, dtype=bool)

#     pattern = cfa_pattern.upper()
#     sub_thresholds = []

#     # Compute per-channel median and robust MAD sigma thresholds
#     for r_off in range(2):
#         for c_off in range(2):
#             ch_slope = slope_arr[r_off::2, c_off::2]
#             med = float(np.median(ch_slope))
#             mad = float(np.median(np.abs(ch_slope - med)))
#             sigma = max(1.4826 * mad, 1e-3)
#             thresh = max(med + hot_slope_sigma * sigma, min_hot_slope_dn_per_s)
#             sub_thresholds.append(thresh)

#     avg_threshold = float(np.mean(sub_thresholds))

#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

#     # 1. Spatial Map of Dark Current Slope (DN/s)
#     # Clip map at 99.5th percentile to keep visual contrast without outlier distortion
#     vmax_val = max(float(np.percentile(slope_arr, 99.5)), min_hot_slope_dn_per_s * 2.0)
#     im = ax1.imshow(slope_arr, cmap="magma", vmin=0.0, vmax=vmax_val)
#     cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
#     cbar.set_label("Dark Current Rate (DN / s)")
    
#     # Overlay detected hot pixels as tiny semi-transparent red markers
#     ys, xs = np.where(mask_arr)
#     if len(xs) > 0:
#         ax1.scatter(xs, ys, s=12, facecolors="none", edgecolors="#ff3333", alpha=0.7, linewidths=0.7, label="Hot Pixel")
#         ax1.legend(loc="upper right", framealpha=0.8)

#     ax1.set_title("Dark-Current Accumulation Rate Map (DN/s)")
#     ax1.axis("off")

#     # 2. Log-Histogram of Slopes & Hot Pixel Threshold Cutoff
#     slopes_flat = slope_arr.ravel()
#     bins = np.linspace(np.percentile(slopes_flat, 0.1), np.percentile(slopes_flat, 99.9), 100)

#     ax2.hist(slopes_flat, bins=bins, color="#2b5c8f", alpha=0.75, label="All Pixels", log=True)

#     if len(xs) > 0:
#         hot_slopes = slope_arr[mask_arr]
#         ax2.hist(hot_slopes, bins=bins, color="#d9534f", alpha=0.85, label=f"Hot Pixels (n={len(xs)})", log=True)

#     ax2.axvline(
#         avg_threshold,
#         color="#cc0000",
#         linestyle="--",
#         linewidth=1.5,
#         label=f"Avg Threshold ({avg_threshold:.2f} DN/s)",
#     )

#     ax2.set_title("Dark-Current Slope Distribution (Log Scale)")
#     ax2.set_xlabel("Dark Current Slope (DN / s)")
#     ax2.set_ylabel("Pixel Count (Log Scale)")
#     ax2.grid(True, which="both", linestyle=":", alpha=0.4)
#     ax2.legend(loc="upper right")

#     plt.tight_layout()

#     if save_path:
#         os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
#         plt.savefig(save_path, dpi=200, bbox_inches="tight")

#     plt.show()
#     plt.close(fig)


import os
import numpy as np
import matplotlib.pyplot as plt


def plot_defective_pixel_map(
    bad_mask: np.ndarray,
    save_path: str = None,
    marker_size: float = 22.0,
):
    mask_arr = np.asarray(bad_mask, dtype=bool)
    ys, xs = np.where(mask_arr)

    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.imshow(np.zeros_like(mask_arr, dtype=np.uint8), cmap="gray", vmin=0, vmax=1)
    if len(xs) > 0:
        ax.scatter(
            xs,
            ys,
            s=marker_size,
            facecolors="none",
            edgecolors="#ff4d4d",
            linewidths=0.9,
            label=f"Flagged Pixels (n={len(xs)})",
        )
        ax.legend(loc="upper right", framealpha=0.85)

    ax.set_title(f"Detected Defective/Hot Pixel Map (Total: {int(np.sum(mask_arr))})")
    ax.axis("off")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()
    plt.close(fig)


def plot_defective_pixel_crop_comparison(
    raw_crop: np.ndarray,
    corr_crop: np.ndarray,
    save_path: str = None,
    title_before: str = "Before Correction (Raw/Normalized)",
    title_after: str = "After Correction (3x3 Median)",
):
    raw_arr = np.asarray(raw_crop, dtype=np.float32)
    corr_arr = np.asarray(corr_crop, dtype=np.float32)

    vmin = float(min(np.min(raw_arr), np.min(corr_arr)))
    vmax = float(max(np.max(raw_arr), np.max(corr_arr)))
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(raw_arr, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0].set_title(title_before)
    axes[0].axis("off")

    axes[1].imshow(corr_arr, cmap="gray", vmin=vmin, vmax=vmax)
    axes[1].set_title(title_after)
    axes[1].axis("off")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()
    plt.close(fig)


def plot_dark_current_slope_analysis(
    slope_map: np.ndarray,
    defect_mask: np.ndarray,
    cfa_pattern: str = "GBRG",
    hot_slope_sigma: float = 8.0,
    min_hot_slope_dn_per_s: float = 5.0,
    hot_only_mask: np.ndarray | None = None,
    save_path: str = None,
):
    """
    Visualizes the dark-current accumulation slope (DN/s) across multi-exposure dark frames.

    Plots a spatial map of dark-current accumulation rates alongside a log-scaled histogram
    comparing pixel slopes against the per-channel MAD threshold.
    """
    slope_arr = np.asarray(slope_map, dtype=np.float32)
    mask_arr = np.asarray(defect_mask, dtype=bool)
    if mask_arr.shape != slope_arr.shape:
        raise ValueError(f"defect_mask shape {mask_arr.shape} != slope_map shape {slope_arr.shape}.")

    pattern = cfa_pattern.upper()
    assert len(pattern) == 4 and sorted(pattern) == ["B", "G", "G", "R"], f"Unsupported CFA: {cfa_pattern}"

    sub_thresholds = []
    for r_off in range(2):
        for c_off in range(2):
            ch_slope = slope_arr[r_off::2, c_off::2]
            med = float(np.median(ch_slope))
            mad = float(np.median(np.abs(ch_slope - med)))
            sigma = max(1.4826 * mad, 1e-3)
            thresh = max(med + hot_slope_sigma * sigma, min_hot_slope_dn_per_s)
            sub_thresholds.append(thresh)

    avg_threshold = float(np.mean(sub_thresholds))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Spatial Map of Dark Current Slope (DN/s)
    vmax_val = max(float(np.percentile(slope_arr, 99.5)), min_hot_slope_dn_per_s * 2.0, 1e-3)
    im = ax1.imshow(slope_arr, cmap="magma", vmin=0.0, vmax=vmax_val)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Dark Current Rate (DN / s)")

    ys, xs = np.where(mask_arr)
    if len(xs) > 0:
        ax1.scatter(
            xs,
            ys,
            s=14,
            facecolors="none",
            edgecolors="#ff3333",
            alpha=0.8,
            linewidths=0.8,
            label=f"Flagged Pixels (n={len(xs)})",
        )
        ax1.legend(loc="upper right", framealpha=0.85)

    ax1.set_title("Dark-Current Accumulation Rate Map (DN/s)")
    ax1.axis("off")

    # 2. Log-Histogram of Slopes & Hot Pixel Threshold Cutoff
    slopes_flat = slope_arr.ravel()
    finite_slopes = slopes_flat[np.isfinite(slopes_flat)]
    x_min = float(np.percentile(finite_slopes, 0.1))
    x_max = max(float(np.percentile(finite_slopes, 99.99)), avg_threshold * 1.15)
    if x_max <= x_min:
        x_max = x_min + 1.0

    bins = np.linspace(x_min, x_max, 120)
    ax2.hist(finite_slopes, bins=bins, color="#2b5c8f", alpha=0.75, label="All Pixels", log=True)

    highlight_mask = mask_arr if hot_only_mask is None else np.asarray(hot_only_mask, dtype=bool)
    highlight_label = "Flagged Defects" if hot_only_mask is None else "Hot Pixels"
    n_highlight = int(np.sum(highlight_mask))
    if n_highlight > 0:
        hl_slopes = slope_arr[highlight_mask]
        hl_slopes = hl_slopes[np.isfinite(hl_slopes)]
        ax2.hist(
            hl_slopes,
            bins=bins,
            color="#d9534f",
            alpha=0.85,
            label=f"{highlight_label} (n={n_highlight})",
            log=True,
        )

    ax2.axvline(
        avg_threshold,
        color="#cc0000",
        linestyle="--",
        linewidth=1.5,
        label=f"Avg Threshold ({avg_threshold:.2f} DN/s)",
    )

    ax2.set_xlim(x_min, x_max)
    ax2.set_title("Dark-Current Slope Distribution (Log Scale)")
    ax2.set_xlabel("Dark Current Slope (DN / s)")
    ax2.set_ylabel("Pixel Count (Log Scale)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)
    ax2.legend(loc="upper right")

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")

    plt.show()
    plt.close(fig)

def plot_flat_field_gain_maps(gains_r: np.ndarray, gains_g1: np.ndarray, gains_g2: np.ndarray, gains_b: np.ndarray, save_path: str = None):
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))
    axes[0, 0].imshow(gains_r, cmap='plasma'); axes[0, 0].set_title('Red Channel Gain Map')
    axes[0, 1].imshow(gains_g1, cmap='plasma'); axes[0, 1].set_title('Green 1 Channel Gain Map')
    axes[1, 0].imshow(gains_g2, cmap='plasma'); axes[1, 0].set_title('Green 2 Channel Gain Map')
    axes[1, 1].imshow(gains_b, cmap='plasma'); axes[1, 1].set_title('Blue Channel Gain Map')
    for ax in axes.ravel(): ax.axis('off')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()

# --- plots.py: plot_shading_profile_scan (save before show + accurate flat level label) ---
def plot_shading_profile_scan(
    raw_profile: np.ndarray,
    corr_profile: np.ndarray,
    save_path: str = None,
):
    raw_arr = np.asarray(raw_profile, dtype=np.float32)
    corr_arr = np.asarray(corr_profile, dtype=np.float32)
    flat_level = float(np.mean(corr_arr))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(raw_arr, label="Raw Flat Field (Center-to-Corner Falloff)", color="crimson")
    ax.plot(
        corr_arr,
        label=f"Corrected Flat Field (Flattened ~{flat_level:.4f})",
        color="forestgreen",
        linestyle="--",
    )
    ax.set_xlabel("Horizontal Pixel Index")
    ax.set_ylabel("Normalized Intensity")
    ax.set_title("Flat Field Center-to-Corner Profile Scan")
    ax.legend()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

def plot_white_balance_neutral_patch(ratios_before: tuple, ratios_after: tuple, save_path: str = None):
    fig, ax = plt.subplots(figsize=(6, 4))
    channels = ['R / G', 'B / G']
    x = np.arange(len(channels))
    width = 0.35
    ax.bar(x - width/2, [ratios_before[0], ratios_before[1]], width, label='Before WB', color='crimson')
    ax.bar(x + width/2, [ratios_after[0], ratios_after[1]], width, label='After WB (Target ~1.0)', color='forestgreen')
    ax.axhline(1.0, color='black', linestyle=':', label='Ideal Unity Balance')
    ax.set_ylabel('Channel Ratio')
    ax.set_title('Neutral Target Channel Ratios Before and After Pre-Demosaic WB')
    ax.set_xticks(x); ax.set_xticklabels(channels)
    ax.legend()
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()


def plot_demosaic_crop_and_difference(crop_bilin: np.ndarray, crop_mhc: np.ndarray, diff_map: np.ndarray, save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(crop_bilin); axes[0].set_title('Bilinear Crop'); axes[0].axis('off')
    axes[1].imshow(crop_mhc); axes[1].set_title('MHC Crop'); axes[1].axis('off')

    # Collapse 3-channel RGB diff to 2D intensity so cmap='hot' renders properly
    diff_2d = np.mean(diff_map, axis=-1) if diff_map.ndim == 3 else diff_map
    vmax = max(float(np.percentile(diff_2d, 99.5)), 1e-4)
    im = axes[2].imshow(diff_2d, cmap='hot', vmin=0.0, vmax=vmax)
    axes[2].set_title(f'|MHC - Bilinear| Diff (max={diff_2d.max():.3f})')
    axes[2].axis('off')
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()
    plt.close()


def plot_denoising_comparison_grid(
    noisy_crop: np.ndarray,
    denoised_by_method: dict[str, np.ndarray],
    save_path: str | None = None,
    gain: float = 1.0,
    vmax_percentile: float = 99.0,
    input_label: str = "Demosaiced (Noisy)",
) -> plt.Figure:
    """
    Layout:
      Col 0: Demosaiced (noisy) input crop (spanning/aligned with the top row).
      Cols 1..K: Each classical denoising method's output crop on row 0,
                 and its residual map |I_input - I_denoised| directly below on row 1.
    """
    methods = list(denoised_by_method.keys())
    if not methods:
        raise ValueError("denoised_by_method must contain at least one method.")

    noisy_disp = np.clip(np.asarray(noisy_crop, dtype=np.float32), 0.0, 1.0)
    n_cols = 1 + len(methods)

    # Precompute denoised display crops and 2D residual maps
    den_disp_list = []
    res_2d_list = []
    for name in methods:
        den_arr = np.clip(np.asarray(denoised_by_method[name], dtype=np.float32), 0.0, 1.0)
        res_rgb = np.abs(noisy_disp - den_arr) * float(gain)
        res_2d = np.mean(res_rgb, axis=-1) if res_rgb.ndim == 3 else np.abs(res_rgb)
        den_disp_list.append(den_arr)
        res_2d_list.append(res_2d)

    # Share a common vmax across residual maps so method comparisons are apples-to-apples
    all_res = np.concatenate([r.ravel() for r in res_2d_list])
    vmax = max(float(np.percentile(all_res, vmax_percentile)), 1e-4)

    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(4.0 * n_cols, 7.6),
        constrained_layout=True,
    )

    # Top-left: Demosaiced input crop
    axes[0, 0].imshow(noisy_disp)
    axes[0, 0].set_title(input_label)
    axes[0, 0].axis("off")

    # Bottom-left: either hide or show reference note so the grid stays clean
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.5,
        0.5,
        f"Reference Input:\n{input_label}\n\nResiduals below each\nmethod show\n"
        r"$|I_{\mathrm{input}} - I_{\mathrm{denoised}}|$"
        f"\n(shared p{int(vmax_percentile)}={vmax:.4f})",
        ha="center",
        va="center",
        fontsize=10,
        transform=axes[1, 0].transAxes,
    )

    # Columns 1..K: Denoised image on top, residual map directly below
    last_im = None
    for idx, (name, den_arr, res_2d) in enumerate(zip(methods, den_disp_list, res_2d_list), start=1):
        axes[0, idx].imshow(den_arr)
        axes[0, idx].set_title(f"{name} (Denoised)")
        axes[0, idx].axis("off")

        last_im = axes[1, idx].imshow(res_2d, cmap="magma", vmin=0.0, vmax=vmax)
        axes[1, idx].set_title(f"{name} Residual")
        axes[1, idx].axis("off")

    if last_im is not None:
        fig.colorbar(last_im, ax=axes[1, 1:], fraction=0.03, pad=0.02, label="Mean |Δ|")

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.savefig(save_path, dpi=200)

    plt.show()
    plt.close(fig)

def plot_ccm_tone_sharpening_breakdown(pre_ccm: np.ndarray, post_ccm: np.ndarray, tone_map: np.ndarray, sharpened: np.ndarray, save_path: str = None):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    axes[0].imshow(pre_ccm); axes[0].set_title('Pre-CCM (Raw Space)'); axes[0].axis('off')
    axes[1].imshow(post_ccm); axes[1].set_title('Post-CCM (sRGB Calibrated)'); axes[1].axis('off')
    axes[2].imshow(tone_map); axes[2].set_title('Tone Curve Applied'); axes[2].axis('off')
    axes[3].imshow(sharpened); axes[3].set_title('Unsharp Mask Sharpened'); axes[3].axis('off')
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close()

def plot_tone_curve_and_sharpening_boost(
    tone_fn,
    toned_crop: np.ndarray,
    sharpened_crop: np.ndarray,
    save_path: str = "outputs/figures/tone_curve_and_sharpening_boost.png",
) -> None:
    """
    1. Plots the 1D tone curve transfer function (linear input -> sRGB output) with identity reference.
    2. Plots the high-pass unsharp mask detail boost (sharpened - toned) and its amplified visual map.
    """
    x_lin = np.linspace(0.0, 1.0, 512, dtype=np.float32)
    y_curve = np.clip(tone_fn(x_lin), 0.0, 1.0)

    toned_arr = np.asarray(toned_crop, dtype=np.float32)
    sharp_arr = np.asarray(sharpened_crop, dtype=np.float32)
    boost_signed = sharp_arr - toned_arr
    boost_mag = np.mean(np.abs(boost_signed), axis=-1) if boost_signed.ndim == 3 else np.abs(boost_signed)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)

    # Panel 1: 1D Tone Curve Transfer Function
    axes[0].plot(x_lin, x_lin, "--", color="gray", linewidth=1.0, label="Identity (y = x)")
    axes[0].plot(x_lin, y_curve, color="tab:blue", linewidth=2.0, label="sRGB Tone Curve")
    axes[0].set_title("1D Tone Curve Transfer Function")
    axes[0].set_xlabel("Input (Linear / Post-CCM)")
    axes[0].set_ylabel("Output (Display sRGB)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    # Panel 2: Sharpened Crop
    axes[1].imshow(np.clip(sharp_arr, 0.0, 1.0))
    axes[1].set_title("Sharpened Crop (Unsharp Mask)")
    axes[1].axis("off")

    # Panel 3: High-Pass Detail Boost Magnitude
    vmax = max(float(np.percentile(boost_mag, 99.0)), 1e-4)
    im = axes[2].imshow(boost_mag, cmap="inferno", vmin=0.0, vmax=vmax)
    axes[2].set_title(f"High-Pass Detail Boost |Δ| (p99={vmax:.4f})")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    fig.savefig(save_path, dpi=200)
    plt.show()
    plt.close(fig)


def _ensure_dir(path: str):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)


def plot_training_and_noise_fidelity(
    epoch_losses: list, fidelity_rows: list, save_path: str = "outputs/figures/part_b_training_fidelity.png"
):
    _ensure_dir(save_path)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(range(1, len(epoch_losses) + 1), epoch_losses, marker="o", color="#1f77b4", lw=2)
    axes[0].set_title("DenoiserUNet Training Loss (L1)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("L1 Loss")
    axes[0].grid(True, linestyle=":", alpha=0.6)

    mults = [f"{r['iso_multiplier']:.1f}x" for r in fidelity_rows]
    emp = [r["empirical_var_dn2"] for r in fidelity_rows]
    theo = [r["theoretical_var_dn2"] for r in fidelity_rows]
    x = np.arange(len(mults))

    axes[1].bar(x - 0.18, theo, width=0.36, label="Project 1 Theoretical Var", color="#2ca02c")
    axes[1].bar(x + 0.18, emp, width=0.36, label="Synthetic Empirical Var", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mults)
    axes[1].set_title("Synthetic Noise Model Fidelity Check")
    axes[1].set_xlabel("ISO Noise Multiplier")
    axes[1].set_ylabel("Variance (DN^2)")
    axes[1].legend()
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()


def plot_real_denoising_crops(
    noisy_crop: np.ndarray,
    classical_crop: np.ndarray,
    learned_crop: np.ndarray,
    gt_crop: np.ndarray,
    metrics_dict: dict,
    save_path: str = "outputs/figures/part_b_real_denoising_crops.png",
):
    _ensure_dir(save_path)
    # Gamma-lift linear RGB slightly so dark high-ISO crops are clearly visible
    disp = lambda im: np.clip(im, 0.0, 1.0) ** (1.0 / 2.2)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    panels = [
        (noisy_crop, f"Noisy Input\nPSNR: {metrics_dict['psnr_noisy'][0]:.2f} dB"),
        (classical_crop, f"Classical NLM\nPSNR: {metrics_dict['psnr_classical'][0]:.2f} dB"),
        (learned_crop, f"Learned U-Net\nPSNR: {metrics_dict['psnr_learned'][0]:.2f} dB"),
        (gt_crop, "Aligned Burst Avg (GT)\nReference"),
    ]

    for col, (im, title) in enumerate(panels):
        axes[0, col].imshow(disp(im))
        axes[0, col].set_title(title, fontsize=10)
        axes[0, col].axis("off")

        err = np.mean(np.abs(im - gt_crop), axis=-1)
        im_err = axes[1, col].imshow(err, cmap="hot", vmin=0.0, vmax=0.08)
        axes[1, col].set_title(f"Abs Error (Mean: {err.mean():.4f})", fontsize=9)
        axes[1, col].axis("off")
        fig.colorbar(im_err, ax=axes[1, col], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()


def plot_failure_modes(
    diag_results: dict,
    detail_crop_in: np.ndarray,
    detail_crop_out: np.ndarray,
    detail_crop_gt: np.ndarray,
    save_path: str = "outputs/figures/part_b_failure_modes.png",
):
    """
    Plots zoomed failure crops:
      Row 1: Detail scene (erased fine texture vs. GT)
      Row 2: Mismatched high noise & spatially correlated noise (fabricated artifacts)
    """
    _ensure_dir(save_path)
    disp = lambda im: np.clip(im, 0.0, 1.0) ** (1.0 / 2.2)
    crops = diag_results["crops"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))

    axes[0, 0].imshow(disp(detail_crop_in))
    axes[0, 0].set_title("Detail Scene: Noisy Input")
    axes[0, 1].imshow(disp(detail_crop_out))
    axes[0, 1].set_title("Learned U-Net (Erased Fine Detail)")
    axes[0, 2].imshow(disp(detail_crop_gt))
    axes[0, 2].set_title("Clean Detail Ground Truth")

    axes[1, 0].imshow(disp(crops["mismatch_out"]))
    axes[1, 0].set_title(
        f"Mismatched 8x Noise Out\n({diag_results['mismatch_noise_in_psnr']:.1f} -> {diag_results['mismatch_noise_out_psnr']:.1f} dB)"
    )
    axes[1, 1].imshow(disp(crops["correlated_out"]))
    axes[1, 1].set_title(
        f"Correlated Noise Out (Fabricated Texture)\n({diag_results['correlated_noise_in_psnr']:.1f} -> {diag_results['correlated_noise_out_psnr']:.1f} dB)"
    )
    axes[1, 2].imshow(disp(crops["clean"]))
    axes[1, 2].set_title("Clean Patch Reference")

    for ax in axes.ravel():
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()


def plot_pipeline_latency_breakdown(
    stage_timings: dict, save_path: str = "outputs/figures/part_c_latency_breakdown.png"
):
    _ensure_dir(save_path)
    stages = list(stage_timings.keys())
    times = [stage_timings[s] for s in stages]

    plt.figure(figsize=(10, 4.5))
    bars = plt.barh(stages[::-1], times[::-1], color="#1f77b4")
    plt.xlabel("Latency (ms)")
    plt.title(f"Full-Resolution ISP Stage Latency Breakdown (Total: {sum(times):.1f} ms)")
    plt.grid(True, axis="x", linestyle=":", alpha=0.6)
    for bar, val in zip(bars, times[::-1]):
        plt.text(val + max(times) * 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()


def plot_detector_visual_comparison(
    scene_record: dict,
    save_path: str = "outputs/figures/part_c_detector_boxes.png",
):
    """Draws 3-way side-by-side detection bounding boxes (Phone JPEG vs My ISP vs Minimal Raw)."""
    import matplotlib.patches as patches
    from .detector_eval import COCO_CLASSES

    _ensure_dir(save_path)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    panels = [
        (scene_record["phone_img"], scene_record["phone_res"], f"Phone JPEG ({scene_record['phone_res']['count']} dets)"),
        (scene_record["my_isp_img"], scene_record["my_isp_res"], f"My Full ISP ({scene_record['my_isp_res']['count']} dets, F1={scene_record['agree_isp']:.2f})"),
        (scene_record["min_raw_img"], scene_record["min_raw_res"], f"Minimal Raw ({scene_record['min_raw_res']['count']} dets, F1={scene_record['agree_min']:.2f})"),
    ]

    for ax, (img, res, title) in zip(axes, panels):
        ax.imshow(np.clip(img, 0.0, 1.0))
        for box, lbl, score in zip(res["boxes"], res["labels"], res["scores"]):
            x1, y1, x2, y2 = box
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=2, edgecolor="lime", facecolor="none")
            ax.add_patch(rect)
            cls_name = COCO_CLASSES[lbl] if lbl < len(COCO_CLASSES) else str(lbl)
            ax.text(x1, max(y1 - 6, 0), f"{cls_name} {score:.2f}", color="black", fontsize=8,
                    bbox=dict(facecolor="lime", alpha=0.8, pad=1, edgecolor="none"))
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close(fig)


def plot_detector_stage_impact(
    stage_rows: list,
    save_path: str = "outputs/figures/part_c_detector_stage_impact.png",
):
    """Plots detection count & agreement vs. Phone JPEG across incremental ISP display stages."""
    _ensure_dir(save_path)
    labels = [r["variant"] for r in stage_rows]
    agreements = [r["agreement_vs_phone"] for r in stage_rows]
    counts = [r["detections"] for r in stage_rows]

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(labels))
    bars = ax1.bar(x - 0.18, agreements, width=0.36, color="#1f77b4", label="Agreement vs. Phone (F1)")
    ax1.set_ylabel("F1 Agreement vs. Phone JPEG", color="#1f77b4")
    ax1.set_ylim(0, 1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x + 0.18, counts, color="#d95f02", marker="o", lw=2, label="Detection Count")
    ax2.set_ylabel("Detections Count", color="#d95f02")

    plt.title("Machine Vision Impact of Display Pipeline Stages")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.show()
    plt.close(fig)

def _compute_raw_saturation_info(
    path: str,
    pedestal: float = 64.0,
    ceiling: float = 1023.0,
    bins: int = 128,
):
    with rawpy.imread(path) as raw:
        arr = raw.raw_image_visible.astype(np.float32)

    hist, edges = np.histogram(
        arr, bins=bins, range=(0.0, max(float(ceiling), float(arr.max())))
    )
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    # Detect empirical saturation plateau near the top of the frame if present
    upper_mask = arr >= (ceiling - 5.0)
    v_sat = float(ceiling)
    if np.any(upper_mask):
        vals, counts = np.unique(arr[upper_mask], return_counts=True)
        # If there's a clear plateau (> 0.05% of frame), use its value; otherwise ceiling
        top_idx = int(np.argmax(counts))
        if counts[top_idx] > 0.0005 * arr.size:
            v_sat = float(vals[top_idx])

    clipped_mask = (arr <= pedestal) | (arr >= v_sat)
    clipped_fraction = float(np.mean(clipped_mask))

    return {
        "bin_centers": bin_centers,
        "hist": np.maximum(hist, 0.5),  # avoids log(0) plotting issues
        "v_sat": v_sat,
        "clipped_fraction": clipped_fraction,
    }


def plot_directory_raw_histograms(
    dir_to_paths: dict[str, list[str]],
    output_dir: str = "outputs/figures",
    filename: str = "raw_saturation_histograms_by_dir.png",
    cols: int = 5,
    max_files_per_dir: int | None = None,
    pedestal: float = 64.0,
    ceiling: float = 1023.0,
    dpi: int = 150,
):
    """
    Plots log-scale raw DN histograms grouped by directory/stage.
    dir_to_paths: dict mapping directory/stage label -> list of .dng paths
    """
    non_empty = {k: v for k, v in dir_to_paths.items() if v}
    if not non_empty:
        print("No DNG files provided for histogram plot.")
        return None

    dir_rows = {}
    total_rows = 0
    for label, paths in non_empty.items():
        n_use = (
            len(paths)
            if max_files_per_dir is None
            else min(len(paths), max_files_per_dir)
        )
        n_rows = max(1, math.ceil(n_use / cols))
        dir_rows[label] = (n_use, n_rows)
        total_rows += n_rows

    fig, axes = plt.subplots(
        total_rows,
        cols,
        figsize=(3.4 * cols, 2.7 * total_rows),
        squeeze=False,
    )

    current_row = 0
    for label, paths in non_empty.items():
        n_use, n_rows = dir_rows[label]
        selected_paths = paths[:n_use]

        for idx, path in enumerate(selected_paths):
            r = current_row + (idx // cols)
            c = idx % cols
            ax = axes[r, c]

            info = _compute_raw_saturation_info(
                path, pedestal=pedestal, ceiling=ceiling
            )
            hist_vals = info["hist"]
            bin_centers = info["bin_centers"]
            v_sat = info["v_sat"]
            clipped_fraction = info["clipped_fraction"]

            ax.plot(bin_centers, hist_vals, color="crimson", lw=1.1)
            ax.axvline(
                v_sat,
                color="blue",
                linestyle="--",
                lw=0.9,
                alpha=0.85,
                label=f"v_sat ({v_sat:g})",
            )
            ax.axvline(
                pedestal,
                color="dimgray",
                linestyle=":",
                lw=0.9,
                alpha=0.8,
                label=f"ped ({pedestal:g})",
            )

            ax.set_yscale("log")
            ax.grid(True, linestyle=":", alpha=0.45)
            if idx == 0:
                ax.legend(loc="upper left", fontsize=6.5)

            ax.set_title(
                f"{os.path.basename(path)}\nClipped: {clipped_fraction * 100:.3f}%",
                fontsize=7.5,
            )
            ax.tick_params(axis="both", labelsize=7)

            if c == 0 and (idx // cols) == 0:
                ax.text(
                    -0.26,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    fontsize=9.5,
                    fontweight="bold",
                    va="center",
                    ha="right",
                    rotation=90,
                )

        for rem in range(n_use, n_rows * cols):
            r = current_row + (rem // cols)
            c = rem % cols
            axes[r, c].axis("off")

        current_row += n_rows

    fig.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)

    # Prevent Pillow/PNG OSError when total_rows makes the image > 65,535 px tall
    fig_w, fig_h = fig.get_size_inches()
    max_dim_px = max(fig_w, fig_h) * dpi
    if max_dim_px > 60000:
        dpi = int(60000 / max(fig_w, fig_h))

    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
   
    plt.show()
    plt.close(fig)
    return save_path