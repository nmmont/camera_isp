import numpy as np
from .isp_preprocessing import (
    subtract_black_level, clip_saturation, detect_and_correct_defective_pixels,
    apply_bayer_shading_correction, apply_predemosaic_white_balance
)
from .demosaic import demosaic_bilinear, demosaic_mhc
from .denoising_classical import denoise_nlm
from .color_and_tone import apply_ccm, apply_srgb_tone_curve, apply_unsharp_mask
from .metrics import compute_psnr


class ISPPipeline:
    """
    Configurable stage-chaining ISP pipeline supporting full processing,
    minimal raw execution, and stage ablation testing.
    """
    FULL_STAGES = [
        "black_level", "defect", "shading", "white_balance",
        "demosaic", "denoise", "ccm", "tone_curve", "sharpen"
    ]

    def __init__(self, config: dict = None):
        self.config = config or {}
        bl = self.config.get("black_level_dn", [63.9841, 0.01])
        self.black_level = float(bl[0]) if isinstance(bl, (list, tuple)) else float(bl)
        self.white_level = float(self.config.get("white_level_dn", 1023.0))
        self.wb_gains = tuple(self.config.get("wb_gains", (1.3718, 1.0, 2.7042)))
        self.cfa_pattern = str(self.config.get("cfa_pattern", "GBRG"))
        self.exposure_scale = float(self.config.get("exposure_scale", 0.45))

        default_ccm = [
            [ 1.1323,  0.6410,  0.3815],
            [-0.1091,  2.3368,  0.0538],
            [-0.0606, -1.9705,  3.8475],
        ]
        self.ccm = self.config.get("ccm_matrix", default_ccm)

    def run(
        self,
        bayer_raw: np.ndarray,
        demosaic_method: str = "mhc",
        shading_map: np.ndarray = None,
        defect_mask: np.ndarray = None,
        include_denoise: bool = False,
        denoiser_fn=None,
        exposure_scale: float = None,
        digital_gain: float = 1.0,
    ) -> np.ndarray:
        stages = list(self.FULL_STAGES)
        if not include_denoise:
            stages.remove("denoise")
        return self.run_custom_stages(
            bayer_raw,
            stages=stages,
            demosaic_method=demosaic_method,
            shading_map=shading_map,
            defect_mask=defect_mask,
            denoiser_fn=denoiser_fn,
            exposure_scale=exposure_scale,
            digital_gain=digital_gain,
        )

    def run_minimal_raw(self, bayer_raw: np.ndarray, shading_map: np.ndarray = None) -> np.ndarray:
        sub = subtract_black_level(bayer_raw, self.black_level)
        norm = clip_saturation(sub, self.white_level, self.black_level)
        shaded = apply_bayer_shading_correction(norm, shading_map, clip_output=False)
        wb = apply_predemosaic_white_balance(shaded, self.wb_gains, self.cfa_pattern)
        rgb = demosaic_mhc(wb, self.cfa_pattern)
        return np.clip(rgb, 0.0, 1.0)

    def run_custom_stages(
        self,
        bayer_raw: np.ndarray,
        stages: list,
        demosaic_method: str = "mhc",
        shading_map: np.ndarray = None,
        defect_mask: np.ndarray = None,
        verify_norm: bool = False,
        denoiser_fn=None,
        exposure_scale: float = None,
        digital_gain: float = 1.0,
    ) -> np.ndarray:
        # Normalize aliases ('wb' -> 'white_balance')
        norm_stages = ["white_balance" if s == "wb" else s for s in stages]
        curr = bayer_raw.astype(np.float32).copy()

        # 1. Black level subtraction & normalization to [0.0, 1.0]
        if "black_level" in norm_stages:
            curr = subtract_black_level(curr, self.black_level)
            curr = clip_saturation(curr, self.white_level, self.black_level)
        else:
            curr = clip_saturation(curr, self.white_level, 0.0)

        if verify_norm:
            assert np.issubdtype(curr.dtype, np.floating), f"Expected float dtype, got {curr.dtype}"
            assert np.isfinite(curr).all(), "Step 1 output contains NaN or Inf values."
            assert curr.min() >= 0.0 and curr.max() <= 1.0, (
                f"Step 1 out of [0, 1] range: min={curr.min():.6f}, max={curr.max():.6f}"
            )

        # 2. Defective pixel correction
        if "defect" in norm_stages:
            curr, _ = detect_and_correct_defective_pixels(curr, defect_mask=defect_mask)

        # 3. Per-channel lens shading correction
        if "shading" in norm_stages and shading_map is not None:
            curr = apply_bayer_shading_correction(curr, shading_map, clip_output=False)

        # 4. Pre-demosaic White Balance
        has_wb = "white_balance" in norm_stages
        has_demosaic = "demosaic" in norm_stages
        wb_before_demosaic = has_wb and (
            not has_demosaic or norm_stages.index("white_balance") < norm_stages.index("demosaic")
        )
        if wb_before_demosaic:
            curr = apply_predemosaic_white_balance(curr, self.wb_gains, self.cfa_pattern)

        # 5. Demosaicing
        if has_demosaic:
            if demosaic_method == "mhc":
                curr = demosaic_mhc(curr, self.cfa_pattern)
            else:
                curr = demosaic_bilinear(curr, self.cfa_pattern)

        # 6. Post-demosaic White Balance (ablated ordering)
        if has_wb and not wb_before_demosaic:
            wb_diag = [
                [self.wb_gains[0], 0.0, 0.0],
                [0.0, self.wb_gains[1], 0.0],
                [0.0, 0.0, self.wb_gains[2]],
            ]
            curr = apply_ccm(curr, wb_diag, ccm_outputs_xyz=False, exposure_scale=1.0)

        # 6.5 Linear digital exposure compensation (keeps dark exposures in [0, 1] for denoisers)
        if digital_gain != 1.0:
            curr = np.clip(curr * float(digital_gain), 0.0, 1.0)

        # # 7. Classical Denoising
        # Inside run_custom_stages step 7:
        if "denoise" in norm_stages:
            if denoiser_fn is not None:
                curr = denoiser_fn(curr)
            else:
                curr = denoise_nlm(curr, h_param=0.02)
           

        # 8. Color Correction Matrix (RGB -> XYZ D50 -> Linear sRGB D65)
        # Use method parameter if provided, else fallback to instance attribute
        exp_scale = exposure_scale if exposure_scale is not None else self.exposure_scale

        if "ccm" in norm_stages:
            curr = apply_ccm(curr, self.ccm, ccm_outputs_xyz=True, exposure_scale=exp_scale)
        # if "ccm" in norm_stages:
        #     curr = apply_ccm(curr, self.ccm, ccm_outputs_xyz=True, exposure_scale=self.exposure_scale)

        # 9. sRGB Tone Curve
        if "tone_curve" in norm_stages:
            curr = apply_srgb_tone_curve(curr)

        # 10. Unsharp Masking
        if "sharpen" in norm_stages:
            curr = apply_unsharp_mask(curr, sigma=1.0, amount=0.5)

        return np.clip(curr, 0.0, 1.0)

from skimage.metrics import structural_similarity as compute_ssim
from skimage.color import rgb2lab, deltaE_ciede2000


def compute_mean_delta_e(rgb1: np.ndarray, rgb2: np.ndarray) -> float:
    """Computes mean CIELAB Delta E 2000 between two [0, 1] sRGB images."""
    lab1 = rgb2lab(np.clip(rgb1, 0.0, 1.0))
    lab2 = rgb2lab(np.clip(rgb2, 0.0, 1.0))
    return float(np.mean(deltaE_ciede2000(lab1, lab2)))


#this old below
def run_stage_ablation(
    pipeline: ISPPipeline,
    bayer_raw: np.ndarray,
    reference_rgb: np.ndarray,
    ablation_specs: list,
    shading_map: np.ndarray = None,
    defect_mask: np.ndarray = None,
    include_denoise: bool = False,
    denoiser_fn=None,
) -> list:
    results = []
    full_output = pipeline.run(
        bayer_raw,
        demosaic_method="mhc",
        shading_map=shading_map,
        defect_mask=defect_mask,
        include_denoise=include_denoise,
        denoiser_fn=denoiser_fn,
    )

    psnr_full = float(compute_psnr(full_output, reference_rgb))
    ssim_full = float(compute_ssim(full_output, reference_rgb, channel_axis=-1, data_range=1.0))
    de_full = compute_mean_delta_e(full_output, reference_rgb)

    for spec in ablation_specs:
        name = spec.get("name", "unnamed")
        change = spec.get("change", "modified")
        stages = list(spec.get("stages", ISPPipeline.FULL_STAGES))
        if not include_denoise and "denoise" in stages:
            stages.remove("denoise")
        elif include_denoise and "denoise" not in stages and "demosaic" in stages:
            stages.insert(stages.index("demosaic") + 1, "denoise")

        ablated_output = pipeline.run_custom_stages(
            bayer_raw,
            stages,
            demosaic_method="mhc",
            shading_map=shading_map,
            defect_mask=defect_mask,
            denoiser_fn=denoiser_fn,
        )

        psnr_abl = float(compute_psnr(ablated_output, reference_rgb))
        ssim_abl = float(compute_ssim(ablated_output, reference_rgb, channel_axis=-1, data_range=1.0))
        de_abl = compute_mean_delta_e(ablated_output, reference_rgb)

        results.append({
            "name": name,
            "change": change,
            "psnr_full_db": psnr_full,
            "psnr_ablated_db": psnr_abl,
            "psnr_cost_db": psnr_full - psnr_abl,
            "ssim_full": ssim_full,
            "ssim_ablated": ssim_abl,
            "ssim_cost": ssim_full - ssim_abl,
            "delta_e_full": de_full,
            "delta_e_ablated": de_abl,
            "delta_e_cost": de_abl - de_full,  # positive = worse color error
        })
    return results
