import platform
import time
import numpy as np
import onnxruntime as ort
import torch


def export_to_onnx(model: torch.nn.Module, onnx_path: str = "models/denoiser.onnx") -> str:
    """Exports 3-channel DenoiserUNet to ONNX with dynamic height and width."""
    import os
    os.makedirs(os.path.dirname(onnx_path) or ".", exist_ok=True)
    model_cpu = model.cpu().eval()
    dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)
    h_dim = torch.export.Dim("height", min=16, max=4096)
    w_dim = torch.export.Dim("width", min=16, max=4096)

    onnx_prog = torch.onnx.export(
        model_cpu,
        (dummy,),
        dynamo=True,
        dynamic_shapes={"x": {2: h_dim, 3: w_dim}},
    )
    onnx_prog.save(onnx_path)
    return onnx_path


class ONNXDenoiserWrapper:
    """Runs ONNX Runtime inference on HWC float32 [0,1] RGB images."""

    def __init__(self, onnx_path: str, provider: str = "CPUExecutionProvider"):
        self.session = ort.InferenceSession(onnx_path, providers=[provider])
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, img_hwc: np.ndarray) -> np.ndarray:
        inp = np.ascontiguousarray(img_hwc.transpose(2, 0, 1)[None, ...], dtype=np.float32)
        out = self.session.run(None, {self.input_name: inp})[0]
        return np.clip(out[0].transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)


def benchmark_onnx_latency(
    model: torch.nn.Module,
    onnx_path: str = "models/denoiser.onnx",
    height: int = 512,
    width: int = 512,
    n_runs: int = 10,
) -> dict:
    """Verifies PyTorch-vs-ONNX parity and measures CPU (and GPU if available) latency."""
    wrapper = ONNXDenoiserWrapper(onnx_path, provider="CPUExecutionProvider")
    test_img = np.random.default_rng(0).uniform(0.0, 1.0, (height, width, 3)).astype(np.float32)

    with torch.no_grad():
        t_in = torch.from_numpy(test_img.transpose(2, 0, 1)).unsqueeze(0)
        pt_out = model.cpu().eval()(t_in)[0].permute(1, 2, 0).numpy()
    ort_out = wrapper(test_img)
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    # 1 warmup + n_runs timed
    _ = wrapper(test_img)
    cpu_times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = wrapper(test_img)
        cpu_times.append((time.perf_counter() - t0) * 1000.0)

    gpu_stats = None
    gpu_device = None
    if "CUDAExecutionProvider" in ort.get_available_providers() and torch.cuda.is_available():
        gpu_device = torch.cuda.get_device_name(0)
        gpu_wrap = ONNXDenoiserWrapper(onnx_path, provider="CUDAExecutionProvider")
        _ = gpu_wrap(test_img)
        gpu_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = gpu_wrap(test_img)
            gpu_times.append((time.perf_counter() - t0) * 1000.0)
        gpu_stats = [float(np.mean(gpu_times)), float(np.std(gpu_times, ddof=1))]

    return {
        "max_abs_diff_vs_pytorch": max_diff,
        "image_size_px": [int(height), int(width)],
        "cpu_ms": [float(np.mean(cpu_times)), float(np.std(cpu_times, ddof=1))],
        "gpu_ms": gpu_stats,
        "gpu_device": gpu_device,
        "hardware": f"{platform.processor() or platform.machine()} ({platform.system()})",
    }


def benchmark_full_pipeline_stages(
    isp_eng, bayer_raw: np.ndarray, shading_map=None, defect_mask=None, denoiser_fn=None
) -> dict:
    """Times every individual stage of ISPPipeline on a full-resolution frame."""
    from .isp_preprocessing import (
        subtract_black_level, clip_saturation, detect_and_correct_defective_pixels,
        apply_bayer_shading_correction, apply_predemosaic_white_balance,
    )
    from .demosaic import demosaic_mhc
    from .denoising_classical import denoise_nlm
    from .color_and_tone import apply_ccm, apply_srgb_tone_curve, apply_unsharp_mask

    timings = {}
    t0 = time.perf_counter()
    curr = clip_saturation(subtract_black_level(bayer_raw.astype(np.float32), isp_eng.black_level), isp_eng.white_level, isp_eng.black_level)
    timings["black_level_and_clip"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr, _ = detect_and_correct_defective_pixels(curr, defect_mask=defect_mask)
    timings["defect_correction"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    if shading_map is not None:
        curr = apply_bayer_shading_correction(curr, shading_map, clip_output=False)
    timings["lens_shading"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr = apply_predemosaic_white_balance(curr, isp_eng.wb_gains, isp_eng.cfa_pattern)
    timings["white_balance"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr = demosaic_mhc(curr, isp_eng.cfa_pattern)
    timings["demosaic_mhc"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr = denoiser_fn(curr) if denoiser_fn is not None else denoise_nlm(curr, h_param=0.02)
    timings["denoise"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr = apply_ccm(curr, isp_eng.ccm, ccm_outputs_xyz=True, exposure_scale=isp_eng.exposure_scale)
    timings["ccm"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr = apply_srgb_tone_curve(curr)
    timings["tone_curve"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    curr = apply_unsharp_mask(curr, sigma=1.0, amount=0.5)
    timings["sharpen"] = (time.perf_counter() - t0) * 1000.0

    total_ms = sum(timings.values())
    slowest_stage = max(timings, key=timings.get)
    return {
        "stage_ms": timings,
        "total_ms": float(total_ms),
        "slowest_stage": slowest_stage,
        "slowest_fraction": float(timings[slowest_stage] / max(total_ms, 1e-6)),
    }
