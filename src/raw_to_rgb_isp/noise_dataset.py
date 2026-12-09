import numpy as np
import torch
from torch.utils.data import Dataset

import numpy as np
import torch
from torch.utils.data import Dataset


def add_poisson_gaussian_noise(
    image: np.ndarray,
    gain_k: float = 0.01476,
    read_noise: float = 57.76,
    black_level: float = 63.9841,
    white_level: float = 1023.0,
    iso_multiplier: float = 1.0,
    seed: int = None,
) -> np.ndarray:
    """
    Injects Poisson shot noise + Gaussian read noise.
    FIX: Keeps ADC read noise floor constant in DN rather than multiplying by eff_k^2.
    """
    rng = np.random.default_rng(seed)
    img_clean = np.nan_to_num(image.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    img_clean = np.clip(img_clean, 0.0, 1.0)
    span = max(float(white_level) - float(black_level), 1.0)

    eff_k = max(float(gain_k) * float(iso_multiplier), 1e-6)
    signal_dn = img_clean * span
    signal_e = np.maximum(signal_dn / eff_k, 0.0)

    # 1. Photon Shot noise (scales with eff_k)
    poisson_e = rng.poisson(signal_e).astype(np.float32)
    noisy_shot_dn = poisson_e * eff_k

    # 2. Sensor/ADC Read noise (constant baseline floor in DN)
    read_std_dn = float(read_noise) * float(gain_k)
    gaussian_noise_dn = rng.normal(0.0, read_std_dn, size=img_clean.shape).astype(np.float32)

    noisy_norm = (noisy_shot_dn + gaussian_noise_dn) / span
    return np.clip(noisy_norm, 0.0, 1.0).astype(np.float32)


def add_bayer_poisson_gaussian_noise(
    raw_bayer_clean: np.ndarray,
    gain_k: float = 0.01476,
    read_noise: float = 57.76,
    black_level: float = 63.9841,
    white_level: float = 1023.0,
    iso_multiplier: float = 1.0,
    seed: int = None,
) -> np.ndarray:
    """
    Injects sensor noise directly into un-whitebalanced Bayer mosaic DNs before ISP.
    """
    rng = np.random.default_rng(seed)
    span = max(float(white_level) - float(black_level), 1.0)
    dn_clean = np.maximum(raw_bayer_clean.astype(np.float32) - float(black_level), 0.0)

    eff_k = max(float(gain_k) * float(iso_multiplier), 1e-6)
    signal_e = np.maximum(dn_clean / eff_k, 0.0)

    shot_dn = rng.poisson(signal_e).astype(np.float32) * eff_k
    read_std_dn = float(read_noise) * float(gain_k)
    read_dn = rng.normal(0.0, read_std_dn, size=dn_clean.shape).astype(np.float32)

    noisy_bayer_dn = shot_dn + read_dn + float(black_level)
    return np.clip(noisy_bayer_dn, float(black_level), float(white_level))


def verify_synthetic_noise_fidelity(
    clean_patch: np.ndarray,
    gain_k: float = 0.01476,
    read_noise: float = 57.76,
    black_level: float = 63.9841,
    white_level: float = 1023.0,
    iso_multipliers: list = (1.0, 2.0, 4.0),
) -> list[dict]:
    """
    Verifies empirical noise variance on synthetic pairs matches the theoretical
    Poisson-Gaussian variance model: Var(DN) = K * Signal_DN + (read_noise * K)^2.
    """
    span = white_level - black_level
    results = []
    for mult in iso_multipliers:
        eff_k = gain_k * mult
        noisy = add_poisson_gaussian_noise(
            clean_patch, gain_k, read_noise, black_level, white_level, iso_multiplier=mult, seed=42
        )
        diff_dn = (noisy - clean_patch) * span
        emp_var_dn = float(np.var(diff_dn))
        mean_sig_dn = float(np.mean(clean_patch) * span)
        theo_var_dn = float(eff_k * mean_sig_dn + (read_noise * eff_k) ** 2)
        rel_err_pct = 100.0 * abs(emp_var_dn - theo_var_dn) / max(theo_var_dn, 1e-6)

        results.append({
            "iso_multiplier": float(mult),
            "empirical_var_dn2": emp_var_dn,
            "theoretical_var_dn2": theo_var_dn,
            "rel_error_pct": float(rel_err_pct),
        })
    return results


class SyntheticNoiseDataset(Dataset):
    def __init__(
        self,
        clean_patches: list,
        gain_k: float = 0.01476,
        read_noise: float = 57.76,
        black_level: float = 63.9841,
        white_level: float = 1023.0,
        iso_multipliers: tuple = (1.0, 2.0, 4.0),
    ):
        self.clean_patches = clean_patches
        self.gain_k = gain_k
        self.read_noise = read_noise
        self.black_level = black_level
        self.white_level = white_level
        self.iso_multipliers = iso_multipliers

    def __len__(self):
        return len(self.clean_patches)

    def __getitem__(self, idx):
        clean = self.clean_patches[idx]
        mult = float(np.random.choice(self.iso_multipliers))
        noisy = add_poisson_gaussian_noise(
            clean,
            gain_k=self.gain_k,
            read_noise=self.read_noise,
            black_level=self.black_level,
            white_level=self.white_level,
            iso_multiplier=mult,
        )
        t_noisy = torch.from_numpy(noisy.transpose(2, 0, 1)).float()
        t_clean = torch.from_numpy(clean.transpose(2, 0, 1)).float()
        return t_noisy, t_clean


def build_synthetic_training_pairs(
    clean_images: list, patch_size: int = 128, num_patches: int = 1000, seed: int = 42
) -> list:
    rng = np.random.default_rng(seed)
    patches = []
    per_img = max(1, num_patches // max(1, len(clean_images)))
    for img in clean_images:
        h, w, _ = img.shape
        if h < patch_size or w < patch_size:
            continue
        for _ in range(per_img):
            ry = int(rng.integers(0, h - patch_size + 1))
            rx = int(rng.integers(0, w - patch_size + 1))
            patches.append(img[ry : ry + patch_size, rx : rx + patch_size].copy())
    return patches
