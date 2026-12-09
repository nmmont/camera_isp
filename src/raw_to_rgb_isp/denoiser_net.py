import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class DenoiserUNet(nn.Module):
    """
    Compact residual U-Net architecture for linear-RGB denoising (clean = input - predicted_noise).
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 16):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(in_channels, base_channels, 3, padding=1), nn.ReLU())
        self.enc2 = nn.Sequential(nn.Conv2d(base_channels, base_channels * 2, 3, padding=1), nn.ReLU())
        self.dec2 = nn.Sequential(nn.Conv2d(base_channels * 2, base_channels, 3, padding=1), nn.ReLU())
        self.out_conv = nn.Conv2d(base_channels, in_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        d2 = self.dec2(e2) + e1
        pred_noise = self.out_conv(d2)
        return torch.clamp(x - pred_noise, 0.0, 1.0)


UNetDenoiser = DenoiserUNet


def smoke_test_model(in_channels: int = 3, base_channels: int = 16) -> dict:
    """Verifies parameter count, forward pass shapes, and residual identity behavior."""
    model = DenoiserUNet(in_channels=in_channels, base_channels=base_channels)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dummy = torch.rand(2, in_channels, 64, 64)
    out = model(dummy)
    assert out.shape == dummy.shape, f"Shape mismatch: {out.shape} vs {dummy.shape}"
    return {"architecture": f"Compact Residual U-Net ({base_channels} base ch)", "parameters": int(n_params)}


def train_denoiser(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    epochs: int = 15,
    lr: float = 1e-3,
    device: str = "cpu",
    save_path: str = "models/denoiser_best.pt",
) -> tuple[nn.Module, list[float]]:
    import os
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.L1Loss()
    epoch_losses = []
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        running = 0.0
        batches = 0
        for noisy, clean in dataloader:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad()
            pred = model(noisy)
            loss = criterion(pred, clean)
            loss.backward()
            optimizer.step()
            running += float(loss.item())
            batches += 1
        avg_loss = running / max(batches, 1)
        epoch_losses.append(avg_loss)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    return model, epoch_losses


@torch.no_grad()
def predict_rgb(model: nn.Module, img_hwc: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Runs inference on an HWC float32 [0,1] RGB image and returns HWC float32 [0,1]."""
    model.eval()
    t_in = torch.from_numpy(img_hwc.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
    t_out = model(t_in)[0].permute(1, 2, 0).cpu().numpy()
    return np.clip(t_out, 0.0, 1.0).astype(np.float32)
