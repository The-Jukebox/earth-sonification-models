import os
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from .model import OceanSonificationNN


def generate_synthetic_ocean_data(n_samples: int = 5000, seed: int = 42):
    """
    Generate synthetic ECCO physical oceanography telemetry
    and compute target FM sonification parameters.
    """
    np.random.seed(seed)

    # 1. Temperature (-2.0 to 32.0 C)
    temp = np.random.uniform(2.0, 30.0, size=n_samples)

    # 2. Salinity (32.0 to 37.5 PSU)
    salinity = np.random.normal(35.0, 1.2, size=n_samples)
    salinity = np.clip(salinity, 31.0, 37.8)

    # 3. Current speed (0.0 to 2.2 m/s, e.g. Gulf Stream can reach 2 m/s)
    speed = np.random.exponential(scale=0.35, size=n_samples)
    speed = np.clip(speed, 0.02, 2.2)

    # 4. Depth (-5000 to 0 m)
    depth = -np.random.exponential(scale=800.0, size=n_samples)
    depth = np.clip(depth, -4800.0, 0.0)

    # 5. Latitude (-60 to 60 deg)
    lat = np.random.uniform(-55.0, 55.0, size=n_samples)

    # 6. Vorticity (-1.0 to 1.0)
    vorticity = np.random.uniform(-0.9, 0.9, size=n_samples)

    X_raw = np.stack([temp, salinity, speed, depth, lat, vorticity], axis=1)

    # Physics-based mapping to acoustic synthesis targets
    # Carrier frequency: Temperature governs base pitch (cold water deep drone ~55Hz, warm surface up to 440Hz)
    temp_norm = np.clip((temp - 2.0) / 28.0, 0.0, 1.0)
    target_carrier = 55.0 + temp_norm * 385.0

    # Harmonicity ratio: Salinity alters harmonic dissonance/brightness
    sal_norm = np.clip((salinity - 31.0) / 6.8, 0.0, 1.0)
    target_harmonicity = 1.0 + sal_norm * 2.5

    # Modulation index: Current speed & vorticity create FM turbulence
    target_mod_index = 0.5 + 4.5 * (speed / 2.0) + 0.8 * np.abs(vorticity)

    # Surge period: Ocean swell frequency inversely related to velocity
    target_surge_period = np.clip(12.0 - 8.0 * (speed / 2.0), 2.5, 13.0)

    # Stereo pan: Current direction influenced by vorticity & latitude Coriolis
    target_pan = np.clip(vorticity * 0.7 + np.sin(np.radians(lat)) * 0.3, -0.95, 0.95)

    # Underwater LPF: Lowers with depth (higher frequencies absorb faster in deep water)
    depth_norm = np.clip(-depth / 4000.0, 0.0, 1.0)
    target_lpf = 4200.0 - depth_norm * 3700.0

    # Buoyancy resonance: density gradient function of (salinity - 35) + (20 - temp)
    density_factor = (sal_norm * 0.6) + ((1.0 - temp_norm) * 0.4)
    target_buoyancy = np.clip(density_factor, 0.05, 0.95)

    Y_raw = np.stack([
        target_carrier,
        target_harmonicity,
        target_mod_index,
        target_surge_period,
        target_pan,
        target_lpf,
        target_buoyancy,
    ], axis=1)

    return X_raw, Y_raw


def train_ocean_model(
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    save_dir: str = None,
    device: str = None
):
    if save_dir is None:
        save_dir = os.path.dirname(__file__)
    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[Ocean Sonification ML] Training on {device}...")
    X_raw, Y_raw = generate_synthetic_ocean_data(n_samples=6000)

    input_min = OceanSonificationNN.INPUT_MIN.numpy()
    input_max = OceanSonificationNN.INPUT_MAX.numpy()
    X_norm = np.clip((X_raw - input_min) / (input_max - input_min), 0.0, 1.0)

    split_idx = int(0.85 * len(X_norm))
    X_train, X_val = X_norm[:split_idx], X_norm[split_idx:]
    Y_train, Y_val = Y_raw[:split_idx], Y_raw[split_idx:]

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(Y_val, dtype=torch.float32))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = OceanSonificationNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            preds = model(bx)
            out_min = model.OUTPUT_MIN.to(device)
            out_max = model.OUTPUT_MAX.to(device)
            norm_preds = (preds - out_min) / (out_max - out_min)
            norm_by = (by - out_min) / (out_max - out_min)

            loss = criterion(norm_preds, norm_by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                preds = model(bx)
                out_min = model.OUTPUT_MIN.to(device)
                out_max = model.OUTPUT_MAX.to(device)
                norm_preds = (preds - out_min) / (out_max - out_min)
                norm_by = (by - out_min) / (out_max - out_min)
                loss = criterion(norm_preds, norm_by)
                val_loss += loss.item() * len(bx)

        train_loss /= len(X_train)
        val_loss /= len(X_val)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(save_dir, "checkpoint.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "input_features": OceanSonificationNN.INPUT_FEATURES,
                "output_params": OceanSonificationNN.OUTPUT_PARAMS,
            }, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

    print(f"[Ocean Sonification ML] Training complete. Best Val Loss: {best_val_loss:.5f}")

    model.eval().to("cpu")
    dummy_input = torch.zeros(1, 6, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input, check_trace=False)
    script_path = os.path.join(save_dir, "ocean_scripted.pt")
    traced_model.save(script_path)
    print(f"[Ocean Sonification ML] Saved TorchScript binary to {script_path}")

    return model


if __name__ == "__main__":
    train_ocean_model()
