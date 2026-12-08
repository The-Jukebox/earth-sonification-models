import os
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from .model import AtmosphereSonificationNN


def generate_synthetic_atmosphere_data(n_samples: int = 5000, seed: int = 42):
    """
    Generate synthetic MERRA-2 synoptic atmospheric telemetry
    and compute target soundscape synthesis control parameters.
    """
    np.random.seed(seed)

    # 1. Precipitation Rate (0.0 to 110.0 mm/hr, zero-inflated / exponential)
    is_raining = np.random.binomial(1, 0.45, size=n_samples)
    rain_rate = is_raining * np.random.exponential(scale=12.0, size=n_samples)
    rain_rate = np.clip(rain_rate, 0.0, 110.0)

    # 2. Wind Speed (0.5 to 45.0 m/s, Weibull distribution)
    wind = np.random.weibull(a=1.8, size=n_samples) * 12.0
    wind = np.clip(wind, 0.2, 45.0)

    # 3. Barometric Pressure (930.0 to 1035.0 hPa)
    # Low pressure correlates with storm/rain
    pressure = 1013.25 - (rain_rate / 110.0) * 45.0 - (wind / 45.0) * 20.0 + np.random.normal(0, 8.0, size=n_samples)
    pressure = np.clip(pressure, 925.0, 1038.0)

    # 4. AOD 550nm (0.0 to 2.8, lognormal)
    aod = np.random.lognormal(mean=-1.2, sigma=0.7, size=n_samples)
    aod = np.clip(aod, 0.02, 2.8)

    # 5. Temperature (-35.0 to 45.0 C)
    temp = np.random.normal(15.0, 14.0, size=n_samples)
    temp = np.clip(temp, -38.0, 48.0)

    # 6. Lightning Density (flashes/km^2/yr, heavily correlated with heavy rain & warm temp)
    convective_potential = np.clip((rain_rate / 60.0) * np.maximum(0, temp / 30.0), 0.0, 1.0)
    lightning = convective_potential * np.random.exponential(scale=6.0, size=n_samples)
    lightning = np.clip(lightning, 0.0, 24.0)

    X_raw = np.stack([rain_rate, wind, pressure, aod, temp, lightning], axis=1)

    # Target Mapping to Sonification Parameters
    # Rain droplet rate: non-linear trigger rate with rain intensity
    target_droplet_rate = np.clip((rain_rate / 100.0) ** 0.8 * 175.0, 0.0, 175.0)

    # Wind noise cutoff: aerodynamic turbulence filter rises with wind speed
    target_wind_cutoff = np.clip(150.0 + (wind / 40.0) ** 1.3 * 3200.0, 120.0, 3450.0)

    # Thunder probability: driven by lightning density and convective potential
    target_thunder_prob = np.clip(lightning / 15.0, 0.0, 1.0)

    # Barometric drone pitch: low pressure yields deep ominous rumble (e.g. 40Hz), high pressure rises to ~150Hz
    norm_press = np.clip((pressure - 930.0) / 105.0, 0.0, 1.0)
    target_drone_pitch = 40.0 + norm_press * 160.0

    # Cloud reverb wet: increased moisture and AOD scatter acoustic reflections
    target_reverb = np.clip(0.1 + (rain_rate / 100.0) * 0.5 + (aod / 2.5) * 0.35, 0.05, 0.92)

    # Atmospheric hiss: high aerosol / particulate matter acoustic damping and hiss
    target_hiss = np.clip((aod / 2.5) * 0.7 + (wind / 45.0) * 0.3, 0.0, 1.0)

    # Composite Storm Intensity
    target_storm_intensity = np.clip(
        0.4 * (rain_rate / 80.0) + 0.35 * (wind / 35.0) + 0.25 * (lightning / 10.0),
        0.0, 1.0
    )

    Y_raw = np.stack([
        target_droplet_rate,
        target_wind_cutoff,
        target_thunder_prob,
        target_drone_pitch,
        target_reverb,
        target_hiss,
        target_storm_intensity,
    ], axis=1)

    return X_raw, Y_raw


def train_atmosphere_model(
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

    print(f"[Atmosphere Sonification ML] Training on {device}...")
    X_raw, Y_raw = generate_synthetic_atmosphere_data(n_samples=6000)

    input_min = AtmosphereSonificationNN.INPUT_MIN.numpy()
    input_max = AtmosphereSonificationNN.INPUT_MAX.numpy()
    X_norm = np.clip((X_raw - input_min) / (input_max - input_min), 0.0, 1.0)

    split_idx = int(0.85 * len(X_norm))
    X_train, X_val = X_norm[:split_idx], X_norm[split_idx:]
    Y_train, Y_val = Y_raw[:split_idx], Y_raw[split_idx:]

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(Y_val, dtype=torch.float32))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = AtmosphereSonificationNN().to(device)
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
                "input_features": AtmosphereSonificationNN.INPUT_FEATURES,
                "output_params": AtmosphereSonificationNN.OUTPUT_PARAMS,
            }, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

    print(f"[Atmosphere Sonification ML] Training complete. Best Val Loss: {best_val_loss:.5f}")

    model.eval().to("cpu")
    dummy_input = torch.zeros(1, 6, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input, check_trace=False)
    script_path = os.path.join(save_dir, "atmosphere_scripted.pt")
    traced_model.save(script_path)
    print(f"[Atmosphere Sonification ML] Saved TorchScript binary to {script_path}")

    return model


if __name__ == "__main__":
    train_atmosphere_model()
