import os
import json
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from .model import ForestSonificationNN


def generate_synthetic_forest_data(n_samples: int = 5000, seed: int = 42):
    """
    Generate synthetic GEDI telemetry bounded by physical ecological distributions
    and compute target sonification parameters matching the scientific sound design rules.
    """
    np.random.seed(seed)

    # 1. Canopy Height (0 - 70m, lognormal distribution peaking around 25-35m)
    height = np.random.lognormal(mean=3.2, sigma=0.5, size=n_samples)
    height = np.clip(height, 2.0, 68.0)

    # 2. Canopy Cover (0.0 to 1.0, correlated with height)
    cover = np.clip(0.3 + 0.6 * (height / 70.0) + np.random.normal(0, 0.1, size=n_samples), 0.05, 1.0)

    # 3. PAI (0.0 to 8.0 m^2/m^2)
    pai = np.clip(cover * 6.5 + np.random.normal(0, 0.4, size=n_samples), 0.1, 7.8)

    # 4. FHD (0.0 to 4.0 Shannon entropy)
    fhd = np.clip(1.2 + 2.2 * (height / 70.0) + np.random.normal(0, 0.3, size=n_samples), 0.2, 3.9)

    # 5. Biomass (0 to 550 Mg/ha, allometric scaling with height^1.8)
    biomass = np.clip((height / 70.0) ** 1.7 * 500.0 + np.random.normal(0, 20.0, size=n_samples), 5.0, 540.0)

    # 6. NDVI (0.1 to 0.95)
    ndvi = np.clip(0.4 + 0.5 * cover + np.random.normal(0, 0.05, size=n_samples), 0.15, 0.95)

    X_raw = np.stack([height, cover, pai, fhd, biomass, ndvi], axis=1)

    # Target Sonification Parameters matching NASA EIC project rules
    # Pitch: Earth Lydian scale progression C2 (65.4 Hz) to C6 (1046.5 Hz)
    height_norm = height / 70.0
    target_pitch = 65.4 * np.power(2.0, height_norm * 4.0)  # 4 octaves

    # Filter cutoff: 600Hz to 2800Hz with canopy cover
    target_filter = 600.0 + cover * 2200.0

    # Chorus depth: canopy dispersion
    target_chorus = np.clip(cover * 0.8 + 0.2 * (fhd / 4.0), 0.0, 1.0)

    # Arpeggio rate: driven by structural diversity FHD
    target_arp = np.clip(0.8 + 6.0 * (fhd / 4.0), 0.5, 8.0)

    # Subbass amplitude: driven by biomass density
    target_subbass = np.clip((biomass / 500.0) ** 1.2, 0.0, 1.0)

    # Harmonic overtones: driven by PAI leaf surface resonance
    target_overtone = np.clip(pai / 7.5, 0.05, 1.0)

    # Avian activity: peaks in dense, high-diversity canopy
    target_avian = np.clip(cover * 0.5 + (fhd / 4.0) * 0.5, 0.0, 1.0)

    # Wind intensity: interaction of canopy height and air permeability
    target_wind = np.clip(0.3 + 0.6 * (1.0 - cover) * (height / 70.0), 0.05, 1.0)

    Y_raw = np.stack([
        target_pitch,
        target_filter,
        target_chorus,
        target_arp,
        target_subbass,
        target_overtone,
        target_avian,
        target_wind,
    ], axis=1)

    return X_raw, Y_raw


def train_forest_model(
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

    print(f"[Forest Sonification ML] Training on {device}...")
    X_raw, Y_raw = generate_synthetic_forest_data(n_samples=6000)

    # Normalize inputs to [0, 1]
    input_min = ForestSonificationNN.INPUT_MIN.numpy()
    input_max = ForestSonificationNN.INPUT_MAX.numpy()
    X_norm = np.clip((X_raw - input_min) / (input_max - input_min), 0.0, 1.0)

    # Train / Val split
    split_idx = int(0.85 * len(X_norm))
    X_train, X_val = X_norm[:split_idx], X_norm[split_idx:]
    Y_train, Y_val = Y_raw[:split_idx], Y_raw[split_idx:]

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(Y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(Y_val, dtype=torch.float32))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = ForestSonificationNN().to(device)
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
            # Normalize target for balanced loss computation
            out_min = model.OUTPUT_MIN.to(device)
            out_max = model.OUTPUT_MAX.to(device)
            norm_preds = (preds - out_min) / (out_max - out_min)
            norm_by = (by - out_min) / (out_max - out_min)

            loss = criterion(norm_preds, norm_by)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        scheduler.step()

        # Validation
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
                "input_features": ForestSonificationNN.INPUT_FEATURES,
                "output_params": ForestSonificationNN.OUTPUT_PARAMS,
            }, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}")

    print(f"[Forest Sonification ML] Training complete. Best Val Loss: {best_val_loss:.5f}")

    # Export TorchScript for lightweight portable deployment
    model.eval().to("cpu")
    dummy_input = torch.zeros(1, 6, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input, check_trace=False)
    script_path = os.path.join(save_dir, "forest_scripted.pt")
    traced_model.save(script_path)
    print(f"[Forest Sonification ML] Saved TorchScript binary to {script_path}")

    return model


if __name__ == "__main__":
    train_forest_model()
