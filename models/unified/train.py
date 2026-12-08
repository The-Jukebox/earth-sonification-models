import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np

from .model import EarthSystemVAE
from ..forest.train import generate_synthetic_forest_data
from ..ocean.train import generate_synthetic_ocean_data
from ..atmosphere.train import generate_synthetic_atmosphere_data
from ..forest.model import ForestSonificationNN
from ..ocean.model import OceanSonificationNN
from ..atmosphere.model import AtmosphereSonificationNN


def generate_unified_earth_dataset(n_samples: int = 5000, seed: int = 42):
    """
    Generate unified multi-sphere planetary dataset combining GEDI, ECCO, and MERRA-2,
    and compute target master Earth symphonic parameters.
    """
    np.random.seed(seed)
    f_raw, _ = generate_synthetic_forest_data(n_samples, seed=seed)
    o_raw, _ = generate_synthetic_ocean_data(n_samples, seed=seed+1)
    a_raw, _ = generate_synthetic_atmosphere_data(n_samples, seed=seed+2)

    # Normalize each modality
    f_norm = np.clip((f_raw - ForestSonificationNN.INPUT_MIN.numpy()) / (ForestSonificationNN.INPUT_MAX.numpy() - ForestSonificationNN.INPUT_MIN.numpy()), 0.0, 1.0)
    o_norm = np.clip((o_raw - OceanSonificationNN.INPUT_MIN.numpy()) / (OceanSonificationNN.INPUT_MAX.numpy() - OceanSonificationNN.INPUT_MIN.numpy()), 0.0, 1.0)
    a_norm = np.clip((a_raw - AtmosphereSonificationNN.INPUT_MIN.numpy()) / (AtmosphereSonificationNN.INPUT_MAX.numpy() - AtmosphereSonificationNN.INPUT_MIN.numpy()), 0.0, 1.0)

    X_joint = np.concatenate([f_norm, o_norm, a_norm], axis=1)  # shape (n_samples, 18)

    # Target Master Earth Symphonic Parameters:
    # 0: root_chord_freq_hz: Harmonized across ocean temperature & forest height
    target_root_freq = 65.4 + (f_norm[:, 0] * 0.5 + o_norm[:, 0] * 0.5) * 196.2  # C2 to C4

    # 1: harmony_complexity: foliage diversity + ocean vorticity + aerosol dynamics
    target_harmony = np.clip(f_norm[:, 3] * 0.4 + np.abs(o_norm[:, 5]) * 0.3 + a_norm[:, 3] * 0.3, 0.05, 0.95)

    # 2: biosphere_ocean_blend: relative biomass vs ocean thermal heat content
    target_blend = np.clip(f_norm[:, 4] / (f_norm[:, 4] + o_norm[:, 0] + 0.1), 0.0, 1.0)

    # 3: atmospheric_swirl_hz: wind speed + current speed swirl LFO
    target_swirl = np.clip(0.1 + a_norm[:, 1] * 1.5 + o_norm[:, 2] * 0.4, 0.05, 2.0)

    # 4: global_resonance_gain: composite planetary vitality index
    target_resonance = np.clip(0.3 * f_norm[:, 5] + 0.4 * (1.0 - a_norm[:, 0]) + 0.3 * o_norm[:, 1], 0.1, 0.95)

    # 5: nostalgia_piano_tempo: calmer for pristine biosphere, faster for intense weather
    target_tempo = np.clip(60.0 + a_norm[:, 1] * 35.0 - f_norm[:, 4] * 15.0, 50.0, 110.0)

    # 6: golden_record_warmth: Voyager 1977 warmth factor
    target_warmth = np.clip(0.6 + 0.35 * f_norm[:, 1] - 0.2 * a_norm[:, 5], 0.1, 0.95)

    # 7: cosmic_reverb_wet: vastness of ocean and clouds
    target_reverb = np.clip(0.2 + 0.4 * o_norm[:, 3] + 0.35 * a_norm[:, 4], 0.1, 0.95)

    Y_sonif = np.stack([
        target_root_freq,
        target_harmony,
        target_blend,
        target_swirl,
        target_resonance,
        target_tempo,
        target_warmth,
        target_reverb,
    ], axis=1)

    return X_joint, Y_sonif


def train_unified_model(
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

    print(f"[Unified Earth VAE ML] Training on {device}...")
    X_joint, Y_sonif = generate_unified_earth_dataset(n_samples=6000)

    split_idx = int(0.85 * len(X_joint))
    x_train, x_val = X_joint[:split_idx], X_joint[split_idx:]
    y_train, y_val = Y_sonif[:split_idx], Y_sonif[split_idx:]

    train_ds = TensorDataset(torch.tensor(x_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_ds = TensorDataset(torch.tensor(x_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = EarthSystemVAE().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sonif_loss_fn = nn.SmoothL1Loss()
    recon_loss_fn = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for bx, by_sonif in train_loader:
            bx, by_sonif = bx.to(device), by_sonif.to(device)
            optimizer.zero_grad()

            recon_x, mu, logvar, pred_sonif = model(bx)

            # 1. Telemetry Reconstruction loss
            recon_loss = recon_loss_fn(recon_x, bx)

            # 2. KL Divergence
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / bx.size(0)

            # 3. Sonification Target Supervision
            out_min = model.SONIF_MIN.to(device)
            out_max = model.SONIF_MAX.to(device)
            norm_pred_sonif = (pred_sonif - out_min) / (out_max - out_min)
            norm_by_sonif = (by_sonif - out_min) / (out_max - out_min)
            sonif_loss = sonif_loss_fn(norm_pred_sonif, norm_by_sonif)

            # Composite Loss
            loss = recon_loss + 0.005 * kl_loss + 1.2 * sonif_loss

            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(bx)
        scheduler.step()

        # Validation
        model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for bx, by_sonif in val_loader:
                bx, by_sonif = bx.to(device), by_sonif.to(device)
                recon_x, mu, logvar, pred_sonif = model(bx)
                recon_loss = recon_loss_fn(recon_x, bx)
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / bx.size(0)

                out_min = model.SONIF_MIN.to(device)
                out_max = model.SONIF_MAX.to(device)
                norm_pred_sonif = (pred_sonif - out_min) / (out_max - out_min)
                norm_by_sonif = (by_sonif - out_min) / (out_max - out_min)
                sonif_loss = sonif_loss_fn(norm_pred_sonif, norm_by_sonif)

                loss = recon_loss + 0.005 * kl_loss + 1.2 * sonif_loss
                total_val_loss += loss.item() * len(bx)

        total_train_loss /= len(x_train)
        total_val_loss /= len(x_val)

        if total_val_loss < best_val_loss:
            best_val_loss = total_val_loss
            ckpt_path = os.path.join(save_dir, "checkpoint.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": total_val_loss,
                "sonif_params": EarthSystemVAE.SONIF_PARAMS,
            }, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} | Total Train Loss: {total_train_loss:.5f} | Val Loss: {total_val_loss:.5f}")

    print(f"[Unified Earth VAE ML] Training complete. Best Val Loss: {best_val_loss:.5f}")

    model.eval().to("cpu")
    dummy_input = torch.zeros(1, 18, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input, check_trace=False)
    script_path = os.path.join(save_dir, "unified_scripted.pt")
    traced_model.save(script_path)
    print(f"[Unified Earth VAE ML] Saved TorchScript binary to {script_path}")

    return model


if __name__ == "__main__":
    train_unified_model()
