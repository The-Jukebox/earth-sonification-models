import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from .model import VisionSonificationCNN


def generate_synthetic_vision_dataset(n_samples: int = 1500, img_size: int = 128, seed: int = 42):
    """
    Generate synthetic visual frames simulating NASA SVS Earth frames
    (auroras, oceans, city lights, clouds) and compute ground-truth sonification parameters.
    """
    np.random.seed(seed)
    images = np.zeros((n_samples, 3, img_size, img_size), dtype=np.float32)
    cont_targets = np.zeros((n_samples, 7), dtype=np.float32)
    chord_targets = np.zeros(n_samples, dtype=np.int64)

    xx, yy = np.meshgrid(np.linspace(-1, 1, img_size), np.linspace(-1, 1, img_size))
    r = np.sqrt(xx**2 + yy**2)

    for i in range(n_samples):
        # Choose visual frame archetype:
        # 0: Ocean current swirls, 1: Forest canopy green, 2: City night lights, 3: Atmospheric clouds/cyclone
        archetype = np.random.randint(0, 4)

        if archetype == 0:  # Ocean
            base_color = np.array([0.1, 0.3, 0.8], dtype=np.float32).reshape(3, 1, 1)
            wave = np.sin(4.0 * xx + np.random.uniform(0, 6.28)) * np.cos(3.0 * yy)
            img = base_color + 0.25 * wave + np.random.normal(0, 0.05, size=(3, img_size, img_size))
            dominant_chord = 0  # F Lydian
        elif archetype == 1:  # Forest
            base_color = np.array([0.1, 0.7, 0.2], dtype=np.float32).reshape(3, 1, 1)
            texture = np.sin(8.0 * xx) * np.sin(8.0 * yy)
            img = base_color + 0.3 * texture + np.random.normal(0, 0.08, size=(3, img_size, img_size))
            dominant_chord = 1  # G Major
        elif archetype == 2:  # Night Lights
            img = np.zeros((3, img_size, img_size), dtype=np.float32)
            n_stars = np.random.randint(20, 60)
            for _ in range(n_stars):
                cx, cy = np.random.randint(5, img_size-5, size=2)
                img[:, cx-2:cx+3, cy-2:cy+3] += np.random.uniform(0.6, 1.0)
            dominant_chord = 4  # C Major
        else:  # Atmospheric Cyclone
            img = np.ones((3, img_size, img_size), dtype=np.float32) * 0.4
            swirl = np.exp(-3.0 * r) * np.cos(5.0 * np.arctan2(yy, xx))
            img += 0.4 * swirl + np.random.normal(0, 0.04, size=(3, img_size, img_size))
            dominant_chord = 2  # A Minor

        img = np.clip(img, 0.0, 1.0)
        images[i] = img

        # Compute Ground-Truth Physics/Acoustic Mappings:
        # ITU-R BT.709 perceived luminance
        lum = 0.2126 * img[0] + 0.7152 * img[1] + 0.0722 * img[2]
        mean_lum = float(np.mean(lum))

        # Edge gradients via simple finite differences
        dx = np.diff(lum, axis=1)
        dy = np.diff(lum, axis=0)
        edge_energy = float(np.mean(np.abs(dx)) + np.mean(np.abs(dy)))

        # Color warmth: (R + 0.5G) / (B + 0.1)
        mean_rgb = np.mean(img, axis=(1, 2))
        warmth = float((mean_rgb[0] + 0.5 * mean_rgb[1]) / (mean_rgb[2] + 0.1))

        # 1. Pitch: driven by mean luminance
        target_pitch = 110.0 + mean_lum * 770.0
        # 2. Harmonic richness: driven by edge texture
        target_richness = np.clip(edge_energy * 8.0, 0.05, 0.95)
        # 3. Tempo BPM: scan rate
        target_tempo = np.clip(60.0 + edge_energy * 300.0, 40.0, 180.0)
        # 4. Warmth filter cutoff
        target_warmth = np.clip(500.0 + warmth * 1200.0, 400.0, 4400.0)
        # 5. Stereo spread: left vs right luminance bias
        left_lum = np.mean(lum[:, :img_size//2])
        right_lum = np.mean(lum[:, img_size//2:])
        target_pan = np.clip((right_lum - left_lum) * 3.0, -0.9, 0.9)
        # 6. Laser energy
        target_laser = np.clip(mean_lum * 0.7 + edge_energy * 2.0, 0.05, 0.98)
        # 7. Reverb diffusion
        target_reverb = np.clip(0.1 + (1.0 - edge_energy * 4.0) * 0.7, 0.1, 0.9)

        cont_targets[i] = [
            target_pitch,
            target_richness,
            target_tempo,
            target_warmth,
            target_pan,
            target_laser,
            target_reverb,
        ]
        chord_targets[i] = dominant_chord

    return images, cont_targets, chord_targets


def train_vision_model(
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
    save_dir: str = None,
    device: str = None
):
    if save_dir is None:
        save_dir = os.path.dirname(__file__)
    os.makedirs(save_dir, exist_ok=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"[Vision Sonification ML] Training on {device}...")
    images, cont_targets, chord_targets = generate_synthetic_vision_dataset(n_samples=2000)

    split_idx = int(0.85 * len(images))
    img_train, img_val = images[:split_idx], images[split_idx:]
    cont_train, cont_val = cont_targets[:split_idx], cont_targets[split_idx:]
    chord_train, chord_val = chord_targets[:split_idx], chord_targets[split_idx:]

    train_ds = TensorDataset(
        torch.tensor(img_train, dtype=torch.float32),
        torch.tensor(cont_train, dtype=torch.float32),
        torch.tensor(chord_train, dtype=torch.int64),
    )
    val_ds = TensorDataset(
        torch.tensor(img_val, dtype=torch.float32),
        torch.tensor(cont_val, dtype=torch.float32),
        torch.tensor(chord_val, dtype=torch.int64),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = VisionSonificationCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    regression_loss = nn.SmoothL1Loss()
    classification_loss = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for bx, by_cont, by_chord in train_loader:
            bx, by_cont, by_chord = bx.to(device), by_cont.to(device), by_chord.to(device)
            optimizer.zero_grad()
            pred_cont, pred_chord = model(bx)

            out_min = model.OUTPUT_MIN.to(device)
            out_max = model.OUTPUT_MAX.to(device)
            norm_pred_cont = (pred_cont - out_min) / (out_max - out_min)
            norm_by_cont = (by_cont - out_min) / (out_max - out_min)

            loss_r = regression_loss(norm_pred_cont, norm_by_cont)
            loss_c = classification_loss(pred_chord, by_chord)
            loss = loss_r + 0.3 * loss_c

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(bx)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        val_correct = 0
        with torch.no_grad():
            for bx, by_cont, by_chord in val_loader:
                bx, by_cont, by_chord = bx.to(device), by_cont.to(device), by_chord.to(device)
                pred_cont, pred_chord = model(bx)

                out_min = model.OUTPUT_MIN.to(device)
                out_max = model.OUTPUT_MAX.to(device)
                norm_pred_cont = (pred_cont - out_min) / (out_max - out_min)
                norm_by_cont = (by_cont - out_min) / (out_max - out_min)

                loss_r = regression_loss(norm_pred_cont, norm_by_cont)
                loss_c = classification_loss(pred_chord, by_chord)
                loss = loss_r + 0.3 * loss_c
                val_loss += loss.item() * len(bx)
                val_correct += (torch.argmax(pred_chord, dim=-1) == by_chord).sum().item()

        train_loss /= len(img_train)
        val_loss /= len(img_val)
        chord_acc = val_correct / len(img_val)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(save_dir, "checkpoint.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "chord_acc": chord_acc,
                "continuous_params": VisionSonificationCNN.CONTINUOUS_PARAMS,
                "chord_classes": VisionSonificationCNN.CHORD_CLASSES,
            }, ckpt_path)

        if epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | Chord Acc: {chord_acc:.2%}")

    print(f"[Vision Sonification ML] Training complete. Best Val Loss: {best_val_loss:.5f}")

    model.eval().to("cpu")
    dummy_input = torch.zeros(1, 3, 128, 128, dtype=torch.float32)
    traced_model = torch.jit.trace(model, dummy_input, check_trace=False)
    script_path = os.path.join(save_dir, "vision_scripted.pt")
    traced_model.save(script_path)
    print(f"[Vision Sonification ML] Saved TorchScript binary to {script_path}")

    return model


if __name__ == "__main__":
    train_vision_model()
