"""
Master training runner for all Sound of Times ML Sonification Models.
Trains Forest, Ocean, Atmosphere, Vision, and Unified Earth VAE models sequentially,
saving weights, metadata, and TorchScript binaries in their respective folders.
"""

import time
import torch
from .forest.train import train_forest_model
from .ocean.train import train_ocean_model
from .atmosphere.train import train_atmosphere_model
from .vision.train import train_vision_model
from .unified.train import train_unified_model


def train_all(device: str = None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 70)
    print(f"SOUND OF TIMES - TRAINING ALL NEURAL SONIFICATION MODELS")
    print(f"Target Hardware Acceleration: {device.upper()}")
    print("=" * 70)

    start_total = time.time()

    # 1. Forest Model
    print("\n[1/5] Training GEDI Biosphere Sonification Model...")
    t0 = time.time()
    train_forest_model(epochs=20, batch_size=64, device=device)
    print(f"Done in {time.time() - t0:.1f}s")

    # 2. Ocean Model
    print("\n[2/5] Training ECCO Hydrosphere FM Sonification Model...")
    t0 = time.time()
    train_ocean_model(epochs=20, batch_size=64, device=device)
    print(f"Done in {time.time() - t0:.1f}s")

    # 3. Atmosphere Model
    print("\n[3/5] Training MERRA-2 Atmospheric Weather Sonification Model...")
    t0 = time.time()
    train_atmosphere_model(epochs=20, batch_size=64, device=device)
    print(f"Done in {time.time() - t0:.1f}s")

    # 4. Vision Model
    print("\n[4/5] Training SVS Optical Vision Sonification CNN...")
    t0 = time.time()
    train_vision_model(epochs=15, batch_size=32, device=device)
    print(f"Done in {time.time() - t0:.1f}s")

    # 5. Unified Earth VAE
    print("\n[5/5] Training Unified Earth System Cross-Modal VAE...")
    t0 = time.time()
    train_unified_model(epochs=20, batch_size=64, device=device)
    print(f"Done in {time.time() - t0:.1f}s")

    total_time = time.time() - start_total
    print("\n" + "=" * 70)
    print(f"ALL 5 MODELS SUCCESSFULLY TRAINED AND EXPORTED IN {total_time:.1f}s")
    print("Checkpoints and TorchScript binaries saved to respective models/ subdirectories.")
    print("=" * 70)


if __name__ == "__main__":
    train_all()
