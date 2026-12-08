import os
import sys
import json
import argparse
import torch
import numpy as np

from .forest.model import ForestSonificationNN
from .ocean.model import OceanSonificationNN
from .atmosphere.model import AtmosphereSonificationNN
from .vision.model import VisionSonificationCNN
from .unified.model import EarthSystemVAE
from .dsp.synthesizer import (
    synthesize_forest_audio,
    synthesize_ocean_audio,
    synthesize_atmosphere_audio,
    synthesize_vision_audio,
    synthesize_unified_earth_audio,
    save_wav,
)


def load_model(model_name: str, device: str = "cpu"):
    base_dir = os.path.dirname(__file__)

    if model_name == "forest":
        model = ForestSonificationNN().to(device)
        ckpt_path = os.path.join(base_dir, "forest", "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Inference] Loaded trained Forest model from {ckpt_path}")
        return model

    elif model_name == "ocean":
        model = OceanSonificationNN().to(device)
        ckpt_path = os.path.join(base_dir, "ocean", "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Inference] Loaded trained Ocean model from {ckpt_path}")
        return model

    elif model_name == "atmosphere":
        model = AtmosphereSonificationNN().to(device)
        ckpt_path = os.path.join(base_dir, "atmosphere", "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Inference] Loaded trained Atmosphere model from {ckpt_path}")
        return model

    elif model_name == "vision":
        model = VisionSonificationCNN().to(device)
        ckpt_path = os.path.join(base_dir, "vision", "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Inference] Loaded trained Vision model from {ckpt_path}")
        return model

    elif model_name == "unified":
        model = EarthSystemVAE().to(device)
        ckpt_path = os.path.join(base_dir, "unified", "checkpoint.pt")
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            print(f"[Inference] Loaded trained Unified Earth VAE from {ckpt_path}")
        return model

    else:
        raise ValueError(f"Unknown model name: {model_name}")


def run_inference_cli():
    parser = argparse.ArgumentParser(description="Sound of Times - Neural Sonification Inference CLI")
    parser.add_argument("--model", type=str, required=True, choices=["forest", "ocean", "atmosphere", "vision", "unified"])
    parser.add_argument("--dataset-json", type=str, default=None, help="Path to json dataset")
    parser.add_argument("--sample-idx", type=int, default=0, help="Index of sample in measurements array")
    parser.add_argument("--export-wav", type=str, default=None, help="Output path for synthesized audio WAV")
    parser.add_argument("--duration", type=float, default=4.0, help="Audio duration in seconds")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    model = load_model(args.model, device=args.device)

    # Determine input data
    base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    def resolve_dataset_path(override_path, filename):
        if override_path:
            return override_path
        data_subpath = os.path.join(base_dir, "data", filename)
        if os.path.exists(data_subpath):
            return data_subpath
        return os.path.join(base_dir, filename)

    if args.model == "forest":
        json_file = resolve_dataset_path(args.dataset_json, "forest-data.json")
        with open(json_file, "r") as f:
            data = json.load(f)["measurements"][args.sample_idx]
        print(f"\n--- Forest Input Telemetry [Sample #{args.sample_idx}] ---")
        print(f"Location: {data.get('location')} ({data.get('biome')})")
        print(f"Canopy Height: {data.get('canopyHeight')}m | Cover: {data.get('canopyCover')} | Biomass: {data.get('biomass')} Mg/ha")

        params = model.predict_from_dict(data)
        print("\n--- Predicted Sonification Control Parameters ---")
        for k, v in params.items():
            print(f"  {k:25s}: {v:.3f}")

        if args.export_wav:
            audio = synthesize_forest_audio(params, duration_sec=args.duration)
            save_wav(audio, args.export_wav)
            print(f"\n[DSP] Exported synthesized audio to {args.export_wav}")

    elif args.model == "ocean":
        json_file = resolve_dataset_path(args.dataset_json, "ocean-data.json")
        with open(json_file, "r") as f:
            data = json.load(f)["measurements"][args.sample_idx]
        print(f"\n--- Ocean Input Telemetry [Sample #{args.sample_idx}] ---")
        print(f"Location: {data.get('location')} | Temp: {data.get('temperature')}°C | Salinity: {data.get('salinity')} PSU | Speed: {data.get('currentSpeed')} m/s")

        params = model.predict_from_dict(data)
        print("\n--- Predicted Sonification Control Parameters ---")
        for k, v in params.items():
            print(f"  {k:25s}: {v:.3f}")

        if args.export_wav:
            audio = synthesize_ocean_audio(params, duration_sec=args.duration)
            save_wav(audio, args.export_wav)
            print(f"\n[DSP] Exported synthesized audio to {args.export_wav}")

    elif args.model == "atmosphere":
        json_file = resolve_dataset_path(args.dataset_json, "atmosphere-data.json")
        with open(json_file, "r") as f:
            data = json.load(f)["measurements"][args.sample_idx]
        print(f"\n--- Atmosphere Input Telemetry [Sample #{args.sample_idx}] ---")
        print(f"Location: {data.get('location')} | Rain: {data.get('precipitationRate')} mm/hr | Wind: {data.get('windSpeed')} m/s | Pressure: {data.get('barometricPressure')} hPa")

        params = model.predict_from_dict(data)
        print("\n--- Predicted Sonification Control Parameters ---")
        for k, v in params.items():
            print(f"  {k:25s}: {v:.3f}")

        if args.export_wav:
            audio = synthesize_atmosphere_audio(params, duration_sec=args.duration)
            save_wav(audio, args.export_wav)
            print(f"\n[DSP] Exported synthesized audio to {args.export_wav}")

    elif args.model == "vision":
        # Generate or load test frame
        dummy_img = np.random.uniform(0.1, 0.9, size=(128, 128, 3)).astype(np.float32)
        print("\n--- Vision Input Frame: (128x128 RGB test frame) ---")
        params = model.predict_image_array(dummy_img)
        print("\n--- Predicted Vision Sonification Parameters ---")
        for k, v in params.items():
            if isinstance(v, float):
                print(f"  {k:25s}: {v:.3f}")
            else:
                print(f"  {k:25s}: {v}")

        if args.export_wav:
            audio = synthesize_vision_audio(params, duration_sec=args.duration)
            save_wav(audio, args.export_wav)
            print(f"\n[DSP] Exported synthesized audio to {args.export_wav}")

    elif args.model == "unified":
        # Joint 18-dim vector
        dummy_input = torch.zeros(1, 18, dtype=torch.float32).to(args.device)
        model.eval()
        with torch.no_grad():
            _, _, _, sonif = model(dummy_input)
            sonif_arr = sonif.cpu().numpy()[0]
            params = {
                param_name: float(sonif_arr[i])
                for i, param_name in enumerate(model.SONIF_PARAMS)
            }
        print("\n--- Unified Earth Symphonic Parameters ---")
        for k, v in params.items():
            print(f"  {k:25s}: {v:.3f}")

        if args.export_wav:
            audio = synthesize_unified_earth_audio(params, duration_sec=args.duration)
            save_wav(audio, args.export_wav)
            print(f"\n[DSP] Exported synthesized audio to {args.export_wav}")


if __name__ == "__main__":
    run_inference_cli()
