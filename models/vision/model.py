import torch
import torch.nn as nn
from typing import Dict, Tuple, List, Union
import numpy as np


class VisionSonificationCNN(nn.Module):
    """
    Deep Convolutional Sonification Model for NASA SVS Visual Frames & Satellite Imagery.
    Translates spatial RGB visual textures, luminance dynamics, and edge gradients
    into multi-octave musical pitches, harmonic timbre, and rhythmic pulse parameters.

    Input:
        Image Tensor of shape (batch_size, 3, H, W) normalized to [0.0, 1.0]

    Outputs:
        1. continuous_params: (batch_size, 7)
            0: dominant_pitch_hz (110.0 to 880.0 Hz)
            1: harmonic_richness (0.0 to 1.0)
            2: scan_tempo_bpm (40.0 to 180.0 BPM)
            3: warmth_filter_hz (400.0 to 4500.0 Hz)
            4: stereo_spread (-1.0 to 1.0)
            5: laser_energy (0.0 to 1.0)
            6: reverb_diffusion (0.05 to 0.95)
        2. chord_logits: (batch_size, 7)
            Classification over 7 Earth Lydian modal chords:
            [F_Lydian, G_Major, A_Minor, B_Dim, C_Major, D_Minor, E_Minor]
    """

    CHORD_CLASSES = [
        "F_Lydian",
        "G_Major",
        "A_Minor",
        "B_Dim",
        "C_Major",
        "D_Minor",
        "E_Minor",
    ]

    CONTINUOUS_PARAMS = [
        "dominant_pitch_hz",
        "harmonic_richness",
        "scan_tempo_bpm",
        "warmth_filter_hz",
        "stereo_spread",
        "laser_energy",
        "reverb_diffusion",
    ]

    OUTPUT_MIN = torch.tensor([110.0, 0.0, 40.0, 400.0, -1.0, 0.0, 0.05], dtype=torch.float32)
    OUTPUT_MAX = torch.tensor([880.0, 1.0, 180.0, 4500.0, 1.0, 1.0, 0.95], dtype=torch.float32)

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.register_buffer("output_min", self.OUTPUT_MIN)
        self.register_buffer("output_max", self.OUTPUT_MAX)

        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.1, inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True),

            nn.AdaptiveAvgPool2d((4, 4)),
        )

        flatten_dim = 128 * 4 * 4  # 2048

        self.shared_fc = nn.Sequential(
            nn.Linear(flatten_dim, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.param_head = nn.Sequential(
            nn.Linear(64, 7),
            nn.Sigmoid(),
        )

        self.chord_head = nn.Linear(64, 7)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.conv_stem(x)
        features = features.view(features.size(0), -1)
        emb = self.shared_fc(features)

        norm_params = self.param_head(emb)
        continuous_out = self.output_min + norm_params * (self.output_max - self.output_min)

        chord_logits = self.chord_head(emb)
        return continuous_out, chord_logits

    def predict_image_array(self, img_np: np.ndarray) -> Dict[str, Union[float, str]]:
        """
        Inference on an RGB numpy image array of shape (H, W, 3) in [0, 255] or [0, 1].
        """
        self.eval()
        with torch.no_grad():
            if img_np.max() > 1.0:
                img_np = img_np / 255.0

            # Convert to CHW tensor and resize/pad to at least 64x64 if needed
            tensor = torch.tensor(img_np, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            if tensor.shape[-2] != 128 or tensor.shape[-1] != 128:
                tensor = nn.functional.interpolate(tensor, size=(128, 128), mode="bilinear", align_corners=False)

            device = next(self.parameters()).device
            continuous_out, chord_logits = self.forward(tensor.to(device))

            cont = continuous_out.cpu().numpy()[0]
            chord_idx = int(torch.argmax(chord_logits[0]).cpu().item())

            result = {
                param_name: float(cont[i])
                for i, param_name in enumerate(self.CONTINUOUS_PARAMS)
            }
            result["predicted_chord"] = self.CHORD_CLASSES[chord_idx]
            result["chord_confidence"] = float(torch.softmax(chord_logits[0], dim=-1)[chord_idx].cpu().item())
            return result
