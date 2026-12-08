import torch
import torch.nn as nn
from typing import Dict, List, Union
import numpy as np


class OceanSonificationNN(nn.Module):
    """
    Neural Sonification Model for NASA ECCO (Estimating the Circulation and Climate of the Ocean)
    Physical Oceanography Daily Mean 0.5-degree reanalysis telemetry (THETA, SALT, UVEL/VVEL).

    Inputs (6 features):
        0: temperature (-2.0 to 32.0 °C)
        1: salinity (30.0 to 38.0 PSU)
        2: currentSpeed (0.0 to 2.5 m/s)
        3: depth (-5000.0 to 0.0 m)
        4: latitude (-60.0 to 60.0 deg)
        5: vorticity (-1.0 to 1.0 index)

    Outputs (7 acoustic control parameters):
        0: carrier_freq_hz (40.0 Hz to 520.0 Hz, cold abyss to warm equatorial waters)
        1: harmonicity_ratio (0.5 to 4.0)
        2: modulation_index (0.1 to 6.0 FM brightness)
        3: surge_period_sec (2.0 to 14.0 s wave surge cycle)
        4: stereo_pan (-1.0 left to 1.0 right spatial current drift)
        5: underwater_lpf_hz (250.0 Hz to 4500.0 Hz depth damping)
        6: buoyancy_resonance (0.0 to 1.0 salinity-density resonance)
    """

    INPUT_FEATURES = [
        "temperature",
        "salinity",
        "currentSpeed",
        "depth",
        "latitude",
        "vorticity",
    ]

    OUTPUT_PARAMS = [
        "carrier_freq_hz",
        "harmonicity_ratio",
        "modulation_index",
        "surge_period_sec",
        "stereo_pan",
        "underwater_lpf_hz",
        "buoyancy_resonance",
    ]

    INPUT_MIN = torch.tensor([-2.0, 30.0, 0.0, -5000.0, -60.0, -1.0], dtype=torch.float32)
    INPUT_MAX = torch.tensor([32.0, 38.0, 2.5, 0.0, 60.0, 1.0], dtype=torch.float32)

    OUTPUT_MIN = torch.tensor([40.0, 0.5, 0.1, 2.0, -1.0, 250.0, 0.0], dtype=torch.float32)
    OUTPUT_MAX = torch.tensor([520.0, 4.0, 6.0, 14.0, 1.0, 4500.0, 1.0], dtype=torch.float32)

    def __init__(self, hidden_dim: int = 64, dropout_rate: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.register_buffer("output_min", self.OUTPUT_MIN)
        self.register_buffer("output_max", self.OUTPUT_MAX)

        self.input_proj = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        self.res_block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.res_block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 7),
            nn.Sigmoid(),  # Maps to [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = h + self.res_block1(h)
        h = h + self.res_block2(h)
        norm_out = self.output_head(h)

        physical_out = self.output_min + norm_out * (self.output_max - self.output_min)
        return physical_out

    def predict_from_dict(self, data: Dict[str, float]) -> Dict[str, float]:
        self.eval()
        with torch.no_grad():
            raw_vals = [
                float(data.get(feat) if data.get(feat) is not None else 0.0) for feat in self.INPUT_FEATURES
            ]
            raw_tensor = torch.tensor([raw_vals], dtype=torch.float32)
            norm_in = (raw_tensor - self.INPUT_MIN) / (self.INPUT_MAX - self.INPUT_MIN)
            norm_in = torch.clamp(norm_in, 0.0, 1.0)

            device = next(self.parameters()).device
            out = self.forward(norm_in.to(device)).cpu().numpy()[0]

            return {
                param_name: float(out[i])
                for i, param_name in enumerate(self.OUTPUT_PARAMS)
            }
