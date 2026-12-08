import torch
import torch.nn as nn
from typing import Dict, List
import numpy as np


class AtmosphereSonificationNN(nn.Module):
    """
    Neural Sonification Model for NASA MERRA-2 (Modern-Era Retrospective analysis for
    Research and Applications) & GPM IMERG Synoptic Atmospheric Weather Telemetry.

    Inputs (6 features):
        0: precipitationRate (0.0 to 120.0 mm/hr)
        1: windSpeed (0.0 to 50.0 m/s)
        2: barometricPressure (920.0 to 1040.0 hPa)
        3: aod550 (Aerosol Optical Depth at 550nm, 0.0 to 3.0)
        4: temperature (-40.0 to 50.0 °C)
        5: lightningDensity (0.0 to 25.0 flashes/km^2/yr)

    Outputs (7 acoustic control parameters):
        0: rain_droplet_rate_hz (0.0 to 180.0 Hz droplet triggers)
        1: wind_noise_cutoff_hz (100.0 to 3500.0 Hz atmospheric filter)
        2: thunder_probability (0.0 to 1.0 convective discharge chance)
        3: drone_pitch_hz (35.0 to 220.0 Hz barometric drone fundamental)
        4: cloud_reverb_wet (0.05 to 0.95 tropospheric diffuse reflections)
        5: atmospheric_hiss_gain (0.0 to 1.0 aerosol air friction)
        6: storm_intensity (0.0 to 1.0 composite synoptic energy index)
    """

    INPUT_FEATURES = [
        "precipitationRate",
        "windSpeed",
        "barometricPressure",
        "aod550",
        "temperature",
        "lightningDensity",
    ]

    OUTPUT_PARAMS = [
        "rain_droplet_rate_hz",
        "wind_noise_cutoff_hz",
        "thunder_probability",
        "drone_pitch_hz",
        "cloud_reverb_wet",
        "atmospheric_hiss_gain",
        "storm_intensity",
    ]

    INPUT_MIN = torch.tensor([0.0, 0.0, 920.0, 0.0, -40.0, 0.0], dtype=torch.float32)
    INPUT_MAX = torch.tensor([120.0, 50.0, 1040.0, 3.0, 50.0, 25.0], dtype=torch.float32)

    OUTPUT_MIN = torch.tensor([0.0, 100.0, 0.0, 35.0, 0.05, 0.0, 0.0], dtype=torch.float32)
    OUTPUT_MAX = torch.tensor([180.0, 3500.0, 1.0, 220.0, 0.95, 1.0, 1.0], dtype=torch.float32)

    def __init__(self, hidden_dim: int = 64, dropout_rate: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.register_buffer("output_min", self.OUTPUT_MIN)
        self.register_buffer("output_max", self.OUTPUT_MAX)

        self.input_proj = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )

        self.res_block1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.res_block2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self.output_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 7),
            nn.Sigmoid(),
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
