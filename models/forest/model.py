import torch
import torch.nn as nn
from typing import Dict, List, Union
import numpy as np


class ForestSonificationNN(nn.Module):
    """
    Neural Sonification Model for NASA GEDI (Global Ecosystem Dynamics Investigation)
    Vegetation Structure Metrics and MODIS NDVI telemetry.

    Inputs (6 features):
        0: canopyHeight (0.0 - 70.0 m)
        1: canopyCover (0.0 - 1.0 fraction)
        2: pai (Plant Area Index, 0.0 - 8.0 m^2/m^2)
        3: fhd (Foliage Height Diversity, 0.0 - 4.0 entropy)
        4: biomass (Aboveground Biomass Density, 0.0 - 550.0 Mg/ha)
        5: ndvi (Normalized Difference Vegetation Index, -0.2 - 1.0)

    Outputs (8 acoustic control parameters):
        0: pitch_hz (65.4 Hz to 1046.5 Hz, C2 to C6 Earth Lydian scale)
        1: filter_cutoff_hz (600.0 Hz to 3200.0 Hz)
        2: chorus_depth (0.0 to 1.0)
        3: arpeggio_rate_hz (0.5 Hz to 8.0 Hz)
        4: subbass_amplitude (0.0 to 1.0)
        5: harmonic_overtone_mix (0.0 to 1.0)
        6: avian_activity (0.0 to 1.0 dawn/dusk avian probability)
        7: canopy_wind_intensity (0.0 to 1.0 aerodynamic leaf rustle)
    """

    INPUT_FEATURES = [
        "canopyHeight",
        "canopyCover",
        "pai",
        "fhd",
        "biomass",
        "ndvi",
    ]

    OUTPUT_PARAMS = [
        "pitch_hz",
        "filter_cutoff_hz",
        "chorus_depth",
        "arpeggio_rate_hz",
        "subbass_amplitude",
        "harmonic_overtone_mix",
        "avian_activity",
        "canopy_wind_intensity",
    ]

    INPUT_MIN = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, -0.2], dtype=torch.float32)
    INPUT_MAX = torch.tensor([70.0, 1.0, 8.0, 4.0, 550.0, 1.0], dtype=torch.float32)

    OUTPUT_MIN = torch.tensor([65.4, 600.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    OUTPUT_MAX = torch.tensor([1046.5, 3200.0, 1.0, 8.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)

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
            nn.Linear(hidden_dim, 8),
            nn.Sigmoid(),  # Bound normalized outputs to [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch_size, 6) normalized input features in [0, 1]
        returns: (batch_size, 8) physical acoustic parameters
        """
        h = self.input_proj(x)
        h = h + self.res_block1(h)
        h = h + self.res_block2(h)
        norm_out = self.output_head(h)

        # Scale from [0, 1] to physical bounds
        physical_out = self.output_min + norm_out * (self.output_max - self.output_min)
        return physical_out

    def predict_from_dict(self, data: Dict[str, float]) -> Dict[str, float]:
        """Convenience method for single-dictionary input inference."""
        self.eval()
        with torch.no_grad():
            raw_vals = [
                float(data.get(feat) if data.get(feat) is not None else 0.0) for feat in self.INPUT_FEATURES
            ]
            raw_tensor = torch.tensor([raw_vals], dtype=torch.float32)
            # Normalize inputs
            norm_in = (raw_tensor - self.INPUT_MIN) / (self.INPUT_MAX - self.INPUT_MIN)
            norm_in = torch.clamp(norm_in, 0.0, 1.0)

            device = next(self.parameters()).device
            out = self.forward(norm_in.to(device)).cpu().numpy()[0]

            return {
                param_name: float(out[i])
                for i, param_name in enumerate(self.OUTPUT_PARAMS)
            }
