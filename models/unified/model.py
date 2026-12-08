import torch
import torch.nn as nn
from typing import Dict, Tuple, List, Union
import numpy as np


class EarthSystemVAE(nn.Module):
    """
    Unified Earth System Cross-Modal Variational Autoencoder (VAE).
    Integrates the three planetary spheres (Biosphere, Hydrosphere, Atmosphere)
    into a continuous 8-dimensional latent Earth space z, and decodes both
    reconstructed telemetry and holistic orchestral Earth sonification parameters.

    Inputs (18 joint planetary features):
        0..5:   Forest/Biosphere (canopyHeight, canopyCover, pai, fhd, biomass, ndvi)
        6..11:  Ocean/Hydrosphere (temperature, salinity, currentSpeed, depth, lat, vorticity)
        12..17: Atmosphere (precipitationRate, windSpeed, pressure, aod550, temp, lightningDensity)

    Outputs:
        1. x_recon: (batch_size, 18) Reconstructed planetary telemetry
        2. mu, logvar: (batch_size, 8) Latent space distribution parameters
        3. sonification_params: (batch_size, 8) Master Earth symphonic control parameters:
            0: root_chord_freq_hz (65.4 Hz to 261.63 Hz, C2 to C4)
            1: harmony_complexity (0.0 to 1.0)
            2: biosphere_ocean_blend (0.0=Ocean dominant, 1.0=Forest dominant)
            3: atmospheric_swirl_hz (0.05 Hz to 2.0 Hz spatial panning LFO)
            4: global_resonance_gain (0.0 to 1.0)
            5: nostalgia_piano_tempo (50.0 to 110.0 BPM)
            6: golden_record_warmth (0.0 to 1.0 analogue vinyl warmth)
            7: cosmic_reverb_wet (0.1 to 0.95)
    """

    INPUT_DIM = 18
    LATENT_DIM = 8
    SONIF_DIM = 8

    SONIF_PARAMS = [
        "root_chord_freq_hz",
        "harmony_complexity",
        "biosphere_ocean_blend",
        "atmospheric_swirl_hz",
        "global_resonance_gain",
        "nostalgia_piano_tempo",
        "golden_record_warmth",
        "cosmic_reverb_wet",
    ]

    SONIF_MIN = torch.tensor([65.4, 0.0, 0.0, 0.05, 0.0, 50.0, 0.0, 0.10], dtype=torch.float32)
    SONIF_MAX = torch.tensor([261.63, 1.0, 1.0, 2.0, 1.0, 110.0, 1.0, 0.95], dtype=torch.float32)

    def __init__(self, hidden_dim: int = 128, latent_dim: int = 8):
        super().__init__()
        self.latent_dim = latent_dim
        self.register_buffer("sonif_min", self.SONIF_MIN)
        self.register_buffer("sonif_max", self.SONIF_MAX)

        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(self.INPUT_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        # Telemetry Reconstruction Decoder
        self.recon_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.INPUT_DIM),
            nn.Sigmoid(),  # Normalized reconstruction [0, 1]
        )

        # Earth Symphonic Sonification Decoder
        self.sonif_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.SONIF_DIM),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode_recon(self, z: torch.Tensor) -> torch.Tensor:
        return self.recon_decoder(z)

    def decode_sonif(self, z: torch.Tensor) -> torch.Tensor:
        norm_sonif = self.sonif_decoder(z)
        return self.sonif_min + norm_sonif * (self.sonif_max - self.sonif_min)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode_recon(z)
        sonif = self.decode_sonif(z)
        return recon_x, mu, logvar, sonif

    def interpolate_spheres(
        self,
        z_start: torch.Tensor,
        z_end: torch.Tensor,
        num_steps: int = 10
    ) -> List[Dict[str, float]]:
        """
        Smooth linear/spherical interpolation through planetary latent space.
        """
        self.eval()
        results = []
        with torch.no_grad():
            alphas = np.linspace(0.0, 1.0, num_steps)
            for alpha in alphas:
                z_interp = (1.0 - alpha) * z_start + alpha * z_end
                sonif = self.decode_sonif(z_interp).cpu().numpy()[0]
                step_dict = {
                    param_name: float(sonif[i])
                    for i, param_name in enumerate(self.SONIF_PARAMS)
                }
                step_dict["alpha"] = float(alpha)
                results.append(step_dict)
        return results
