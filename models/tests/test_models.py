import os
import unittest
import torch
import numpy as np

from models.forest.model import ForestSonificationNN
from models.ocean.model import OceanSonificationNN
from models.atmosphere.model import AtmosphereSonificationNN
from models.vision.model import VisionSonificationCNN
from models.unified.model import EarthSystemVAE
from models.dsp.synthesizer import (
    synthesize_forest_audio,
    synthesize_ocean_audio,
    synthesize_atmosphere_audio,
    synthesize_vision_audio,
    synthesize_unified_earth_audio,
    save_wav,
)


class TestSonificationModels(unittest.TestCase):

    def test_forest_model(self):
        model = ForestSonificationNN()
        x = torch.rand(4, 6)
        out = model(x)
        self.assertEqual(out.shape, (4, 8))
        self.assertTrue(torch.all(out >= model.OUTPUT_MIN - 1e-4))
        self.assertTrue(torch.all(out <= model.OUTPUT_MAX + 1e-4))

        # Dict prediction
        data = {"canopyHeight": 35.0, "canopyCover": 0.8, "pai": 4.5, "fhd": 2.8, "biomass": 280.0, "ndvi": 0.85}
        pred = model.predict_from_dict(data)
        self.assertEqual(len(pred), 8)
        self.assertIn("pitch_hz", pred)
        self.assertIn("filter_cutoff_hz", pred)

    def test_ocean_model(self):
        model = OceanSonificationNN()
        x = torch.rand(4, 6)
        out = model(x)
        self.assertEqual(out.shape, (4, 7))
        self.assertTrue(torch.all(out >= model.OUTPUT_MIN - 1e-4))
        self.assertTrue(torch.all(out <= model.OUTPUT_MAX + 1e-4))

        data = {"temperature": 18.5, "salinity": 35.2, "currentSpeed": 0.85, "depth": -50.0, "latitude": 34.0, "vorticity": 0.2}
        pred = model.predict_from_dict(data)
        self.assertEqual(len(pred), 7)
        self.assertIn("carrier_freq_hz", pred)
        self.assertIn("surge_period_sec", pred)

    def test_atmosphere_model(self):
        model = AtmosphereSonificationNN()
        x = torch.rand(4, 6)
        out = model(x)
        self.assertEqual(out.shape, (4, 7))
        self.assertTrue(torch.all(out >= model.OUTPUT_MIN - 1e-4))
        self.assertTrue(torch.all(out <= model.OUTPUT_MAX + 1e-4))

        data = {"precipitationRate": 15.0, "windSpeed": 12.0, "barometricPressure": 1005.0, "aod550": 0.45, "temperature": 19.0, "lightningDensity": 2.5}
        pred = model.predict_from_dict(data)
        self.assertEqual(len(pred), 7)
        self.assertIn("rain_droplet_rate_hz", pred)
        self.assertIn("wind_noise_cutoff_hz", pred)

    def test_vision_model(self):
        model = VisionSonificationCNN()
        img_tensor = torch.rand(2, 3, 128, 128)
        cont, chord_logits = model(img_tensor)
        self.assertEqual(cont.shape, (2, 7))
        self.assertEqual(chord_logits.shape, (2, 7))

        dummy_img = np.random.uniform(0, 255, size=(64, 64, 3)).astype(np.float32)
        pred = model.predict_image_array(dummy_img)
        self.assertEqual(len(pred), 9)  # 7 continuous + predicted_chord + chord_confidence
        self.assertIn("predicted_chord", pred)
        self.assertIn("dominant_pitch_hz", pred)

    def test_unified_vae(self):
        model = EarthSystemVAE()
        x = torch.rand(3, 18)
        recon, mu, logvar, sonif = model(x)
        self.assertEqual(recon.shape, (3, 18))
        self.assertEqual(mu.shape, (3, 8))
        self.assertEqual(logvar.shape, (3, 8))
        self.assertEqual(sonif.shape, (3, 8))

        z1 = torch.zeros(1, 8)
        z2 = torch.ones(1, 8)
        interp = model.interpolate_spheres(z1, z2, num_steps=5)
        self.assertEqual(len(interp), 5)
        self.assertIn("root_chord_freq_hz", interp[0])

    def test_dsp_synthesis(self):
        # Forest audio
        forest_audio = synthesize_forest_audio({"pitch_hz": 261.63, "filter_cutoff_hz": 1800.0}, duration_sec=0.5)
        self.assertEqual(forest_audio.shape[0], 2)
        self.assertFalse(np.isnan(forest_audio).any())

        # Ocean audio
        ocean_audio = synthesize_ocean_audio({"carrier_freq_hz": 130.81, "surge_period_sec": 4.0}, duration_sec=0.5)
        self.assertEqual(ocean_audio.shape[0], 2)
        self.assertFalse(np.isnan(ocean_audio).any())

        # Atmosphere audio
        atmo_audio = synthesize_atmosphere_audio({"rain_droplet_rate_hz": 30.0, "drone_pitch_hz": 65.0}, duration_sec=0.5)
        self.assertEqual(atmo_audio.shape[0], 2)
        self.assertFalse(np.isnan(atmo_audio).any())

        # Vision audio
        vis_audio = synthesize_vision_audio({"dominant_pitch_hz": 440.0, "scan_tempo_bpm": 90.0}, duration_sec=0.5)
        self.assertEqual(vis_audio.shape[0], 2)
        self.assertFalse(np.isnan(vis_audio).any())

        # Unified audio
        uni_audio = synthesize_unified_earth_audio({"root_chord_freq_hz": 130.81}, duration_sec=0.5)
        self.assertEqual(uni_audio.shape[0], 2)
        self.assertFalse(np.isnan(uni_audio).any())

        # WAV saving
        test_wav = "models/tests/test_out.wav"
        save_wav(uni_audio, test_wav)
        self.assertTrue(os.path.exists(test_wav))
        self.assertGreater(os.path.getsize(test_wav), 1000)
        os.remove(test_wav)


if __name__ == "__main__":
    unittest.main()
