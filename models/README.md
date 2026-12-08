# 🌍 Sound of Times — Neural Sonification Machine Learning Suite
### *Translating NASA Earth Information Center (EIC) Planetary Telemetry & Optical Frames into Dynamic Multi-Dimensional Acoustic Synthesis*

---

## 🛰️ Overview & Scientific Motivation

NASA's Earth Information Center (EIC) produces world-class visual representations of Earth systems. The **Sound of Times** project pairs real-time scientific telemetry from NASA EIC satellite observation datasets with procedural audio synthesis.

This **Neural Sonification ML Suite** (`models/`) introduces deep learning models trained to learn complex non-linear mappings between planetary physical variables and high-dimensional acoustic synthesis control parameters. All models operate independently in the `models/` folder and do not modify the core retro web game, serving as an advanced AI research and offline synthesis layer.

```mermaid
flowchart TD
    subgraph EarthData["NASA Telemetry & Optical Frames"]
        GEDI["NASA GEDI L4B/L3<br/>Canopy & Biomass"]
        ECCO["NASA ECCO V4r4<br/>Ocean Hydrodynamics"]
        MERRA["NASA MERRA-2 & GPM<br/>Synoptic Weather"]
        SVS["NASA SVS Visuals<br/>Satellite Frames"]
    end

    subgraph NeuralModels["PyTorch Sonification Models"]
        M1["ForestSonificationNN<br/>(ResNet MLP)"]
        M2["OceanSonificationNN<br/>(GELU ResNet)"]
        M3["AtmosphereSonificationNN<br/>(SiLU ResNet)"]
        M4["VisionSonificationCNN<br/>(Conv Stem + Dual Head)"]
        M5["EarthSystemVAE<br/>(8D Latent Manifold)"]
    end

    subgraph DSP["Neural & Procedural DSP Engine"]
        Synth["Audio Synthesizer<br/>(FM, Additive, Noise, Filtering)"]
        WAV["16-bit 44.1kHz WAV Audio"]
    end

    GEDI --> M1
    ECCO --> M2
    MERRA --> M3
    SVS --> M4
    GEDI & ECCO & MERRA --> M5

    M1 & M2 & M3 & M4 & M5 --> Synth --> WAV
```

---

## 📦 Directory Structure

```text
models/
├── __init__.py                     # Package entry point exposing all neural architectures
├── train_all.py                    # Master orchestrator to train & export all 5 models
├── inference.py                    # Unified CLI and programmatic inference engine
├── README.md                       # Comprehensive architecture and usage guide
├── forest/                         # Biosphere / GEDI Sonification Model
│   ├── model.py                    # ForestSonificationNN architecture
│   ├── train.py                    # Synthetic dataset generation & training pipeline
│   ├── checkpoint.pt               # Trained PyTorch state dict & metadata
│   └── forest_scripted.pt          # Standalone compiled TorchScript binary
├── ocean/                          # Hydrosphere / ECCO Sonification Model
│   ├── model.py                    # OceanSonificationNN architecture
│   ├── train.py                    # ECCO physical oceanography training pipeline
│   ├── checkpoint.pt               # Trained PyTorch checkpoint
│   └── ocean_scripted.pt           # Compiled TorchScript binary
├── atmosphere/                     # Atmosphere / MERRA-2 Sonification Model
│   ├── model.py                    # AtmosphereSonificationNN architecture
│   ├── train.py                    # Meteorological dynamics training pipeline
│   ├── checkpoint.pt               # Trained PyTorch checkpoint
│   └── atmosphere_scripted.pt      # Compiled TorchScript binary
├── vision/                         # SVS Optical Visual Frame Sonification CNN
│   ├── model.py                    # VisionSonificationCNN (dual regression + chord head)
│   ├── train.py                    # Vision texture & luminance training pipeline
│   ├── checkpoint.pt               # Trained PyTorch checkpoint
│   └── vision_scripted.pt          # Compiled TorchScript binary
├── unified/                        # Unified Earth System Cross-Modal VAE
│   ├── model.py                    # EarthSystemVAE (18D input -> 8D latent -> dual decode)
│   ├── train.py                    # Multi-sphere ELBO joint training
│   ├── checkpoint.pt               # Trained PyTorch checkpoint
│   └── unified_scripted.pt         # Compiled TorchScript binary
├── dsp/                            # Procedural DSP Audio Synthesizer
│   ├── __init__.py                 # DSP export functions
│   └── synthesizer.py              # Pure Python/NumPy/SciPy 44.1kHz audio generator
└── tests/                          # Automated Unit Test Suite
    └── test_models.py              # Verification for tensor shapes, bounds & audio rendering
```

---

## 🧠 Model Architectures & Parameter Specifications

### 1. Forest Sonification Model (`models/forest/`)
- **Dataset:** NASA GEDI (Global Ecosystem Dynamics Investigation) L4B/L3 High-Resolution Laser Altimeter on the ISS (`10.5067/GEDI/GEDI04_B.002`) + MODIS NDVI (`MOD13A2`).
- **Input Tensor $(B, 6)$:**
  1. `canopyHeight`: 100th relative height percentile $rh100$ ($0.0 - 70.0\text{ m}$)
  2. `canopyCover`: Fractional ground coverage ($0.0 - 1.0$)
  3. `pai`: Plant Area Index ($0.0 - 8.0\text{ m}^2/\text{m}^2$)
  4. `fhd`: Foliage Height Diversity vertical Shannon entropy ($0.0 - 4.0$)
  5. `biomass`: Aboveground Biomass Density ($0.0 - 550.0\text{ Mg/ha}$)
  6. `ndvi`: Normalized Difference Vegetation Index ($-0.2 - 1.0$)
- **Output Control Parameters $(B, 8)$:**
  - `pitch_hz`: Continuous pitch across Earth Lydian scale ($65.4 - 1046.5\text{ Hz}$, C2 to C6)
  - `filter_cutoff_hz`: Canopy acoustic low-pass cutoff ($600 - 3200\text{ Hz}$)
  - `chorus_depth`: Stereo dispersion and phase thickness ($0.0 - 1.0$)
  - `arpeggio_rate_hz`: Multi-voice counterpoint tempo ($0.5 - 8.0\text{ Hz}$)
  - `subbass_amplitude`: Biomass root foundation drone ($0.0 - 1.0$)
  - `harmonic_overtone_mix`: Marimba/wood resonant balance ($0.0 - 1.0$)
  - `avian_activity`: Biome dawn chorus probability ($0.0 - 1.0$)
  - `canopy_wind_intensity`: Aerodynamic leaf rustle ($0.0 - 1.0$)

---

### 2. Ocean Sonification Model (`models/ocean/`)
- **Dataset:** NASA ECCO Phase II Daily Mean 0.5° Reanalysis (`10.5067/ECG5D-OTS44`) & NASA SVS 3912.
- **Input Tensor $(B, 6)$:**
  1. `temperature`: Potential Temperature `THETA` ($-2.0 - 32.0^\circ\text{C}$)
  2. `salinity`: Practical Salinity `SALT` ($30.0 - 38.0\text{ PSU}$)
  3. `currentSpeed`: Surface current speed $\sqrt{u^2 + v^2}$ ($0.0 - 2.5\text{ m/s}$)
  4. `depth`: Bathymetric depth ($-5000.0 - 0.0\text{ m}$)
  5. `latitude`: Geographic latitude ($-60.0^\circ - +60.0^\circ$)
  6. `vorticity`: Fluid shear and circulation index ($-1.0 - +1.0$)
- **Output Control Parameters $(B, 7)$:**
  - `carrier_freq_hz`: Base carrier frequency ($40.0 - 520.0\text{ Hz}$)
  - `harmonicity_ratio`: Modulator-to-carrier frequency ratio ($0.5 - 4.0$)
  - `modulation_index`: FM spectral brightness and sideband density ($0.1 - 6.0$)
  - `surge_period_sec`: Ocean swell cycle period ($2.0 - 14.0\text{ s}$)
  - `stereo_pan`: Current vector panning trajectory ($-1.0\text{ [Left]} - +1.0\text{ [Right]}$)
  - `underwater_lpf_hz`: Depth acoustic absorption filter ($250 - 4500\text{ Hz}$)
  - `buoyancy_resonance`: Density stratification resonance ($0.0 - 1.0$)

---

### 3. Atmosphere Sonification Model (`models/atmosphere/`)
- **Dataset:** NASA MERRA-2 3D Meteorological Assimilation (`10.5067/95140KBM4KUS`) & GPM IMERG Precipitation (SVS 4252).
- **Input Tensor $(B, 6)$:**
  1. `precipitationRate`: Surface precipitation ($0.0 - 120.0\text{ mm/hr}$)
  2. `windSpeed`: Surface 10m wind velocity ($0.0 - 50.0\text{ m/s}$)
  3. `barometricPressure`: Atmospheric sea-level pressure ($920.0 - 1040.0\text{ hPa}$)
  4. `aod550`: Aerosol Optical Depth at 550nm ($0.0 - 3.0$)
  5. `temperature`: Surface ambient temperature ($-40.0 - 50.0^\circ\text{C}$)
  6. `lightningDensity`: Flashes per square km per year ($0.0 - 25.0$)
- **Output Control Parameters $(B, 7)$:**
  - `rain_droplet_rate_hz`: Stochastic Poisson raindrop triggers ($0.0 - 180.0\text{ Hz}$)
  - `wind_noise_cutoff_hz`: Aerodynamic turbulence pink-noise filter ($100 - 3500\text{ Hz}$)
  - `thunder_probability`: Convective electrical discharge probability ($0.0 - 1.0$)
  - `drone_pitch_hz`: Barometric low-frequency drone fundamental ($35.0 - 220.0\text{ Hz}$)
  - `cloud_reverb_wet`: Tropospheric diffuse acoustic reflection ($0.05 - 0.95$)
  - `atmospheric_hiss_gain`: Aerosol particulate matter acoustic friction ($0.0 - 1.0$)
  - `storm_intensity`: Composite synoptic weather energy index ($0.0 - 1.0$)

---

### 4. Vision Sonification Model (`models/vision/`)
- **Dataset:** NASA SVS Earth Observation Frames (Night Lights SVS 5313, Perpetual Ocean SVS 3912, GEOS Aerosols SVS 5669, ISS Lightning SVS 5011).
- **Architecture:** Multi-scale Convolutional Neural Network with Conv Stem, LayerNorm, LeakyReLU, and Dual Prediction Heads.
- **Input:** RGB Satellite Image patch $(B, 3, 128, 128)$ normalized to $[0.0, 1.0]$.
- **Continuous Parameters Head $(B, 7)$:**
  - `dominant_pitch_hz`: Perceived luminance mapping ($110.0 - 880.0\text{ Hz}$)
  - `harmonic_richness`: Sobel spatial edge gradient complexity ($0.0 - 1.0$)
  - `scan_tempo_bpm`: Optical scanhead tempo ($40.0 - 180.0\text{ BPM}$)
  - `warmth_filter_hz`: RGB chromatic warmth low-pass cutoff ($400 - 4500\text{ Hz}$)
  - `stereo_spread`: Horizontal optical balance ($-1.0 - +1.0$)
  - `laser_energy`: Overall visual energy ($0.0 - 1.0$)
  - `reverb_diffusion`: Spatial depth reflection ($0.05 - 0.95$)
- **Modal Chord Head $(B, 7)$:**
  - Softmax classification predicting the harmonic modal chord in Earth Lydian:
    `["F_Lydian", "G_Major", "A_Minor", "B_Dim", "C_Major", "D_Minor", "E_Minor"]`

---

### 5. Unified Earth System Cross-Modal VAE (`models/unified/`)
- **Dataset:** Unified planetary state integrating GEDI, ECCO, and MERRA-2.
- **Architecture:** Variational Autoencoder with an 8-dimensional latent Earth manifold $\mathbf{z} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma}^2)$ and dual decoders:
  1. `telemetry_decoder`: Unsupervised reconstruction of all 18 planetary metrics.
  2. `sonification_decoder`: Decodes $\mathbf{z}$ directly into the master Earth symphonic parameters.
- **Latent Manifold Capabilities:**
  - Continuous spherical interpolation ($SLERP$) between arbitrary planetary ecosystems (e.g. from the Mariana Trench to the Amazon Rainforest or Arctic cyclones).

---

## 🚀 Quickstart & Inference Guide

### 1. Running Inference from the Command Line
You can run inference directly using the CLI:

```bash
# Forest sonification from sample #0 in forest-data.json and export WAV audio:
python -m models.inference --model forest --sample-idx 0 --export-wav forest_sample.wav

# Ocean sonification from sample #1 in ocean-data.json and export WAV audio:
python -m models.inference --model ocean --sample-idx 1 --export-wav ocean_sample.wav

# Atmosphere sonification from sample #3 in atmosphere-data.json:
python -m models.inference --model atmosphere --sample-idx 3 --export-wav storm_sample.wav

# Vision sonification on an image frame:
python -m models.inference --model vision --export-wav vision_sample.wav

# Master Earth symphonic sonification:
python -m models.inference --model unified --export-wav earth_symphony.wav
```

### 2. Programmatic Python API

```python
from models.forest.model import ForestSonificationNN
from models.dsp.synthesizer import synthesize_forest_audio, save_wav

# 1. Initialize or load trained model
model = ForestSonificationNN()

# 2. Feed raw telemetry dictionary
data = {
    "canopyHeight": 42.5,
    "canopyCover": 0.88,
    "pai": 5.2,
    "fhd": 3.1,
    "biomass": 340.0,
    "ndvi": 0.89
}

# 3. Predict acoustic synthesis control parameters
params = model.predict_from_dict(data)
print(params)
# Output: {'pitch_hz': 412.3, 'filter_cutoff_hz': 2536.0, 'subbass_amplitude': 0.62, ...}

# 4. Synthesize 44.1kHz audio
audio_stereo = synthesize_forest_audio(params, duration_sec=5.0)
save_wav(audio_stereo, "forest_generated.wav")
```

---

## 🧪 Testing

Run the automated test suite to verify model dimensions, output bounds, TorchScript serialization, and audio synthesis:

```bash
python -m unittest models.tests.test_models -v
```
