import numpy as np
import scipy.io.wavfile as wavfile
from scipy.signal import butter, lfilter
from typing import Dict, Tuple, Optional


def apply_lowpass_filter(data: np.ndarray, cutoff_hz: float, sr: int = 44100, order: int = 2) -> np.ndarray:
    """Apply Butterworth low-pass filter to audio."""
    nyq = 0.5 * sr
    cutoff = max(20.0, min(cutoff_hz, nyq - 100.0))
    b, a = butter(order, cutoff / nyq, btype='low')
    if data.ndim == 1:
        return lfilter(b, a, data)
    else:
        return np.stack([lfilter(b, a, data[0]), lfilter(b, a, data[1])], axis=0)


def stereo_pan(mono_audio: np.ndarray, pan: float) -> np.ndarray:
    """
    Pan mono audio into stereo channels (-1.0 = 100% Left, 0.0 = Center, +1.0 = 100% Right)
    using constant-power panning law.
    """
    pan = np.clip(pan, -1.0, 1.0)
    angle = (pan + 1.0) * (np.pi / 4.0)  # 0 to pi/2
    left_gain = np.cos(angle)
    right_gain = np.sin(angle)
    return np.stack([mono_audio * left_gain, mono_audio * right_gain], axis=0)


def synthesize_forest_audio(
    params: Dict[str, float],
    duration_sec: float = 4.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Synthesize forest biome acoustic audio from ForestSonificationNN parameters.
    """
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    pitch_hz = params.get("pitch_hz", 261.63)
    filter_hz = params.get("filter_cutoff_hz", 1800.0)
    subbass_amp = params.get("subbass_amplitude", 0.4)
    overtone_mix = params.get("harmonic_overtone_mix", 0.3)
    avian_act = params.get("avian_activity", 0.3)
    wind_int = params.get("canopy_wind_intensity", 0.4)

    # 1. Harmonic Musical Chords (Lydian root + fifth + octave)
    tone_root = np.sin(2.0 * np.pi * pitch_hz * t)
    tone_fifth = 0.6 * np.sin(2.0 * np.pi * (pitch_hz * 1.4983) * t)
    tone_octave = overtone_mix * np.sin(2.0 * np.pi * (pitch_hz * 2.0) * t)
    musical_voice = 0.4 * (tone_root + tone_fifth + tone_octave)

    # 2. Deep Sub-bass Biomass Foundation (55 Hz drone)
    subbass = subbass_amp * 0.5 * np.sin(2.0 * np.pi * 55.0 * t)

    # 3. Canopy Wind Rustle (filtered white/pink noise modulated by slow LFO)
    noise = np.random.normal(0, 0.1, len(t))
    wind_lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * 0.25 * t)
    canopy_wind = wind_int * 0.3 * noise * wind_lfo
    canopy_wind = apply_lowpass_filter(canopy_wind, 1200.0, sr=sr)

    # 4. Avian Chirp Bursts (intermittent frequency chirps if avian_activity > 0.2)
    birds = np.zeros_like(t)
    if avian_act > 0.15:
        n_chirps = int(avian_act * 6)
        for _ in range(n_chirps):
            start_t = np.random.uniform(0.2, duration_sec - 0.5)
            chirp_dur = np.random.uniform(0.08, 0.18)
            chirp_indices = (t >= start_t) & (t < start_t + chirp_dur)
            t_chirp = t[chirp_indices] - start_t
            chirp_freq = np.linspace(2400.0, 3800.0, len(t_chirp))
            chirp_env = np.sin(np.pi * t_chirp / chirp_dur) ** 2
            birds[chirp_indices] += 0.25 * avian_act * np.sin(2.0 * np.pi * chirp_freq * t_chirp) * chirp_env

    # Mix down
    mixed = musical_voice + subbass + canopy_wind + birds
    # Apply forest canopy low-pass filter
    filtered = apply_lowpass_filter(mixed, filter_hz, sr=sr)

    # Stereo spread with slight chorus delay
    chorus_delay_samples = int(0.015 * sr)
    left_chan = filtered
    right_chan = np.roll(filtered, chorus_delay_samples)
    stereo = np.stack([left_chan, right_chan], axis=0)

    # Gentle attack / release envelope
    env = np.minimum(t / 0.1, 1.0) * np.minimum((duration_sec - t) / 0.1, 1.0)
    stereo *= env
    # Normalize peak to 0.95
    peak = np.max(np.abs(stereo)) + 1e-8
    return stereo / peak * 0.95


def synthesize_ocean_audio(
    params: Dict[str, float],
    duration_sec: float = 4.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Synthesize oceanic FM synthesis soundscape from OceanSonificationNN parameters.
    """
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    fc = params.get("carrier_freq_hz", 130.81)
    hr = params.get("harmonicity_ratio", 2.0)
    mod_index = params.get("modulation_index", 1.8)
    surge_period = params.get("surge_period_sec", 6.0)
    pan = params.get("stereo_pan", 0.0)
    lpf = params.get("underwater_lpf_hz", 1500.0)

    fm = fc * hr
    # Modulator wave
    modulator = mod_index * np.sin(2.0 * np.pi * fm * t)
    # Carrier wave with phase modulation
    carrier = np.sin(2.0 * np.pi * fc * t + modulator)

    # Add subtle sub-octave depth drone
    depth_drone = 0.4 * np.sin(2.0 * np.pi * (fc * 0.5) * t)

    # Ocean swell envelope (cyclical swell surge)
    surge_lfo = (0.5 + 0.5 * np.sin(2.0 * np.pi * (1.0 / surge_period) * t - np.pi / 2)) ** 1.5
    ocean_synth = (0.7 * carrier + depth_drone) * (0.3 + 0.7 * surge_lfo)

    # Aquatic turbulence noise
    water_noise = np.random.normal(0, 0.08, len(t)) * surge_lfo
    ocean_mix = ocean_synth + water_noise

    # Low-pass filter for underwater acoustics
    filtered = apply_lowpass_filter(ocean_mix, lpf, sr=sr)

    # Spatial panning
    stereo = stereo_pan(filtered, pan)

    env = np.minimum(t / 0.15, 1.0) * np.minimum((duration_sec - t) / 0.15, 1.0)
    stereo *= env
    peak = np.max(np.abs(stereo)) + 1e-8
    return stereo / peak * 0.95


def synthesize_atmosphere_audio(
    params: Dict[str, float],
    duration_sec: float = 4.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Synthesize atmospheric soundscape (rain droplets, barometric drone, wind, thunder)
    from AtmosphereSonificationNN parameters.
    """
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    rain_rate = params.get("rain_droplet_rate_hz", 45.0)
    wind_cutoff = params.get("wind_noise_cutoff_hz", 800.0)
    drone_pitch = params.get("drone_pitch_hz", 65.0)
    thunder_prob = params.get("thunder_probability", 0.2)
    hiss_gain = params.get("atmospheric_hiss_gain", 0.2)

    # 1. Barometric Low-Frequency Drone
    drone = 0.35 * np.sin(2.0 * np.pi * drone_pitch * t) + 0.15 * np.sin(2.0 * np.pi * (drone_pitch * 1.5) * t)

    # 2. Aerodynamic Wind Sweeps
    wind_raw = np.random.normal(0, 0.2, len(t))
    wind = apply_lowpass_filter(wind_raw, wind_cutoff, sr=sr)
    wind_lfo = 0.4 + 0.6 * np.sin(2.0 * np.pi * 0.2 * t) ** 2
    wind *= wind_lfo

    # 3. Procedural Rain Droplets
    rain = np.zeros_like(t)
    total_droplets = int(rain_rate * duration_sec)
    for _ in range(total_droplets):
        drop_time = np.random.uniform(0, duration_sec - 0.02)
        idx = int(drop_time * sr)
        drop_len = int(0.008 * sr)  # 8ms bead droplet
        if idx + drop_len < len(t):
            t_drop = np.linspace(0, 0.008, drop_len)
            drop_freq = np.random.uniform(1800, 3600)
            bead = np.sin(2.0 * np.pi * drop_freq * t_drop) * np.exp(-t_drop / 0.002)
            rain[idx:idx + drop_len] += 0.2 * bead

    # 4. Thunder Convective Rumble
    thunder = np.zeros_like(t)
    if thunder_prob > 0.35:
        th_start = 1.0
        th_dur = 2.5
        th_indices = (t >= th_start) & (t < th_start + th_dur)
        t_th = t[th_indices] - th_start
        th_env = np.exp(-t_th / 0.9) * (1.0 + 0.3 * np.random.normal(0, 1, len(t_th)))
        th_noise = np.random.normal(0, 0.4, len(t_th)) * th_env
        th_filtered = apply_lowpass_filter(th_noise, 180.0, sr=sr)
        thunder[th_indices] = th_filtered * 0.8 * thunder_prob

    # 5. Aerosol Hiss
    aerosol_hiss = hiss_gain * 0.08 * np.random.normal(0, 0.1, len(t))

    mix = drone + wind + rain + thunder + aerosol_hiss
    stereo = stereo_pan(mix, 0.0)

    # Soft stereo decorrelation
    stereo[1] = np.roll(stereo[1], int(0.005 * sr))

    env = np.minimum(t / 0.1, 1.0) * np.minimum((duration_sec - t) / 0.1, 1.0)
    stereo *= env
    peak = np.max(np.abs(stereo)) + 1e-8
    return stereo / peak * 0.95


def synthesize_vision_audio(
    params: Dict[str, float],
    duration_sec: float = 4.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Synthesize optical scan audio from VisionSonificationCNN parameters.
    """
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    pitch = params.get("dominant_pitch_hz", 440.0)
    richness = params.get("harmonic_richness", 0.5)
    tempo = params.get("scan_tempo_bpm", 90.0)
    warmth = params.get("warmth_filter_hz", 2000.0)
    pan = params.get("stereo_spread", 0.0)

    # Harmonic stack
    fundamental = np.sin(2.0 * np.pi * pitch * t)
    h2 = richness * 0.5 * np.sin(2.0 * np.pi * pitch * 2.0 * t)
    h3 = (richness ** 2) * 0.3 * np.sin(2.0 * np.pi * pitch * 3.0 * t)
    voice = 0.5 * (fundamental + h2 + h3)

    # Rhythmic laser scan pulses
    bps = tempo / 60.0
    pulse_env = (0.5 + 0.5 * np.sin(2.0 * np.pi * bps * t)) ** 4
    pulsed_voice = voice * (0.3 + 0.7 * pulse_env)

    filtered = apply_lowpass_filter(pulsed_voice, warmth, sr=sr)
    stereo = stereo_pan(filtered, pan)

    env = np.minimum(t / 0.1, 1.0) * np.minimum((duration_sec - t) / 0.1, 1.0)
    stereo *= env
    peak = np.max(np.abs(stereo)) + 1e-8
    return stereo / peak * 0.95


def synthesize_unified_earth_audio(
    params: Dict[str, float],
    duration_sec: float = 6.0,
    sr: int = 44100
) -> np.ndarray:
    """
    Synthesize complete Earth symphonic archive audio from EarthSystemVAE parameters.
    """
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    f0 = params.get("root_chord_freq_hz", 130.81)
    blend = params.get("biosphere_ocean_blend", 0.5)
    swirl_hz = params.get("atmospheric_swirl_hz", 0.25)
    warmth = params.get("golden_record_warmth", 0.7)

    # Major 9th Lydian chord stack: 1, 3, 5, 7, 9
    c_root = np.sin(2.0 * np.pi * f0 * t)
    c_third = 0.6 * np.sin(2.0 * np.pi * (f0 * 1.25) * t)
    c_fifth = 0.5 * np.sin(2.0 * np.pi * (f0 * 1.5) * t)
    c_seventh = 0.4 * np.sin(2.0 * np.pi * (f0 * 1.875) * t)
    c_ninth = 0.3 * np.sin(2.0 * np.pi * (f0 * 2.25) * t)
    chord = 0.35 * (c_root + c_third + c_fifth + c_seventh + c_ninth)

    # Biosphere stem (wood marimba + forest noise) vs Ocean stem (deep FM)
    bio_stem = 0.3 * blend * np.sin(2.0 * np.pi * (f0 * 2.0) * t)
    ocean_stem = 0.3 * (1.0 - blend) * np.sin(2.0 * np.pi * (f0 * 0.5) * t)

    mix = chord + bio_stem + ocean_stem

    # Nostalgic tape saturation / warmth
    mix = np.tanh(mix * (1.0 + warmth))

    # Atmospheric swirl panning LFO
    pan_lfo = np.sin(2.0 * np.pi * swirl_hz * t)
    # Time-varying panning
    left_gain = np.cos((pan_lfo + 1.0) * (np.pi / 4.0))
    right_gain = np.sin((pan_lfo + 1.0) * (np.pi / 4.0))
    stereo = np.stack([mix * left_gain, mix * right_gain], axis=0)

    env = np.minimum(t / 0.3, 1.0) * np.minimum((duration_sec - t) / 0.5, 1.0)
    stereo *= env
    peak = np.max(np.abs(stereo)) + 1e-8
    return stereo / peak * 0.95


def save_wav(audio_data: np.ndarray, file_path: str, sr: int = 44100):
    """
    Save 2D numpy audio array (channels, samples) to 16-bit PCM WAV.
    """
    if audio_data.ndim == 2:
        # Convert to (samples, channels)
        audio_data = audio_data.T
    int16_data = np.int16(audio_data * 32767.0)
    wavfile.write(file_path, sr, int16_data)
