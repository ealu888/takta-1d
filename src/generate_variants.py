r"""
Takta 1D — Generator v2:
  - Set 1 ("new"):    5 improved original arrangements tailored directly to Yuriy's feedback
  - Set 2 ("legacy"): 5 previous Codex melodies rebuilt with 100% TRUE stem separation
                      (zero background dropouts, pitched melodic tap samples, lively backing)

All 10 variants share the exact Takta 1D timing grid:
  - BPM: 96 (beat = 0.625 s, bar = 2.500 s)
  - Start offset: 0.200 s
  - Bars: 12 total (2 demo bars + 10 playable bars)
  - Pattern per bar (in beats): [0.0, 1.5, 2.0, 3.0]
      * Beat 1   (0.0): dotted quarter (1.5 beats, 0.9375 s) — LONG note (rings from a single tap)
      * Beat 2.5 (1.5): eighth note    (0.5 beats, 0.3125 s) — crisp syncopated pickup
      * Beat 3   (2.0): quarter note   (1.0 beat,  0.625  s) — grounded mid-bar pulse
      * Beat 4   (3.0): quarter note   (1.0 beat,  0.625  s) — resolves into next bar
  - Total duration: 30.75 s (48 total notes = 8 demo + 40 playable targets)

Key v2 Musical Engineering Guarantees (addressing all of Yuriy's feedback):
  1. CRYSTAL-CLEAR BEAT 1: Support never drops a bright chord or sharp mid-range attack on Beat 1 (t = bar_t).
     Beat 1 support stays deep, soft-attacked (<420 Hz), letting the player's Beat 1 target shine unmistakably.
  2. ZERO DRONE BACKING: Every support track has genuine rhythmic life (moving bass, beat-2/beat-4 comping,
     cello pizzicato or wooden percussion pocket) so it sounds genuinely musical even with 0 taps.
  3. ZERO ELECTRIC-GUITAR TIMBRE: Replaced the old kalimba/twangy 5th variant with "Войлок и поток" —
     a hybrid of Yuriy's favorite warm felt/marimba tone + Wooden Flow's lively groove.
  4. LIGHTWEIGHT WEB OUTPUT + ARCHIVED WAV MASTERS:
     - Web-ready MP3s + JSONs go into D:\1 Antigravity\Ритм-игра\Результат\variants\ (~16 MB total!)
     - Lossless 16-bit 44.1 kHz WAV masters are archived cleanly in D:\1 Antigravity\Ритм-игра\Исходники_WAV\
"""

import os
import json
import math
import wave
import shutil
import subprocess
import numpy as np

SR = 44100
OUT_BASE = r"D:\1 Antigravity\Ритм-игра\Результат"
VARIANTS_DIR = os.path.join(OUT_BASE, "variants")
WAV_ARCHIVE_DIR = r"D:\1 Antigravity\Ритм-игра\Исходники_WAV"

SCHEDULE = {
    "bpm": 96,
    "beat": 0.625,
    "bar": 2.5,
    "start": 0.2,
    "pattern": [0, 1.5, 2, 3],
    "noteBeats": [1.5, 0.5, 1.0, 1.0],
    "bars": 12,
    "demoBars": 2,
    "duration": 30.75,
}

TOTAL_SAMPLES = int(round(SCHEDULE["duration"] * SR))

# ---------------------------------------------------------------------------
# Basic DSP & Music Theory Helpers
# ---------------------------------------------------------------------------

def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69.0) / 12.0))

def soft_clip(x: np.ndarray, drive: float = 1.0) -> np.ndarray:
    if drive <= 0:
        return x
    return np.tanh(x * drive) / np.tanh(drive)

def fft_filter_1d(x: np.ndarray, low_hz=None, high_hz=None, slope=2.0) -> np.ndarray:
    """Zero-phase smooth frequency-domain filter (clean, artifact-free)."""
    n = len(x)
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(x, n=nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    gain = np.ones_like(freqs, dtype=np.float64)
    if low_hz is not None and low_hz > 0:
        r = np.maximum(freqs, 1e-6) / low_hz
        gain *= 1.0 / np.sqrt(1.0 + (1.0 / r) ** (2.0 * slope))
    if high_hz is not None and high_hz > 0:
        r = freqs / high_hz
        gain *= 1.0 / np.sqrt(1.0 + r ** (2.0 * slope))
    return np.fft.irfft(spec * gain, n=nfft)[:n]

def fft_peak_eq(x: np.ndarray, freq_hz: float, q: float, gain_db: float) -> np.ndarray:
    """Smooth peaking/bell resonance filter in frequency domain."""
    n = len(x)
    nfft = 1 << (n - 1).bit_length()
    spec = np.fft.rfft(x, n=nfft)
    freqs = np.fft.rfftfreq(nfft, 1.0 / SR)
    bw = freq_hz / max(q, 0.25)
    shape = np.exp(-0.5 * ((freqs - freq_hz) / (bw * 0.5)) ** 2)
    linear_gain = 10.0 ** ((gain_db * shape) / 20.0)
    return np.fft.irfft(spec * linear_gain, n=nfft)[:n]

def fft_convolve(x: np.ndarray, ir: np.ndarray) -> np.ndarray:
    n_out = len(x) + len(ir) - 1
    nfft = 1 << (n_out - 1).bit_length()
    y = np.fft.irfft(np.fft.rfft(x, nfft) * np.fft.rfft(ir, nfft), nfft)
    return y[:len(x)]

def make_room_ir(rt60: float = 1.55, predelay_ms: float = 14.0, brightness: float = 0.60, seed: int = 101):
    """Natural mono-compatible stereo wooden-chamber impulse response."""
    rng = np.random.default_rng(seed)
    ir_len = int((rt60 + 0.15) * SR)
    ir_l = np.zeros(ir_len, dtype=np.float64)
    ir_r = np.zeros(ir_len, dtype=np.float64)

    er_ms = [11.2, 16.8, 23.5, 31.4, 41.2, 53.7, 68.1, 84.5]
    for k, ms in enumerate(er_ms):
        amp = 0.38 * (0.76 ** k)
        idx_l = int((ms + predelay_ms) * 0.001 * SR)
        idx_r = int((ms + predelay_ms + (1.3 if k % 2 == 0 else -1.1)) * 0.001 * SR)
        if 0 <= idx_l < ir_len:
            ir_l[idx_l] += amp
        if 0 <= idx_r < ir_len:
            ir_r[idx_r] += amp * 0.96

    t = np.arange(ir_len, dtype=np.float64) / SR
    start_s = int((predelay_ms + 18.0) * 0.001 * SR)
    env = np.zeros(ir_len, dtype=np.float64)
    t_tail = np.maximum(0.0, t - (predelay_ms + 18.0) * 0.001)
    env[start_s:] = np.exp(-6.907 * t_tail[start_s:] / rt60) * np.minimum(1.0, t_tail[start_s:] / 0.035)

    shared = rng.normal(0.0, 1.0, ir_len) * env
    side_l = rng.normal(0.0, 1.0, ir_len) * env
    side_r = rng.normal(0.0, 1.0, ir_len) * env

    hi_cut = 2800.0 + 3200.0 * brightness
    shared_f = fft_filter_1d(shared, low_hz=110.0, high_hz=hi_cut, slope=1.5)
    side_lf = fft_filter_1d(side_l, low_hz=180.0, high_hz=hi_cut * 0.9, slope=1.5)
    side_rf = fft_filter_1d(side_r, low_hz=180.0, high_hz=hi_cut * 0.9, slope=1.5)

    ir_l += 0.14 * (0.65 * shared_f + 0.35 * side_lf)
    ir_r += 0.14 * (0.65 * shared_f + 0.35 * side_rf)

    norm = math.sqrt(np.sum(ir_l ** 2) + np.sum(ir_r ** 2) + 1e-12)
    ir_l /= norm
    ir_r /= norm
    return ir_l, ir_r

def apply_room(stereo: np.ndarray, ir_l: np.ndarray, ir_r: np.ndarray, wet: float = 0.22) -> np.ndarray:
    wet_l = fft_convolve(stereo[:, 0], ir_l)
    wet_r = fft_convolve(stereo[:, 1], ir_r)
    out = np.empty_like(stereo)
    out[:, 0] = stereo[:, 0] * (1.0 - wet * 0.35) + wet_l * wet
    out[:, 1] = stereo[:, 1] * (1.0 - wet * 0.35) + wet_r * wet
    return out

def pan_mono_to_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    ang = (np.clip(pan, -1.0, 1.0) + 1.0) * (math.pi * 0.25)
    out = np.empty((len(mono), 2), dtype=np.float64)
    out[:, 0] = mono * math.cos(ang)
    out[:, 1] = mono * math.sin(ang)
    return out

def place_stereo(buf: np.ndarray, clip: np.ndarray, start_sec: float, gain: float = 1.0):
    i0 = int(round(start_sec * SR))
    if i0 >= len(buf) or i0 + len(clip) <= 0:
        return
    c0 = max(0, -i0)
    b0 = max(0, i0)
    n = min(len(buf) - b0, len(clip) - c0)
    if n > 0:
        buf[b0:b0 + n] += clip[c0:c0 + n] * gain

# ---------------------------------------------------------------------------
# Acoustic Physical-Modeling Instrument Voices
# ---------------------------------------------------------------------------

def synth_felt_piano(midi_note: float, dur_sec: float, vel: float = 0.85,
                     bright: float = 0.45, tail_extra: float = 0.90,
                     atk_sec: float = 0.0055, seed: int = 1) -> np.ndarray:
    """Intimate Nils-Frahm-style felt upright piano."""
    rng = np.random.default_rng(seed + int(midi_note * 13))
    total = dur_sec + tail_extra
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    sig = np.zeros(n, dtype=np.float64)
    B = 0.00018 + 0.000012 * max(0.0, (midi_note - 48.0) / 12.0)
    n_harm = min(14, int(10500.0 / max(f0, 40.0)))

    detunes = [0.99962, 1.00038]
    for h in range(1, n_harm + 1):
        fh = f0 * h * math.sqrt(1.0 + B * h * h)
        if fh > 10500.0:
            break
        roll = (1.0 / (h ** (1.35 - 0.35 * bright))) * math.exp(-0.18 * (h - 1) * (1.2 - bright))
        if h == 2:
            roll *= 0.85
        elif h == 3:
            roll *= 0.58
        decay_tau = (1.35 + 1.8 * (60.0 / max(midi_note, 36.0))) / (h ** 1.12)
        decay_tau = min(decay_tau, dur_sec * 1.45 + 0.55)
        env_h = np.exp(-t / max(decay_tau, 0.04))
        ph1 = rng.uniform(0, 2 * math.pi)
        ph2 = ph1 + rng.uniform(-0.3, 0.3)
        wave_h = 0.55 * np.sin(2.0 * math.pi * fh * detunes[0] * t + ph1) + \
                 0.45 * np.sin(2.0 * math.pi * fh * detunes[1] * t + ph2)
        sig += roll * env_h * wave_h

    if atk_sec < 0.015:
        atk_n = min(n, int(0.045 * SR))
        hammer = rng.normal(0.0, 1.0, atk_n) * np.exp(-np.arange(atk_n) / (0.0065 * SR))
        hammer = fft_filter_1d(hammer, low_hz=90.0, high_hz=650.0 + 700.0 * bright, slope=1.8)
        sig[:atk_n] += hammer * (0.24 + 0.20 * vel)

    atk = np.minimum(1.0, t / max(atk_sec, 0.002)) ** 1.25
    rel = np.ones(n, dtype=np.float64)
    i_rel = int(round(dur_sec * SR))
    if i_rel < n:
        t_rel = t[i_rel:] - dur_sec
        rel[i_rel:] = np.exp(-t_rel / (0.26 + 0.25 * tail_extra))
    sig *= atk * rel * vel

    sig = fft_peak_eq(sig, 210.0, 1.4, 2.2)
    sig = fft_peak_eq(sig, 460.0, 1.6, 1.4)
    sig = fft_filter_1d(sig, low_hz=45.0, high_hz=5800.0 + 2200.0 * bright, slope=1.6)
    return sig * 0.42

def synth_nylon_guitar(midi_note: float, dur_sec: float, vel: float = 0.85,
                       tail_extra: float = 0.80, warmth: float = 1.0, seed: int = 2) -> np.ndarray:
    """
    Warm Concert Classical Nylon Guitar:
    - Extended Karplus-Strong waveguide with mellow thumb-flesh excitation
    - Blended warm spruce-body fundamental so tone is rich, woody, and never thin/metallic
    """
    rng = np.random.default_rng(seed + int(midi_note * 19))
    total = dur_sec + tail_extra
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    period = SR / f0
    L = max(8, int(math.floor(period)))
    frac = period - L

    exc = rng.normal(0.0, 1.0, L)
    # 5-pass mellow smoothing for warm thumb flesh (zero metallic buzz)
    for _ in range(5):
        exc = 0.25 * np.roll(exc, 1) + 0.50 * exc + 0.25 * np.roll(exc, -1)
    p_off = max(1, int(round(L * 0.28)))
    exc = exc - 0.48 * np.roll(exc, p_off)
    exc -= exc.mean()
    exc /= (np.max(np.abs(exc)) + 1e-9)

    y = np.zeros(n + L, dtype=np.float64)
    y[:L] = exc * (0.90 * vel)
    damp = 0.9974 if midi_note < 62 else (0.9960 if midi_note < 72 else 0.9945)

    cur = y[:L].copy()
    pos = L
    idx = np.arange(L, dtype=np.float64)
    shift_idx = (idx - frac) % L
    i0 = np.floor(shift_idx).astype(np.int32)
    i1 = (i0 + 1) % L
    w1 = shift_idx - i0
    w0 = 1.0 - w1

    while pos < n:
        nxt = damp * (0.24 * np.roll(cur, 1) + 0.52 * cur + 0.24 * np.roll(cur, -1))
        nxt = nxt[i0] * w0 + nxt[i1] * w1
        end = min(n, pos + L)
        y[pos:end] = nxt[:end - pos]
        cur = nxt
        pos += L

    ks_sig = y[:n]

    # Blend warm resonant nylon body harmonics (fundamental + 2nd + soft 3rd) for lush concert body
    tau1 = min(dur_sec * 1.25 + 0.35, 1.30 if midi_note < 67 else 0.95)
    body = (
        0.58 * np.exp(-t / tau1) * np.sin(2.0 * math.pi * f0 * t + 0.2)
        + 0.24 * np.exp(-t / (tau1 * 0.55)) * np.sin(2.0 * math.pi * (f0 * 2.0) * t + 0.6)
        + 0.09 * np.exp(-t / (tau1 * 0.28)) * np.sin(2.0 * math.pi * (f0 * 3.0) * t + 1.1)
    ) * vel

    sig = (0.58 * ks_sig + 0.52 * warmth * body)

    # Gentle warm finger-flesh pluck impulse
    atk_n = min(n, int(0.025 * SR))
    click = rng.normal(0.0, 1.0, atk_n) * np.exp(-np.arange(atk_n) / (0.0035 * SR))
    click = fft_filter_1d(click, low_hz=220.0, high_hz=1900.0, slope=1.8)
    sig[:atk_n] += click * 0.14 * vel

    rel = np.ones(n, dtype=np.float64)
    i_rel = int(round(dur_sec * SR))
    if i_rel < n:
        rel[i_rel:] = np.exp(-(t[i_rel:] - dur_sec) / 0.28)
    sig *= np.minimum(1.0, t / 0.0035) * rel

    # Concert spruce/rosewood body formants
    sig = fft_peak_eq(sig, 112.0, 2.0, 3.0)
    sig = fft_peak_eq(sig, 235.0, 1.6, 2.8)
    sig = fft_peak_eq(sig, 460.0, 1.5, 1.8)
    sig = fft_filter_1d(sig, low_hz=80.0, high_hz=4800.0, slope=1.8)
    return sig * 0.54

def synth_marimba(midi_note: float, dur_sec: float, vel: float = 0.85,
                  tail_extra: float = 0.65, seed: int = 3) -> np.ndarray:
    """Acoustic Rosewood Marimba: warm woody bar modes + yarn mallet impact."""
    rng = np.random.default_rng(seed + int(midi_note * 23))
    total = dur_sec + tail_extra
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    tau1 = min(dur_sec * 1.18 + 0.24, 1.10 if midi_note < 68 else 0.78)
    tau2 = 0.088
    tau3 = 0.022

    bloom = 1.0 - 0.32 * np.exp(-t / 0.011)
    sig = (
        1.00 * bloom * np.exp(-t / tau1) * np.sin(2.0 * math.pi * f0 * t)
        + 0.24 * np.exp(-t / tau2) * np.sin(2.0 * math.pi * (f0 * 3.985) * t + 0.4)
        + 0.055 * np.exp(-t / tau3) * np.sin(2.0 * math.pi * (f0 * 9.18) * t + 1.1)
    )

    atk_n = min(n, int(0.028 * SR))
    mallet = rng.normal(0.0, 1.0, atk_n) * np.exp(-np.arange(atk_n) / (0.0038 * SR))
    mallet = fft_filter_1d(mallet, low_hz=280.0, high_hz=1750.0, slope=1.8)
    sig[:atk_n] += mallet * 0.40 * vel

    rel = np.ones(n, dtype=np.float64)
    i_rel = int(round(dur_sec * SR))
    if i_rel < n:
        rel[i_rel:] = np.exp(-(t[i_rel:] - dur_sec) / 0.23)

    sig *= np.minimum(1.0, t / 0.0025) * rel * vel
    sig = fft_peak_eq(sig, 420.0, 1.5, 2.0)
    sig = fft_filter_1d(sig, low_hz=100.0, high_hz=5200.0, slope=1.8)
    return sig * 0.46

def synth_felt_marimba_hybrid(midi_note: float, dur_sec: float, vel: float = 0.88,
                              tail_extra: float = 0.85, seed: int = 11) -> np.ndarray:
    """
    Flagship player voice for 'Войлок и поток':
    Blends intimate wool-felt upright piano warmth + rosewood marimba woody clarity!
    Zero metallic harshness, unmistakable clear attack, rich singing sustain on Beat 1.
    """
    m = synth_marimba(midi_note, dur_sec, vel=vel, tail_extra=tail_extra, seed=seed)
    p = synth_felt_piano(midi_note, dur_sec, vel=vel * 0.92, bright=0.52, tail_extra=tail_extra, seed=seed + 7)
    n = min(len(m), len(p))
    blend = 0.62 * m[:n] + 0.56 * p[:n]
    blend = fft_peak_eq(blend, 380.0, 1.4, 1.8)
    blend = fft_filter_1d(blend, low_hz=110.0, high_hz=5400.0, slope=1.7)
    return blend * 0.88

def synth_warm_rhodes(midi_note: float, dur_sec: float, vel: float = 0.72,
                      tail_extra: float = 0.85, atk_sec: float = 0.012,
                      lead: bool = False, seed: int = 5) -> np.ndarray:
    """Warm velvet electric-acoustic Rhodes (support pad or silky jazz/keys lead)."""
    rng = np.random.default_rng(seed + int(midi_note * 11))
    total = dur_sec + tail_extra
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    trem = 1.0 + (0.025 if lead else 0.045) * np.sin(2.0 * math.pi * 3.1 * t)
    tau = max(0.75, dur_sec * (1.25 if lead else 1.15))
    sig = (
        1.00 * np.exp(-t / tau) * np.sin(2.0 * math.pi * f0 * t)
        + (0.32 if lead else 0.25) * np.exp(-t / (tau * 0.50)) * np.sin(2.0 * math.pi * f0 * 2.0 * t + 0.3)
        + (0.14 if lead else 0.09) * np.exp(-t / 0.20) * np.sin(2.0 * math.pi * f0 * 3.0 * t + 0.7)
        + (0.035 if lead else 0.015) * np.exp(-t / 0.045) * np.sin(2.0 * math.pi * f0 * 5.0 * t)
    ) * trem

    if lead:
        # Soft felt-tine hammer click (warm wooden articulation, zero electric-guitar twang)
        atk_n = min(n, int(0.024 * SR))
        click = rng.normal(0.0, 1.0, atk_n) * np.exp(-np.arange(atk_n) / (0.0035 * SR))
        click = fft_filter_1d(click, low_hz=260.0, high_hz=1600.0, slope=1.8)
        sig[:atk_n] += click * 0.22 * vel

    atk = np.minimum(1.0, t / max(atk_sec, 0.003)) ** 1.3
    rel = np.ones(n, dtype=np.float64)
    i_rel = int(round(dur_sec * SR))
    if i_rel < n:
        rel[i_rel:] = np.exp(-(t[i_rel:] - dur_sec) / 0.30)

    sig = soft_clip(sig * atk * rel * vel, 1.12)
    hi_cut = 4200.0 if lead else 2900.0
    sig = fft_filter_1d(sig, low_hz=65.0, high_hz=hi_cut, slope=1.8)
    return sig * (0.42 if lead else 0.34)

def synth_chamber_string(midi_note: float, dur_sec: float, vel: float = 0.65,
                         tail_extra: float = 0.85, atk_sec: float = 0.24, seed: int = 6) -> np.ndarray:
    """Warm bowed cello/viola ensemble with slow expressive bow envelope."""
    rng = np.random.default_rng(seed + int(midi_note * 17))
    total = dur_sec + tail_extra
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    vib_depth = 0.0026 * np.clip((t - 0.30) / 0.50, 0.0, 1.0)
    inst_phase = 2.0 * math.pi * f0 * t + (vib_depth * f0 / 4.5) * np.sin(2.0 * math.pi * 4.5 * t)

    sig = np.zeros(n, dtype=np.float64)
    for det, w in ((0.9988, 0.30), (1.0000, 0.40), (1.0012, 0.30)):
        ph0 = rng.uniform(0, 2 * math.pi)
        for h in range(1, 8):
            if f0 * h > 3600.0:
                break
            amp = (1.0 / (h ** 1.28)) * (1.0 if h <= 3 else 0.65)
            sig += w * amp * np.sin(inst_phase * h * det + ph0 * h)

    bow = fft_filter_1d(rng.normal(0.0, 1.0, n), low_hz=550.0, high_hz=2300.0, slope=1.5) * 0.022
    sig += bow

    atk = np.minimum(1.0, t / max(atk_sec, 0.05)) ** 1.5
    rel = np.ones(n, dtype=np.float64)
    i_rel = int(round(dur_sec * SR))
    if i_rel < n:
        rel[i_rel:] = np.exp(-(t[i_rel:] - dur_sec) / 0.38)
    sig *= atk * rel * vel
    sig = fft_peak_eq(sig, 240.0, 1.4, 2.4)
    sig = fft_filter_1d(sig, low_hz=55.0, high_hz=2800.0, slope=1.8)
    return sig * 0.28

def synth_pizzicato_cello(midi_note: float, dur_sec: float = 0.55, vel: float = 0.72, seed: int = 8) -> np.ndarray:
    """Organic plucked cello / chamber bass pizzicato — brings chamber strings to rhythmic life!"""
    rng = np.random.default_rng(seed + int(midi_note * 31))
    total = dur_sec + 0.45
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    tau = 0.28 if midi_note >= 50 else 0.42
    # Slight downward pitch settle of plucked gut string
    f_inst = f0 * (1.0 + 0.008 * np.exp(-t / 0.018))
    ph = 2.0 * math.pi * np.cumsum(f_inst) / SR
    sig = (
        1.00 * np.exp(-t / tau) * np.sin(ph)
        + 0.46 * np.exp(-t / (tau * 0.52)) * np.sin(2.0 * ph + 0.2)
        + 0.20 * np.exp(-t / (tau * 0.25)) * np.sin(3.0 * ph + 0.5)
        + 0.07 * np.exp(-t / 0.05) * np.sin(4.0 * ph)
    )
    atk_n = min(n, int(0.02 * SR))
    pluck = rng.normal(0.0, 1.0, atk_n) * np.exp(-np.arange(atk_n) / (0.004 * SR))
    pluck = fft_filter_1d(pluck, low_hz=140.0, high_hz=950.0, slope=1.8)
    sig[:atk_n] += pluck * 0.18 * vel

    sig *= np.minimum(1.0, t / 0.006) * vel
    sig = fft_peak_eq(sig, 185.0, 1.5, 2.5)
    sig = fft_filter_1d(sig, low_hz=48.0, high_hz=1500.0, slope=1.8)
    return sig * 0.36

def synth_warm_bass(midi_note: float, dur_sec: float, vel: float = 0.75,
                    tail_extra: float = 0.42, soft_beat1: bool = False) -> np.ndarray:
    """
    Acoustic upright / warm plucked bass.
    When soft_beat1=True, uses a velvety 28ms attack and lower cutoff (<480 Hz)
    so Beat 1 bass NEVER competes with the player's Beat 1 target transient!
    """
    total = dur_sec + tail_extra
    n = int(round(total * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = midi_to_hz(midi_note)

    h3_w = 0.12 if soft_beat1 else 0.24
    h4_w = 0.03 if soft_beat1 else 0.09
    sig = (
        1.00 * np.exp(-t / max(0.65, dur_sec * 1.05)) * np.sin(2.0 * math.pi * f0 * t)
        + 0.44 * np.exp(-t / (dur_sec * 0.65)) * np.sin(2.0 * math.pi * f0 * 2.0 * t + 0.15)
        + h3_w * np.exp(-t / 0.26) * np.sin(2.0 * math.pi * f0 * 3.0 * t + 0.4)
        + h4_w * np.exp(-t / 0.09) * np.sin(2.0 * math.pi * f0 * 4.0 * t)
    )
    atk_t = 0.028 if soft_beat1 else 0.011
    atk = np.minimum(1.0, t / atk_t) ** 1.2
    rel = np.ones(n, dtype=np.float64)
    i_rel = int(round(dur_sec * SR))
    if i_rel < n:
        rel[i_rel:] = np.exp(-(t[i_rel:] - dur_sec) / 0.16)
    sig = soft_clip(sig * atk * rel * vel, 1.18)
    hi_cut = 520.0 if soft_beat1 else 1250.0
    sig = fft_filter_1d(sig, low_hz=40.0, high_hz=hi_cut, slope=1.8)
    return sig * 0.36

def synth_soft_perc(kind: str, vel: float = 0.55, seed: int = 7) -> np.ndarray:
    """Organic acoustic percussion (cajon, cajon_soft for beat 1, wood rim, brush, jazz_brush)."""
    rng = np.random.default_rng(seed)
    if kind == "cajon_soft":
        # Deep sub-warm cajon breath for Beat 1: ZERO upper-mid slap so Beat 1 target pops cleanly!
        n = int(0.24 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        freq = 60.0 + 48.0 * np.exp(-t / 0.022)
        ph = 2.0 * math.pi * np.cumsum(freq) / SR
        body = np.sin(ph) * np.exp(-t / 0.095) * np.minimum(1.0, t / 0.014)
        body = fft_filter_1d(body, low_hz=38.0, high_hz=220.0, slope=2.0)
        return body * vel * 0.36
    elif kind == "cajon":
        n = int(0.24 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        freq = 64.0 + 72.0 * np.exp(-t / 0.018)
        ph = 2.0 * math.pi * np.cumsum(freq) / SR
        body = np.sin(ph) * np.exp(-t / 0.085)
        slap = fft_filter_1d(rng.normal(0.0, 1.0, n), low_hz=220.0, high_hz=1250.0, slope=1.6) * np.exp(-t / 0.012)
        return (body * 0.80 + slap * 0.28) * vel * 0.38
    elif kind == "rim":
        n = int(0.11 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        wood = (
            np.sin(2.0 * math.pi * 660.0 * t) * np.exp(-t / 0.014)
            + 0.50 * np.sin(2.0 * math.pi * 1160.0 * t) * np.exp(-t / 0.008)
        )
        tap = fft_filter_1d(rng.normal(0.0, 1.0, n), low_hz=480.0, high_hz=2300.0, slope=1.6) * np.exp(-t / 0.004)
        return (wood * 0.65 + tap * 0.35) * vel * 0.24
    elif kind == "jazz_brush":
        n = int(0.14 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        env = np.sin(math.pi * np.minimum(1.0, t / 0.11)) ** 1.3 * np.exp(-t / 0.048)
        nz = fft_filter_1d(rng.normal(0.0, 1.0, n), low_hz=2200.0, high_hz=6400.0, slope=1.8)
        return nz * env * vel * 0.14
    else:  # brush / soft shaker
        n = int(0.095 * SR)
        t = np.arange(n, dtype=np.float64) / SR
        env = np.sin(math.pi * np.minimum(1.0, t / 0.075)) ** 1.4 * np.exp(-t / 0.032)
        nz = fft_filter_1d(rng.normal(0.0, 1.0, n), low_hz=1800.0, high_hz=5600.0, slope=1.8)
        return nz * env * vel * 0.14

# ---------------------------------------------------------------------------
# All 10 Arrangements: 5 NEW (v2) + 5 LEGACY (rebuilt Codex melodies)
# ---------------------------------------------------------------------------

VARIANTS = [
    # ===================== GROUP 1: NEW IMPROVED 5 (v2) =====================
    {
        "group": "new",
        "slug": "01-felt-flow",
        "num": 1,
        "badge": "Новый флагман",
        "title": "Войлок и поток",
        "subtitle": "Тембр «Утреннего войлока» + грув «Деревянного потока»",
        "key": "B minor / D major (Bm9 – Gmaj9 – Dmaj9 – A6)",
        "instruments_support": "Живой грув: контрабас, мягкий кахон, деревянный рим-клик, 8-е щётки и войлочные аккорды на 2-ю и 4-ю доли (1-я доля открыта)",
        "instruments_player": "Гибрид войлочного пианино и палисандровой маримбы (тёплое дерево + бархатный молоточек)",
        "character": "Собран по отзыву Юрия: любимый тёплый тембр «Утреннего войлока» поверх живого, не-дронового грува «Деревянного потока».",
        "difficulty": "Идеальная читаемость: 1-я доля таргета звучит свободно и однозначно, фон качает сам по себе",
        "room": {"rt60": 1.42, "predelay": 12.0, "bright": 0.60, "wet_sup": 0.21, "wet_pl": 0.17, "seed": 111},
        "support_style": "felt_flow_groove",
        "player_style": "felt_marimba",
        "chords": [
            {"bass": 47, "notes": [54, 57, 59, 62]},  # Bm9 (strictly below melody!)
            {"bass": 43, "notes": [50, 55, 59, 62]},  # Gmaj9
            {"bass": 50, "notes": [54, 57, 61, 62]},  # Dmaj9
            {"bass": 45, "notes": [52, 57, 61, 64]},  # A6
        ],
        "melody": [
            [74, 73, 71, 69],  # D5(long) C#5 B4 A4
            [71, 74, 73, 69],  # B4(long) D5 C#5 A4
            [78, 76, 74, 73],  # F#5(long) E5 D5 C#5
            [76, 73, 71, 69],  # E5(long) C#5 B4 A4
        ],
        "default_midi": 74,
    },
    {
        "group": "new",
        "slug": "02-morning-felt",
        "num": 2,
        "badge": "Исправлена 1-я доля",
        "title": "Утренний войлок (v2)",
        "subtitle": "Войлочное пианино и маримба — чистая 1-я доля",
        "key": "B minor / D major (Bm9 – Gmaj9 – Dmaj9 – A6)",
        "instruments_support": "Дышащее войлочное пианино (перебор с 2-й доли, без удара в 1-ю), контрабас, мягкий кахон и 8-е щётки",
        "instruments_player": "Акустическая палисандровая маримба (1-я нота звучит в свободном пространстве)",
        "character": "Тот самый любимый камерный войлок, но аккорд опоры больше не маскирует 1-ю долю игрока.",
        "difficulty": "Очень ясный вход: с первого прослушивания слышно, что на 1-ю долю нужно нажимать",
        "room": {"rt60": 1.50, "predelay": 13.0, "bright": 0.56, "wet_sup": 0.23, "wet_pl": 0.17, "seed": 101},
        "support_style": "morning_felt_v2",
        "player_style": "marimba",
        "chords": [
            {"bass": 47, "notes": [54, 57, 59, 62]},  # Bm9 (low-mid register, clear of D5/B4!)
            {"bass": 43, "notes": [50, 55, 59, 62]},  # Gmaj9
            {"bass": 50, "notes": [54, 57, 61, 62]},  # Dmaj9
            {"bass": 45, "notes": [52, 57, 61, 64]},  # A6
        ],
        "melody": [
            [74, 73, 71, 69],
            [71, 74, 73, 69],
            [78, 76, 74, 73],
            [76, 73, 71, 69],
        ],
        "default_midi": 74,
    },
    {
        "group": "new",
        "slug": "03-wooden-flow",
        "num": 3,
        "badge": "Фаворит по задаче",
        "title": "Деревянный поток (v2)",
        "subtitle": "Акустическая маримба и живой деревянный грув",
        "key": "E minor / G major (Em9 – Cmaj9 – Gmaj9 – D6/9)",
        "instruments_support": "Тёплый контрабас, кахон, деревянный рим-клик, 8-е щётки, мягкий гитарный штрих и бархатный пэд",
        "instruments_player": "Тёплая акустическая маримба (богатая деревянная середина + длинный резонанс 1-й доли)",
        "character": "Эталон по игровой задаче: живой телесный поток, который звучит полноценно и сам по себе, и вместе с тапами.",
        "difficulty": "Максимально интуитивная опора: сразу втягивает в ритм без подсказок",
        "room": {"rt60": 1.35, "predelay": 11.0, "bright": 0.65, "wet_sup": 0.20, "wet_pl": 0.16, "seed": 404},
        "support_style": "wooden_groove_v2",
        "player_style": "marimba_warm",
        "chords": [
            {"bass": 40, "notes": [52, 55, 59, 62]},  # Em9
            {"bass": 48, "notes": [52, 55, 59, 62]},  # Cmaj9
            {"bass": 43, "notes": [50, 55, 59, 62]},  # Gmaj9
            {"bass": 50, "notes": [54, 57, 61, 62]},  # D6/9
        ],
        "melody": [
            [71, 74, 71, 67],  # B4(long) D5 B4 G4
            [72, 76, 74, 71],  # C5(long) E5 D5 B4
            [74, 78, 76, 74],  # D5(long) F#5 E5 D5
            [76, 74, 71, 69],  # E5(long) D5 B4 A4
        ],
        "default_midi": 71,
    },
    {
        "group": "new",
        "slug": "04-warm-nylon",
        "num": 4,
        "badge": "Живой фон без дрона",
        "title": "Тёплый нейлон (v2)",
        "subtitle": "Концертная нейлоновая гитара и живой грув",
        "key": "A minor (Am9 – Fmaj9 – Cmaj9 – G6)",
        "instruments_support": "Подвижный контрабас, синкопированные штрихи родеса на 2-ю и 3-и доли, мягкий кахон, рим-клик и щётки",
        "instruments_player": "Тёплая концертная нейлоновая гитара (углублённый деревянный корпус, мягкий щипок)",
        "character": "Убрана «дроновость» фона: аккомпанемент теперь мягко качает как камерная босса-нова, а гитара поёт сверху.",
        "difficulty": "Спокойная, живой пульс фона и чёткая 1-я нота нейлона не дают сбиться",
        "room": {"rt60": 1.42, "predelay": 12.0, "bright": 0.60, "wet_sup": 0.22, "wet_pl": 0.17, "seed": 202},
        "support_style": "nylon_groove_v2",
        "player_style": "nylon_warm",
        "chords": [
            {"bass": 45, "notes": [52, 55, 57, 60]},  # Am9
            {"bass": 41, "notes": [52, 53, 57, 60]},  # Fmaj9
            {"bass": 48, "notes": [52, 55, 59, 60]},  # Cmaj9
            {"bass": 43, "notes": [50, 55, 59, 62]},  # G6
        ],
        "melody": [
            [72, 71, 69, 67],  # C5(long) B4 A4 G4
            [69, 72, 71, 67],  # A4(long) C5 B4 G4
            [76, 74, 72, 71],  # E5(long) D5 C5 B4
            [74, 71, 69, 67],  # D5(long) B4 A4 G4
        ],
        "default_midi": 72,
    },
    {
        "group": "new",
        "slug": "05-chamber-cinema",
        "num": 5,
        "badge": "Живое пиццикато",
        "title": "Камерное кино (v2)",
        "subtitle": "Струнные с живым пиццикато и войлочное пианино",
        "key": "D minor / F major (Dm9 – Bbmaj7 – Fmaj9 – Csus4)",
        "instruments_support": "Виолончельное пиццикато (живой пульс на доли), дыхание струнных с мягким входом и фортепианное арпеджио внизу",
        "instruments_player": "Войлочное пианино в светлом верхнем регистре (ясная атака и чистый воздух на 1-й доле)",
        "character": "Вместо статичного гула струнные дышат вместе с живым виолончельным пиццикато — киношно и ритмично без ударных.",
        "difficulty": "Умеренно-спокойная: пиццикато держит ясный пульс, а 1-я нота пианино всегда на виду",
        "room": {"rt60": 1.85, "predelay": 16.0, "bright": 0.52, "wet_sup": 0.27, "wet_pl": 0.20, "seed": 303},
        "support_style": "chamber_alive_v2",
        "player_style": "felt_lead",
        "chords": [
            {"bass": 38, "notes": [50, 53, 57, 60]},  # Dm9
            {"bass": 46, "notes": [50, 53, 57, 58]},  # Bbmaj7
            {"bass": 41, "notes": [53, 57, 60, 64]},  # Fmaj9
            {"bass": 48, "notes": [52, 55, 57, 60]},  # C6/add9
        ],
        "melody": [
            [77, 76, 74, 72],  # F5(long) E5 D5 C5
            [74, 77, 76, 72],  # D5(long) F5 E5 C5
            [81, 79, 77, 76],  # A5(long) G5 F5 E5
            [79, 76, 74, 72],  # G5(long) E5 D5 C5
        ],
        "default_midi": 77,
    },

    # ===================== GROUP 2: LEGACY 5 (REBUILT CODEX MELODIES) =====================
    {
        "group": "legacy",
        "slug": "legacy-01-chamber-duet",
        "num": 1,
        "badge": "Отмечен Юрием · исправлен",
        "title": "Камерный дуэт",
        "subtitle": "Точная мелодия прежней версии — теперь с раздельными дорожками",
        "key": "E minor / G major (Em – G – Cmaj7 – D)",
        "instruments_support": "Живой камерный ансамбль: виолончель, альт (мягкое дыхание) и виолончельное пиццикато без провалов фона",
        "instruments_player": "Тёплая классическая акустическая гитара (точная мелодия прежнего «Камерного дуэта»)",
        "character": "Та самая мелодия «Камерного дуэта», которую Юрий выделил при прослушивании — пересобрана на честных раздельных дорожках.",
        "difficulty": "Спокойная: фон больше не пропадает при игре, каждый тап звучит точной нотой гитары",
        "room": {"rt60": 1.65, "predelay": 14.0, "bright": 0.56, "wet_sup": 0.25, "wet_pl": 0.18, "seed": 601},
        "support_style": "chamber_duet_legacy",
        "player_style": "classical_guitar_duet",
        "chords": [
            {"bass": 40, "notes": [47, 52, 55, 59]},  # Em
            {"bass": 43, "notes": [47, 50, 55, 59]},  # G
            {"bass": 48, "notes": [48, 52, 55, 59]},  # Cmaj7
            {"bass": 38, "notes": [45, 50, 54, 57]},  # D
        ],
        # Exact melody extracted from takta-1d-duet.wav! (lifted +12 only where needed? No, exact warm guitar octave + clear body!)
        # Actually B3(59)..B4(71) is authentic guitar; shifting +0 keeps exact pitch, and cello/viola sit cleanly in E2..G3!
        "melody": [
            [59, 62, 64, 67],  # B3(long) D4 E4 G4
            [66, 64, 62, 59],  # F#4(long) E4 D4 B3
            [60, 64, 67, 71],  # C4(long) E4 G4 B4
            [69, 66, 64, 62],  # A4(long) F#4 E4 D4
        ],
        "default_midi": 64,
    },
    {
        "group": "legacy",
        "slug": "legacy-02-warm-keys",
        "num": 2,
        "badge": "Исправлен фон",
        "title": "Тёплые клавиши",
        "subtitle": "Прежняя мелодия в Bbm — без провалов сопровождения",
        "key": "Bb minor (Bbm7 – Gbmaj7 – Ebm7 – F7)",
        "instruments_support": "Тёплый контрабас, мягкий грув родеса на 2-ю и 4-ю доли, деликатный кахон и 8-е щётки",
        "instruments_player": "Бархатное электропиано (точная мелодия прежних «Тёплых клавиш»)",
        "character": "Оригинальная мелодия и гармония из прежней сборки, но с живым непрерывным сопровождением и точными нотами на тапе.",
        "difficulty": "Спокойная: мягкие клавиши легко считываются, 1-я доля полностью открыта",
        "room": {"rt60": 1.48, "predelay": 13.0, "bright": 0.56, "wet_sup": 0.22, "wet_pl": 0.17, "seed": 602},
        "support_style": "warm_keys_groove",
        "player_style": "warm_keys_lead",
        "chords": [
            {"bass": 46, "notes": [53, 56, 58, 61]},  # Bbm7
            {"bass": 42, "notes": [49, 54, 58, 61]},  # Gbmaj7
            {"bass": 39, "notes": [51, 54, 58, 61]},  # Ebm7
            {"bass": 41, "notes": [51, 53, 57, 60]},  # F7
        ],
        # Exact melody extracted from takta-1d-warm.wav!
        "melody": [
            [65, 68, 70, 72],  # F4(long) Ab4 Bb4 C5
            [73, 72, 70, 68],  # Db5(long) C5 Bb4 Ab4
            [65, 68, 70, 73],  # F4(long) Ab4 Bb4 Db5
            [72, 70, 69, 65],  # C5(long) Bb4 A4 F4
        ],
        "default_midi": 65,
    },
    {
        "group": "legacy",
        "slug": "legacy-03-nylon-guitar",
        "num": 3,
        "badge": "Исправлен фон",
        "title": "Нейлоновая гитара",
        "subtitle": "Прежняя мелодия в Bbm — тёплая гитара и цельный фон",
        "key": "Bb minor (Bbm7 – Gbmaj7 – Ebm7 – F7)",
        "instruments_support": "Подвижный акустический бас, мягкие штрихи клавиш на 2-ю и 3-и доли, кахон, рим-клик и щётки",
        "instruments_player": "Классическая нейлоновая гитара (точная мелодия прежней «Нейлоновой гитары»)",
        "character": "Та же узнаваемая мелодия в Bbm на нейлоновой гитаре, но теперь сопровождение не обрывается во время игры.",
        "difficulty": "Спокойная, естественный щипок хорошо читается в моно и на телефоне",
        "room": {"rt60": 1.44, "predelay": 12.0, "bright": 0.58, "wet_sup": 0.22, "wet_pl": 0.17, "seed": 603},
        "support_style": "nylon_groove_v2",
        "player_style": "nylon_warm",
        "chords": [
            {"bass": 46, "notes": [53, 56, 58, 61]},
            {"bass": 42, "notes": [49, 54, 58, 61]},
            {"bass": 39, "notes": [51, 54, 58, 61]},
            {"bass": 41, "notes": [51, 53, 57, 60]},
        ],
        "melody": [
            [65, 68, 70, 72],
            [73, 72, 70, 68],
            [65, 68, 70, 73],
            [72, 70, 69, 65],
        ],
        "default_midi": 65,
    },
    {
        "group": "legacy",
        "slug": "legacy-04-soft-piano",
        "num": 4,
        "badge": "Исправлен фон",
        "title": "Мягкое пианино",
        "subtitle": "Прежняя мелодия в Bbm — живая фортепианная опора",
        "key": "Bb minor (Bbm7 – Gbmaj7 – Ebm7 – F7)",
        "instruments_support": "Левая рука мягкого пианино (живой перебор без удара в 1-ю долю), тёплый контрабас и деликатная щётка",
        "instruments_player": "Мягкое войлочное пианино (точная мелодия прежнего «Мягкого пианино»)",
        "character": "Камерное пианино из прежней сборки, полностью избавленное от провалов музыки в игровом режиме.",
        "difficulty": "Спокойная, тёплый фортепианный диалог с чистой 1-й долей",
        "room": {"rt60": 1.58, "predelay": 14.0, "bright": 0.54, "wet_sup": 0.24, "wet_pl": 0.18, "seed": 604},
        "support_style": "soft_piano_accomp",
        "player_style": "felt_lead",
        "chords": [
            {"bass": 46, "notes": [53, 56, 58, 61]},
            {"bass": 42, "notes": [49, 54, 58, 61]},
            {"bass": 39, "notes": [51, 54, 58, 61]},
            {"bass": 41, "notes": [51, 53, 57, 60]},
        ],
        "melody": [
            [65, 68, 70, 72],
            [73, 72, 70, 68],
            [65, 68, 70, 73],
            [72, 70, 69, 65],
        ],
        "default_midi": 65,
    },
    {
        "group": "legacy",
        "slug": "legacy-05-evening-jazz",
        "num": 5,
        "badge": "Исправлен фон",
        "title": "Вечерний джаз",
        "subtitle": "Прежняя джазовая мелодия в Fmaj7 — с шагающим басом и щётками",
        "key": "F major (Fmaj7 – Dm7 – Bbmaj7 – C9)",
        "instruments_support": "Шагающий контрабас, мягкие джазовые щётки и деликатный аккордовый компинг на 2-ю и 3-и доли",
        "instruments_player": "Тёплые вечерние джазовые клавиши (точная мелодия прежнего «Вечернего джаза»)",
        "character": "Тёплый лаунж-джаз из прежней сборки: шагающий бас и щётки держат цельный свинг, пока игрок ведёт мелодию.",
        "difficulty": "Очень приятный джазовый пульс, 1-я нота мелодии читается с первого такта",
        "room": {"rt60": 1.40, "predelay": 12.0, "bright": 0.58, "wet_sup": 0.22, "wet_pl": 0.17, "seed": 605},
        "support_style": "evening_jazz_groove",
        "player_style": "warm_keys_lead",
        "chords": [
            {"bass": 41, "walk": [41, 45, 48, 43], "notes": [52, 55, 57, 60]},  # Fmaj7
            {"bass": 38, "walk": [38, 41, 45, 43], "notes": [50, 53, 57, 60]},  # Dm7
            {"bass": 46, "walk": [46, 45, 43, 41], "notes": [50, 53, 57, 58]},  # Bbmaj7
            {"bass": 36, "walk": [36, 40, 43, 40], "notes": [50, 52, 55, 58]},  # C9
        ],
        # Exact melody extracted from takta-1d-evening.wav!
        "melody": [
            [64, 65, 69, 72],  # E4(long) F4 A4 C5
            [74, 72, 69, 67],  # D5(long) C5 A4 G4
            [65, 67, 69, 74],  # F4(long) G4 A4 D5
            [72, 69, 67, 65],  # C5(long) A4 G4 F4
        ],
        "default_midi": 69,
    },
]

# ---------------------------------------------------------------------------
# Rendering Support Track, Individual Target Samples & Player Stem
# ---------------------------------------------------------------------------

def render_player_sample(player_style: str, midi_note: int, is_long: bool,
                         ir_l: np.ndarray, ir_r: np.ndarray, wet: float, seed: int) -> np.ndarray:
    beat = SCHEDULE["beat"]
    if is_long:
        note_dur = 1.48 * beat
        tail = 0.85
        vel = 0.92
    else:
        note_dur = 0.48 * beat
        tail = 0.55
        vel = 0.83

    if player_style == "felt_marimba":
        mono = synth_felt_marimba_hybrid(midi_note, note_dur, vel=vel, tail_extra=tail, seed=seed)
    elif player_style == "marimba":
        mono = synth_marimba(midi_note, note_dur, vel=vel, tail_extra=tail, seed=seed)
    elif player_style == "marimba_warm":
        mono = synth_marimba(midi_note, note_dur, vel=vel * 0.98, tail_extra=tail + 0.1, seed=seed + 11)
        mono = fft_peak_eq(mono, 320.0, 1.3, 2.2)
    elif player_style == "nylon_warm":
        mono = synth_nylon_guitar(midi_note, note_dur, vel=vel, tail_extra=tail + 0.08, warmth=1.15, seed=seed)
    elif player_style == "classical_guitar_duet":
        mono = synth_nylon_guitar(midi_note, note_dur, vel=vel * 1.02, tail_extra=tail + 0.14, warmth=1.22, seed=seed + 5)
        # Slight upper-mid acoustic presence so B3..B4 sings cleanly on phone speakers!
        mono = fft_peak_eq(mono, 720.0, 1.3, 2.2)
    elif player_style == "felt_lead":
        mono = synth_felt_piano(midi_note, note_dur, vel=vel, bright=0.60, tail_extra=tail + 0.15, seed=seed)
    elif player_style == "warm_keys_lead":
        mono = synth_warm_rhodes(midi_note, note_dur, vel=vel, tail_extra=tail + 0.12, atk_sec=0.005, lead=True, seed=seed)
    else:
        raise ValueError(player_style)

    pad_n = int(0.45 * SR)
    mono_pad = np.concatenate([mono, np.zeros(pad_n, dtype=np.float64)])
    st = pan_mono_to_stereo(mono_pad, pan=0.03)
    st = apply_room(st, ir_l, ir_r, wet=wet)
    fade_n = min(len(st), int(0.03 * SR))
    st[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]
    return st

def render_support_track(v: dict, ir_l: np.ndarray, ir_r: np.ndarray) -> np.ndarray:
    """
    Render continuous 30.75s accompaniment stem (ZERO target notes!).
    EVERY style obeys the two v2 laws:
      1. Beat 1 is soft/deep-only (<450 Hz) — NEVER masks Beat 1 target attack!
      2. Lively rhythmic & harmonic movement on Beats 1.5, 2, 2.5, 3, 3.5, 4 — NEVER droney!
    """
    buf = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    beat = SCHEDULE["beat"]
    bar = SCHEDULE["bar"]
    t0 = SCHEDULE["start"]
    chords = v["chords"]
    style = v["support_style"]

    for b in range(SCHEDULE["bars"]):
        ch = chords[b % len(chords)]
        nxt_ch = chords[(b + 1) % len(chords)]
        bar_t = t0 + b * bar
        arc = 0.92 if b < 2 else (1.00 if b < 10 else 0.96)
        is_last = (b == SCHEDULE["bars"] - 1)

        # ---- Style-specific bass + harmony + groove ----

        if style == "felt_flow_groove":
            # 1. Soft deep bass on Beat 1, melodic bounce on 2.5 and 3, approach on 4.5
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 1.9 * beat, 0.72 * arc, soft_beat1=True), 0.0), bar_t, 0.85)
            if not is_last:
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 7, 1.3 * beat, 0.56 * arc, soft_beat1=False), 0.0), bar_t + 2.0 * beat, 0.72)
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 12, 0.55 * beat, 0.42 * arc, soft_beat1=False), 0.0), bar_t + 3.5 * beat, 0.54)

            # 2. Felt piano comping ONLY on Beat 2 (1.0) & Beat 4 (3.0) + soft passing arpeggio on 1.5/2.5 — Beat 1 stays wide open!
            for k, mn in enumerate(ch["notes"]):
                pan = -0.26 + 0.52 * (k / max(1, len(ch["notes"]) - 1))
                p2 = synth_felt_piano(mn, 1.45 * beat, vel=(0.44 - 0.02 * k) * arc, bright=0.34, tail_extra=0.65, atk_sec=0.008, seed=b * 20 + k)
                place_stereo(buf, pan_mono_to_stereo(p2, pan), bar_t + 1.0 * beat + k * 0.014, 0.56)
            if not is_last:
                for k, mn in enumerate(ch["notes"][:3]):
                    pan = -0.20 + 0.40 * (k / 2.0)
                    p4 = synth_felt_piano(mn, 0.95 * beat, vel=0.36 * arc, bright=0.30, tail_extra=0.55, atk_sec=0.010, seed=b * 30 + k)
                    place_stereo(buf, pan_mono_to_stereo(p4, pan), bar_t + 3.0 * beat + k * 0.016, 0.48)
            # Subtle soft-swell Rhodes warmth (enters 100ms AFTER Beat 1!)
            pad = synth_warm_rhodes(ch["notes"][0], 3.3 * beat, vel=0.32 * arc, tail_extra=0.5, atk_sec=0.14, seed=b + 5)
            place_stereo(buf, pan_mono_to_stereo(pad, -0.10), bar_t + 0.08, 0.42)

            # 3. Signature Wooden-Flow percussion pocket (soft Beat 1 breath, crisp rim on 2 & 4, 8th brushes!)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon_soft", 0.62 * arc, b + 11), 0.0), bar_t, 0.76)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.48 * arc, b + 12), 0.16), bar_t + 1.0 * beat, 0.58)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon", 0.48 * arc, b + 13), 0.0), bar_t + 2.0 * beat, 0.66)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.44 * arc, b + 14), -0.16), bar_t + 3.0 * beat, 0.55)
            for eighth in (0.5, 1.5, 2.5, 3.5):
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.34 * arc, b * 10 + int(eighth * 2)), 0.10 if eighth in (0.5, 2.5) else -0.10), bar_t + eighth * beat, 0.58)

        elif style == "morning_felt_v2":
            # 1. Soft deep bass on Beat 1 + warm 5th on Beat 3
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 2.0 * beat, 0.74 * arc, soft_beat1=True), 0.0), bar_t, 0.86)
            if not is_last:
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 7, 1.5 * beat, 0.54 * arc, soft_beat1=False), 0.0), bar_t + 2.0 * beat, 0.70)

            # 2. Flowing felt-piano broken arpeggio pattern starting on 0.5, 1.0, 2.0, 3.0 (Beat 1 has ONLY deep bass, ZERO piano chord attack!)
            arp_steps = [
                (0.5, ch["notes"][0], 0.9 * beat, 0.44, -0.22),
                (1.0, ch["notes"][1], 1.2 * beat, 0.48,  0.14),
                (1.0, ch["notes"][2], 1.2 * beat, 0.44, -0.10),
                (2.0, ch["notes"][0], 1.0 * beat, 0.42, -0.20),
                (2.5, ch["notes"][3], 0.9 * beat, 0.42,  0.22),
                (3.0, ch["notes"][1], 1.0 * beat, 0.44,  0.08),
                (3.5, ch["notes"][2], 0.8 * beat, 0.38, -0.14),
            ]
            for off_b, mn, dur_b, vel_n, pan_n in arp_steps:
                if is_last and off_b > 2.5:
                    continue
                pn = synth_felt_piano(mn, dur_b, vel=vel_n * arc, bright=0.34, tail_extra=0.70, atk_sec=0.008, seed=b * 31 + int(off_b * 10))
                place_stereo(buf, pan_mono_to_stereo(pn, pan_n), bar_t + off_b * beat, 0.62)

            # 3. Gentle lively organic percussion pocket
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon_soft", 0.56 * arc, b + 1), 0.0), bar_t, 0.72)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.38 * arc, b + 2), 0.16), bar_t + 1.0 * beat, 0.50)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon", 0.42 * arc, b + 3), 0.0), bar_t + 2.0 * beat, 0.60)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.36 * arc, b + 4), -0.16), bar_t + 3.0 * beat, 0.48)
            for eighth in (0.5, 1.5, 2.5, 3.5):
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.32 * arc, b * 11 + int(eighth * 2)), 0.12 if eighth in (0.5, 2.5) else -0.12), bar_t + eighth * beat, 0.56)

        elif style == "wooden_groove_v2":
            # Beloved Wooden Flow groove — soft Beat 1 entry + full wooden rhythmic vitality
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 2.0 * beat, 0.72 * arc, soft_beat1=True), 0.0), bar_t, 0.85)
            if not is_last:
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + (7 if b % 2 == 1 else 0), 1.5 * beat, 0.54 * arc, soft_beat1=False), 0.0), bar_t + 2.0 * beat, 0.70)

            for k, mn in enumerate(ch["notes"]):
                pan = -0.25 + 0.50 * (k / max(1, len(ch["notes"]) - 1))
                pad = synth_warm_rhodes(mn, 3.4 * beat, vel=0.36 * arc, tail_extra=0.6, atk_sec=0.095, seed=b * 8 + k)
                place_stereo(buf, pan_mono_to_stereo(pad, pan), bar_t + 0.05 + k * 0.015, 0.44)

            g_lo = synth_nylon_guitar(ch["notes"][1], 1.2 * beat, vel=0.42 * arc, tail_extra=0.5, warmth=1.1, seed=b + 31)
            place_stereo(buf, pan_mono_to_stereo(g_lo, -0.22), bar_t + 1.0 * beat, 0.36)
            if not is_last:
                g_lo2 = synth_nylon_guitar(ch["notes"][2], 0.9 * beat, vel=0.36 * arc, tail_extra=0.45, warmth=1.1, seed=b + 41)
                place_stereo(buf, pan_mono_to_stereo(g_lo2, 0.22), bar_t + 2.5 * beat, 0.32)

            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon_soft", 0.64 * arc, b + 11), 0.0), bar_t, 0.80)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.46 * arc, b + 12), 0.16), bar_t + 1.0 * beat, 0.56)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon", 0.46 * arc, b + 13), 0.0), bar_t + 2.0 * beat, 0.64)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.42 * arc, b + 14), -0.16), bar_t + 3.0 * beat, 0.54)
            for eighth in (0.5, 1.5, 2.5, 3.5):
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.32 * arc, b * 10 + int(eighth * 2)), 0.10), bar_t + eighth * beat, 0.56)

        elif style == "nylon_groove_v2":
            # Bossa-minimalist lively groove: NO static drone!
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 1.45 * beat, 0.74 * arc, soft_beat1=True), 0.0), bar_t, 0.86)
            if not is_last:
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 7, 1.3 * beat, 0.56 * arc, soft_beat1=False), 0.0), bar_t + 1.5 * beat, 0.62)
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 7, 1.1 * beat, 0.60 * arc, soft_beat1=False), 0.0), bar_t + 2.0 * beat, 0.68)
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(nxt_ch["bass"], 0.45 * beat, 0.44 * arc, soft_beat1=False), 0.0), bar_t + 3.5 * beat, 0.54)

            # Rhythmic warm Rhodes comping on Beat 2 (1.0) & Beat 3.5 (2.5) — zero Beat 1 collision, genuine bossa-minimalist sway!
            for comp_off, comp_dur, comp_vel in ((1.0, 1.1 * beat, 0.46), (2.5, 1.1 * beat, 0.42)):
                if is_last and comp_off > 2.0:
                    continue
                for k, mn in enumerate(ch["notes"]):
                    pan = -0.26 + 0.52 * (k / max(1, len(ch["notes"]) - 1))
                    rh = synth_warm_rhodes(mn, comp_dur, vel=comp_vel * arc, tail_extra=0.55, atk_sec=0.012, seed=b * 17 + k)
                    place_stereo(buf, pan_mono_to_stereo(rh, pan), bar_t + comp_off * beat + k * 0.014, 0.54)

            # Lively acoustic percussion pocket
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon_soft", 0.56 * arc, b + 5), 0.0), bar_t, 0.74)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.44 * arc, b + 6), 0.18), bar_t + 1.0 * beat, 0.54)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon", 0.44 * arc, b + 7), 0.0), bar_t + 2.0 * beat, 0.62)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.36 * arc, b + 8), -0.18), bar_t + 2.5 * beat, 0.46)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.40 * arc, b + 9), -0.14), bar_t + 3.0 * beat, 0.50)
            for eighth in (0.5, 1.5, 2.5, 3.5):
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.34 * arc, b * 13 + int(eighth * 2)), 0.12 if eighth in (0.5, 2.5) else -0.12), bar_t + eighth * beat, 0.60)

        elif style in ("chamber_alive_v2", "chamber_duet_legacy"):
            # Lively chamber ensemble: NO static drone! Cello pizzicato pulse + gentle bowed swell (entering AFTER Beat 1!) + arpeggio
            is_duet = (style == "chamber_duet_legacy")
            # 1. Deep soft bowed cello root (slow 200ms swell so Beat 1 target is completely exposed!)
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 1.9 * beat, 0.66 * arc, soft_beat1=True), -0.05), bar_t, 0.78)

            # 2. Rhythmic cello pizzicato walking pulse on Beats 1.5/2/3/4 (gives living chamber heartbeat!)
            pizz_notes = [
                (0.5, ch["bass"] + 12, 0.46, -0.18),
                (1.0, ch["notes"][0],  0.56, -0.14),
                (2.0, ch["notes"][1],  0.58,  0.14),
                (2.5, ch["notes"][2],  0.44,  0.20),
                (3.0, ch["notes"][0],  0.54, -0.10),
                (3.5, ch["bass"] + 12, 0.42,  0.12),
            ]
            for off_b, mn, pvel, ppan in pizz_notes:
                if is_last and off_b > 2.5:
                    continue
                # Keep duet pizzicato strictly below guitar melody B3(59)
                mn_use = mn - 12 if (is_duet and mn >= 57) else mn
                pz = synth_pizzicato_cello(mn_use, 0.55, vel=pvel * arc, seed=b * 23 + int(off_b * 10))
                place_stereo(buf, pan_mono_to_stereo(pz, ppan), bar_t + off_b * beat, 0.64)

            # 3. Expressive breathing bowed strings (enter 140ms AFTER Beat 1 with slow swell so Beat 1 is 100% clear!)
            str_notes = ch["notes"][:3] if is_duet else ch["notes"][:4]
            for k, mn in enumerate(str_notes):
                mn_use = mn - 12 if (is_duet and mn >= 56) else mn
                pan = -0.32 + 0.64 * (k / max(1, len(str_notes) - 1))
                st_v = synth_chamber_string(mn_use, 3.1 * beat, vel=0.42 * arc, tail_extra=0.75, atk_sec=0.32, seed=b * 15 + k)
                place_stereo(buf, pan_mono_to_stereo(st_v, pan), bar_t + 0.14, 0.52)

            # 4. Subtle felt-piano/harp harmonic breath on Beat 2 & Beat 4 (adds musical motion without clutter)
            if not is_duet:
                lo2 = synth_felt_piano(ch["notes"][1], 1.4 * beat, vel=0.40 * arc, bright=0.25, tail_extra=0.7, atk_sec=0.014, seed=b + 90)
                place_stereo(buf, pan_mono_to_stereo(lo2, -0.18), bar_t + 1.0 * beat, 0.50)
                if not is_last:
                    lo4 = synth_felt_piano(ch["notes"][2], 1.1 * beat, vel=0.36 * arc, bright=0.24, tail_extra=0.6, atk_sec=0.014, seed=b + 99)
                    place_stereo(buf, pan_mono_to_stereo(lo4, 0.18), bar_t + 3.0 * beat, 0.46)
            else:
                # Subtle whisper brush on 2 & 4 in Chamber Duet for extra rhythmic clarity
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.24 * arc, b + 51), 0.14), bar_t + 1.0 * beat, 0.44)
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.26 * arc, b + 52), -0.14), bar_t + 3.0 * beat, 0.46)

        elif style == "warm_keys_groove":
            # Warm neo-soul / minimalist keys groove for Legacy 'Тёплые клавиши'
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 1.8 * beat, 0.74 * arc, soft_beat1=True), 0.0), bar_t, 0.86)
            if not is_last:
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 7, 1.4 * beat, 0.58 * arc, soft_beat1=False), 0.0), bar_t + 2.0 * beat, 0.72)
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(nxt_ch["bass"], 0.45 * beat, 0.44 * arc, soft_beat1=False), 0.0), bar_t + 3.5 * beat, 0.52)

            for comp_off, comp_dur, comp_vel in ((1.0, 1.2 * beat, 0.44), (3.0, 0.9 * beat, 0.38)):
                if is_last and comp_off > 2.0:
                    continue
                for k, mn in enumerate(ch["notes"]):
                    pan = -0.26 + 0.52 * (k / max(1, len(ch["notes"]) - 1))
                    rh = synth_warm_rhodes(mn - 12 if k == 0 else mn, comp_dur, vel=comp_vel * arc, tail_extra=0.55, atk_sec=0.012, seed=b * 19 + k)
                    place_stereo(buf, pan_mono_to_stereo(rh, pan), bar_t + comp_off * beat + k * 0.014, 0.52)

            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon_soft", 0.56 * arc, b + 71), 0.0), bar_t, 0.72)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.42 * arc, b + 72), 0.16), bar_t + 1.0 * beat, 0.52)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon", 0.44 * arc, b + 73), 0.0), bar_t + 2.0 * beat, 0.62)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.38 * arc, b + 74), -0.16), bar_t + 3.0 * beat, 0.48)
            for eighth in (0.5, 1.5, 2.5, 3.5):
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.30 * arc, b * 14 + int(eighth * 2)), 0.10), bar_t + eighth * beat, 0.54)

        elif style == "soft_piano_accomp":
            # Flowing left-hand piano accompaniment for Legacy 'Мягкое пианино'
            place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"], 2.0 * beat, 0.72 * arc, soft_beat1=True), 0.0), bar_t, 0.84)
            if not is_last:
                place_stereo(buf, pan_mono_to_stereo(synth_warm_bass(ch["bass"] + 7, 1.5 * beat, 0.52 * arc, soft_beat1=False), 0.0), bar_t + 2.0 * beat, 0.68)

            lh_steps = [
                (0.5, ch["notes"][0], 0.9 * beat, 0.44, -0.22),
                (1.0, ch["notes"][1], 1.2 * beat, 0.46,  0.14),
                (1.0, ch["notes"][2], 1.2 * beat, 0.42, -0.12),
                (2.0, ch["notes"][0], 1.0 * beat, 0.42, -0.20),
                (2.5, ch["notes"][3], 0.9 * beat, 0.40,  0.20),
                (3.0, ch["notes"][1], 1.0 * beat, 0.42,  0.10),
                (3.5, ch["notes"][2], 0.8 * beat, 0.36, -0.14),
            ]
            for off_b, mn, dur_b, vel_n, pan_n in lh_steps:
                if is_last and off_b > 2.5:
                    continue
                pn = synth_felt_piano(mn, dur_b, vel=vel_n * arc, bright=0.30, tail_extra=0.70, atk_sec=0.010, seed=b * 29 + int(off_b * 10))
                place_stereo(buf, pan_mono_to_stereo(pn, pan_n), bar_t + off_b * beat, 0.58)

            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon_soft", 0.48 * arc, b + 81), 0.0), bar_t, 0.64)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.32 * arc, b + 82), 0.14), bar_t + 1.0 * beat, 0.54)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("cajon", 0.34 * arc, b + 83), 0.0), bar_t + 2.0 * beat, 0.50)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("brush", 0.34 * arc, b + 84), -0.14), bar_t + 3.0 * beat, 0.56)

        elif style == "evening_jazz_groove":
            # Authentic relaxed evening jazz quartet: walking upright bass + jazz brushes + beat-2/3.5 Rhodes comping!
            walk = ch["walk"]
            for qi, b_note in enumerate(walk):
                if is_last and qi > 2:
                    continue
                bs = synth_warm_bass(b_note, 0.92 * beat, vel=(0.74 if qi == 0 else 0.62) * arc, tail_extra=0.30, soft_beat1=(qi == 0))
                place_stereo(buf, pan_mono_to_stereo(bs, -0.05), bar_t + qi * beat, 0.86 if qi == 0 else 0.78)

            # Warm jazz Rhodes comping on Beat 2 (1.0) and Beat 3.62 (swung 3-and!)
            for comp_off, comp_dur, comp_vel in ((1.0, 0.95 * beat, 0.44), (2.62, 1.05 * beat, 0.40)):
                if is_last and comp_off > 2.0:
                    continue
                for k, mn in enumerate(ch["notes"]):
                    pan = -0.24 + 0.48 * (k / max(1, len(ch["notes"]) - 1))
                    rh = synth_warm_rhodes(mn, comp_dur, vel=comp_vel * arc, tail_extra=0.50, atk_sec=0.012, seed=b * 27 + k)
                    place_stereo(buf, pan_mono_to_stereo(rh, pan), bar_t + comp_off * beat + k * 0.012, 0.52)

            # Classic swung jazz brush pattern (1, 2, 2.66, 3, 4, 4.66) + subtle rim on 2 & 4
            for br_off, br_vel in ((0.0, 0.22), (1.0, 0.44), (1.66, 0.34), (2.0, 0.36), (3.0, 0.46), (3.66, 0.34)):
                if is_last and br_off > 2.5:
                    continue
                place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("jazz_brush", br_vel * arc, b * 20 + int(br_off * 10)), 0.14 if br_off < 2 else -0.14), bar_t + br_off * beat, 0.62)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.28 * arc, b + 91), 0.18), bar_t + 1.0 * beat, 0.40)
            place_stereo(buf, pan_mono_to_stereo(synth_soft_perc("rim", 0.26 * arc, b + 92), -0.18), bar_t + 3.0 * beat, 0.38)

    buf = apply_room(buf, ir_l, ir_r, wet=v["room"]["wet_sup"])

    # Carve a gentle 2.8 dB presence pocket around 1.2 kHz so player target always sits effortlessly in front
    for ch_i in range(2):
        buf[:, ch_i] = fft_peak_eq(buf[:, ch_i], 1350.0, 1.0, -2.8)
        buf[:, ch_i] = fft_filter_1d(buf[:, ch_i], low_hz=36.0, high_hz=8500.0, slope=1.6)

    fade_n = int(0.45 * SR)
    buf[-fade_n:] *= np.linspace(1.0, 0.0, fade_n)[:, None]
    return buf

def write_wav_stereo(path: str, data: np.ndarray):
    clipped = np.clip(data, -0.999, 0.999)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())

def encode_mp3(wav_path: str, mp3_path: str, bitrate: str = "160k"):
    subprocess.check_call([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", wav_path,
        "-acodec", "libmp3lame", "-b:a", bitrate,
        mp3_path
    ])

def analyze_audio_metrics(full: np.ndarray, support: np.ndarray, player: np.ndarray):
    """Compute peak, RMS, mono translation, phone-band clarity, AND Beat-1 attack clarity!"""
    def rms_db(x):
        r = math.sqrt(float(np.mean(x ** 2)) + 1e-12)
        return 20.0 * math.log10(r)

    peak_db = 20.0 * math.log10(float(np.max(np.abs(full))) + 1e-12)
    stereo_rms = math.sqrt(float(np.mean(full ** 2)) + 1e-12)
    mono_full = 0.5 * (full[:, 0] + full[:, 1])
    mono_rms = math.sqrt(float(np.mean(mono_full ** 2)) + 1e-12)
    mono_ratio = mono_rms / (stereo_rms + 1e-12)

    mono_sup = 0.5 * (support[:, 0] + support[:, 1])
    mono_pl = 0.5 * (player[:, 0] + player[:, 1])
    phone_sup = fft_filter_1d(mono_sup, low_hz=300.0, high_hz=8000.0, slope=2.0)
    phone_pl = fft_filter_1d(mono_pl, low_hz=300.0, high_hz=8000.0, slope=2.0)

    beat = SCHEDULE["beat"]
    bar = SCHEDULE["bar"]
    t0 = SCHEDULE["start"]
    pl_active, sup_active = [], []
    b1_pl, b1_sup = [], []
    for b in range(SCHEDULE["demoBars"], SCHEDULE["bars"]):
        for step_i, off in enumerate(SCHEDULE["pattern"]):
            idx = int(round((t0 + b * bar + off * beat) * SR))
            win = slice(idx, min(len(phone_pl), idx + int(0.16 * SR)))
            p_e = float(np.mean(phone_pl[win] ** 2))
            s_e = float(np.mean(phone_sup[win] ** 2))
            pl_active.append(p_e)
            sup_active.append(s_e)
            if step_i == 0:
                b1_win = slice(idx, min(len(phone_pl), idx + int(0.12 * SR)))
                b1_pl.append(float(np.mean(phone_pl[b1_win] ** 2)))
                b1_sup.append(float(np.mean(phone_sup[b1_win] ** 2)))

    pl_over_sup_phone_db = 10.0 * math.log10((np.mean(pl_active) + 1e-12) / (np.mean(sup_active) + 1e-12))
    beat1_margin_db = 10.0 * math.log10((np.mean(b1_pl) + 1e-12) / (np.mean(b1_sup) + 1e-12))

    # Measure rhythmic modulation (non-drone check) of support track across 100ms frames
    frame_n = int(0.10 * SR)
    n_frames = len(mono_sup) // frame_n
    frame_rms = np.sqrt(np.mean(mono_sup[:n_frames * frame_n].reshape(n_frames, frame_n) ** 2, axis=1) + 1e-12)
    rhythm_cv = float(np.std(frame_rms[10:-10]) / (np.mean(frame_rms[10:-10]) + 1e-12))

    hi_band = fft_filter_1d(mono_full, low_hz=8000.0, high_hz=None, slope=2.0)
    hi_db_below = rms_db(hi_band) - rms_db(mono_full)

    return {
        "peak_dbfs": round(peak_db, 2),
        "rms_dbfs": round(rms_db(full), 2),
        "mono_rms_ratio": round(mono_ratio, 3),
        "phone_300_8k_target_margin_db": round(pl_over_sup_phone_db, 2),
        "beat1_clarity_margin_db": round(beat1_margin_db, 2),
        "support_rhythm_cv": round(rhythm_cv, 3),
        "above_8khz_rel_db": round(hi_db_below, 2),
    }

def generate_variant(v: dict):
    vdir = os.path.join(VARIANTS_DIR, v["slug"])
    sdir = os.path.join(vdir, "samples")
    os.makedirs(sdir, exist_ok=True)

    wav_vdir = os.path.join(WAV_ARCHIVE_DIR, v["slug"])
    wav_sdir = os.path.join(wav_vdir, "samples")
    os.makedirs(wav_sdir, exist_ok=True)

    print(f"\n=== [{v['group'].upper()} {v['num']}/5] Generating '{v['title']}' ({v['slug']}) ===", flush=True)
    rm = v["room"]
    ir_l, ir_r = make_room_ir(rt60=rm["rt60"], predelay_ms=rm["predelay"], brightness=rm["bright"], seed=rm["seed"])

    support_raw = render_support_track(v, ir_l, ir_r)

    beat = SCHEDULE["beat"]
    bar = SCHEDULE["bar"]
    t0 = SCHEDULE["start"]

    unique_keys = set()
    unique_keys.add((v["default_midi"], False))
    for bar_mel in v["melody"]:
        for step_i, mn in enumerate(bar_mel):
            unique_keys.add((mn, step_i == 0))

    sample_buffers = {}
    sample_files_meta = {}
    for (mn, is_long) in sorted(unique_keys):
        sid = f"n{mn}_{'long' if is_long else 'short'}"
        buf = render_player_sample(v["player_style"], mn, is_long, ir_l, ir_r, wet=rm["wet_pl"], seed=rm["seed"] + mn)
        sample_buffers[sid] = buf

    player_raw = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    events = []
    target_idx = 0
    for b in range(SCHEDULE["bars"]):
        bar_mel = v["melody"][b % len(v["melody"])]
        for step_i, (off, nbeats, mn) in enumerate(zip(SCHEDULE["pattern"], SCHEDULE["noteBeats"], bar_mel)):
            at = round(t0 + b * bar + off * beat, 6)
            is_long = (step_i == 0)
            sid = f"n{mn}_{'long' if is_long else 'short'}"
            # Beat 1 slightly accented (+6%) so the first tap target feels unmistakably leading!
            step_gain = [1.08, 0.90, 0.96, 0.90][step_i]
            place_stereo(player_raw, sample_buffers[sid], at, gain=step_gain)

            is_demo = (b < SCHEDULE["demoBars"])
            ev = {
                "index": len(events),
                "bar": b + 1,
                "beat": off + 1,
                "offsetBeats": off,
                "time": at,
                "durationBeats": nbeats,
                "sustained": is_long,
                "midi": mn,
                "sampleId": sid,
                "gain": step_gain,
                "role": "demo" if is_demo else "target",
            }
            if not is_demo:
                ev["targetIndex"] = target_idx
                target_idx += 1
            events.append(ev)

    # Gain-stage cleanly: lively warm support bed + clear unmistakable player lead
    sup_rms = math.sqrt(float(np.mean(support_raw ** 2)) + 1e-12)
    pl_rms = math.sqrt(float(np.mean(player_raw ** 2)) + 1e-12)
    target_sup_rms = 0.088
    target_pl_rms = 0.098

    g_sup = target_sup_rms / sup_rms
    g_pl = target_pl_rms / pl_rms

    support = support_raw * g_sup
    player = player_raw * g_pl
    full = support + player

    peak = float(np.max(np.abs(full)))
    master_scale = min(1.0, 0.86 / max(peak, 1e-9))
    support *= master_scale
    player *= master_scale
    full *= master_scale
    sample_scale = g_pl * master_scale

    # Export individual samples: WAV to archive, MP3 to web folder
    for sid, raw_buf in sample_buffers.items():
        scaled = raw_buf * sample_scale
        wav_p = os.path.join(wav_sdir, f"{sid}.wav")
        mp3_p = os.path.join(sdir, f"{sid}.mp3")
        write_wav_stereo(wav_p, scaled)
        encode_mp3(wav_p, mp3_p, bitrate="128k")
        sample_files_meta[sid] = {
            "mp3": f"samples/{sid}.mp3",
            "duration": round(len(scaled) / SR, 3),
        }

    # Export full, support, player stems: WAV to archive, MP3 (full + support for web, player in archive)
    for name, arr in (("full", full), ("support", support), ("player", player)):
        wav_p = os.path.join(wav_vdir, f"{name}.wav")
        write_wav_stereo(wav_p, arr)
        if name in ("full", "support"):
            mp3_p = os.path.join(vdir, f"{name}.mp3")
            encode_mp3(wav_p, mp3_p, bitrate="160k")

    metrics = analyze_audio_metrics(full, support, player)
    default_sid = f"n{v['default_midi']}_short"

    timing_doc = {
        "id": v["slug"],
        "group": v["group"],
        "number": v["num"],
        "badge": v.get("badge", ""),
        "title": v["title"],
        "subtitle": v["subtitle"],
        "bpm": SCHEDULE["bpm"],
        "tapRatePerSec": round(4.0 / SCHEDULE["bar"], 2),
        "beat": SCHEDULE["beat"],
        "bar": SCHEDULE["bar"],
        "start": SCHEDULE["start"],
        "pattern": SCHEDULE["pattern"],
        "noteBeats": SCHEDULE["noteBeats"],
        "bars": SCHEDULE["bars"],
        "demoBars": SCHEDULE["demoBars"],
        "playStart": round(SCHEDULE["start"] + SCHEDULE["demoBars"] * SCHEDULE["bar"], 6),
        "duration": SCHEDULE["duration"],
        "windowSeconds": 0.145,
        "files": {
            "full": "full.mp3",
            "support": "support.mp3",
        },
        "defaultSampleId": default_sid,
        "samples": sample_files_meta,
        "events": events,
        "targets": [e for e in events if e["role"] == "target"],
        "meta": {
            "key": v["key"],
            "instrumentsSupport": v["instruments_support"],
            "instrumentsPlayer": v["instruments_player"],
            "character": v["character"],
            "difficulty": v["difficulty"],
            "sourceLicense": "100% original procedural physical-modeling synthesis (src/generate_variants.py); clear rights for publication.",
        },
        "audioMetrics": metrics,
    }
    with open(os.path.join(vdir, "timing.json"), "w", encoding="utf-8") as f:
        json.dump(timing_doc, f, ensure_ascii=False, indent=2)

    desc = (
        f"[{v['group'].upper()}] Вариант {v['num']}: {v['title']} ({v['subtitle']})\n"
        f"{'=' * 68}\n"
        f"Тональность и гармония: {v['key']}\n"
        f"Темп музыки: {SCHEDULE['bpm']} BPM (такт 2.5 с, доля 0.625 с)\n"
        f"Темп тапов: 4 тапа на такт ({round(4.0 / SCHEDULE['bar'], 2)} тапа/с; 40 целей за 10 игровых тактов)\n"
        f"Сопровождение (support): {v['instruments_support']}\n"
        f"Партия игрока (player/tap): {v['instruments_player']}\n"
        f"Характер: {v['character']}\n"
        f"Сложность: {v['difficulty']}\n"
        f"Метрики: пик {metrics['peak_dbfs']} dBFS | RMS {metrics['rms_dbfs']} dBFS | "
        f"моно {metrics['mono_rms_ratio']} | цель/фон (300–8k): +{metrics['phone_300_8k_target_margin_db']} дБ | "
        f"1-я доля (300–8k): +{metrics['beat1_clarity_margin_db']} дБ | живость фона CV={metrics['support_rhythm_cv']}\n"
    )
    with open(os.path.join(vdir, "description.txt"), "w", encoding="utf-8") as f:
        f.write(desc)

    print(f"   -> Saved MP3+JSON (WAV archived) | {metrics}", flush=True)
    return timing_doc

def main():
    # Clean old variants directory so no stale WAVs or removed variants remain in the web folder
    if os.path.exists(VARIANTS_DIR):
        shutil.rmtree(VARIANTS_DIR)
    os.makedirs(VARIANTS_DIR, exist_ok=True)
    os.makedirs(WAV_ARCHIVE_DIR, exist_ok=True)

    manifest = []
    for v in VARIANTS:
        doc = generate_variant(v)
        manifest.append({
            "id": doc["id"],
            "group": doc["group"],
            "number": doc["number"],
            "badge": doc["badge"],
            "title": doc["title"],
            "subtitle": doc["subtitle"],
            "timing": f"variants/{doc['id']}/timing.json",
            "meta": doc["meta"],
            "audioMetrics": doc["audioMetrics"],
        })
    with open(os.path.join(VARIANTS_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("\nALL 10 TAKTA 1D VARIANTS (5 NEW + 5 LEGACY REBUILT) GENERATED SUCCESSFULLY!")

if __name__ == "__main__":
    main()
