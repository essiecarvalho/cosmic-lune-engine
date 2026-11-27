"""
cosmic_lune_engine.py -- an orchestra + choir synthesiser built from physics (only numpy + scipy).

  python cosmic_lune_engine.py            plays the little built-in sketch (your piano, with a choir instead of the violin)
  python cosmic_lune_engine.py song.mid   renders a MIDI file (any .mid; Debussy's original piano version is public domain)

Instruments for LAYERS / TRACK_TO_INSTRUMENT / play():
  piano  piano_classic  strings  flute  clarinet  oboe  horn  brass  harp  celesta  vibes  timpani
  choir_ah  choir_oh  choir_oo
"""
import sys
import os
import time
import struct
import bisect
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter, iirpeak

# ================================ SETTINGS ================================
MIDI_FILE    = None        # e.g. "clair_de_lune.mid" (a file given on the command line wins)
OUTPUT       = "cosmic_lune_orchestra.wav"   # saved next to this script
A4           = 440.0       # concert pitch in Hz
TUNING       = "equal"     # "equal" = piano tuning, "just" = pure ratios (3:2 fifths, 5:4 thirds) above TONIC
TONIC        = "Db4"       # only used when TUNING = "just"
CHOIR_VOICES = 5           # singers per choir note (more = fuller, slower)
REVERB_TAIL  = 4.0         # seconds of echo kept after the last note
SEED         = 1           # same seed = same "random" vibrato and detune on every run

# Orchestrating a PIANO midi: one row = one layer
#   (track name contains, lowest note, highest note, instrument, loudness, octave shift)
# Leave LAYERS empty to let every MIDI track keep its own instrument (orchestral MIDI files).
LAYERS = [
    ("", "A0", "C8", "piano",    1.0, 0),    # the piano plays everything
    ("", "C4", "C8", "choir_ah", 0.6, 0),    # the choir doubles everything from middle C up
    ("", "A0", "B3", "strings",  0.6, 0),    # the strings double everything below middle C
]
# Only used when LAYERS is empty: swap a track's instrument by part of its name, e.g. {"violins 1": "choir_ah"}
TRACK_TO_INSTRUMENT = {}

# Speed curve for rit. / rall. / a tempo: (seconds into the piece, speed). 1.0 = as written, 0.8 = 20% slower.
TEMPO_CURVE = []           # e.g. [(0, 1.0), (50, 1.0), (54, 0.8), (58, 1.0)]

# Loudness balance per instrument (every voice is normalised, so this is the mixing desk)
BALANCE = {"piano": 1.0, "piano_classic": 1.0, "strings": 0.6, "flute": 0.3, "clarinet": 0.22, "oboe": 0.5,
           "horn": 0.32, "brass": 0.34, "harp": 0.8, "celesta": 0.7, "vibes": 0.55, "timpani": 0.8,
           "choir_ah": 0.7, "choir_oh": 0.6, "choir_oo": 0.45}
PEDAL_INSTRUMENTS = {"piano", "piano_classic"}   # these keep ringing while the sustain pedal is down

# ================================= PITCH ==================================
SR = 44100
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:             # e.g. pasted into a notebook
    HERE = os.getcwd()
RNG = np.random.default_rng(SEED)
NOTE_INDEX = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
JUST = [1, 16/15, 9/8, 6/5, 5/4, 4/3, 45/32, 3/2, 8/5, 5/3, 9/5, 15/8]   # 5-limit ratios above the tonic

def midi_number(name):
    """'Db4' -> 61 (C4 = middle C = 60)."""
    semis, rest = NOTE_INDEX[name[0].upper()], name[1:]
    while rest and rest[0] in "#b":
        semis += 1 if rest[0] == "#" else -1
        rest = rest[1:]
    return 12 * (int(rest) + 1) + semis

def midi_hz(n):
    if TUNING == "just":
        tonic = midi_number(TONIC)
        octave, step = divmod(n - tonic, 12)
        return A4 * 2 ** ((tonic - 69) / 12) * 2 ** octave * JUST[step]
    return A4 * 2 ** ((n - 69) / 12)

def hz(x):
    """A note name ('Db4') or a frequency in Hz (277.18) -> Hz."""
    return midi_hz(midi_number(x)) if isinstance(x, str) else float(x)

# ============================== BUILDING BLOCKS ==============================
def normalize(x):
    peak = np.max(np.abs(x))
    return x / peak if peak > 1e-9 else x

def lowpass(x, cutoff, order=2):
    b, a = butter(order, min(cutoff, 0.45 * SR) / (SR / 2))
    return lfilter(b, a, x)

def gate(dur, attack, release):
    """Time axis + trapezoid envelope: rises over `attack`, holds until `dur`, falls over `release`."""
    n = int((dur + release) * SR)
    t = np.arange(n) / SR
    attack = max(min(attack, dur), 1e-3)
    return t, np.minimum(t / attack, 1.0) * np.clip((dur + release - t) / release, 0.0, 1.0)

def vib_phase(f0, t, rate=5.5, depth=0.006, delay=0.2, start=0.0):
    """Phase (in cycles) of a note whose pitch wobbles by +-depth. The phase is the running total of the
    wobbling frequency (not time x wobble, which makes the wobble grow). Vibrato blooms in after `delay`."""
    bloom = np.clip((t - delay) / 0.4, 0.0, 1.0)
    f_inst = f0 * (1.0 + depth * bloom * np.sin(2 * np.pi * rate * t + start))
    return np.cumsum(f_inst) / SR, f_inst

def saw(phase, f_inst):
    """Sawtooth with PolyBLEP smoothing at the jumps (far less aliasing than the naive version)."""
    p = phase % 1.0
    dt = np.clip(f_inst / SR, 1e-6, 0.45)
    y = 2.0 * p - 1.0
    m = p < dt
    x = p[m] / dt[m]
    y[m] -= x + x - x * x - 1.0
    m = p > 1.0 - dt
    x = (p[m] - 1.0) / dt[m]
    y[m] -= x * x + x + x + 1.0
    return y

# ================================ INSTRUMENTS ================================
# Every voice(f, dur, vel) takes a frequency (Hz), how long the key is held (s) and a velocity 0..1.

def v_piano_classic(f, dur, vel):
    """Your original piano recipe: stacked harmonics + a heavy bass floor."""
    t = np.arange(int(dur * SR)) / SR
    wave = (np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * (2 * f + 0.3) * t)
            + 0.2 * np.sin(2 * np.pi * (3 * f - 0.1) * t) + 0.6 * np.sin(2 * np.pi * 0.5 * f * t))
    return wave * np.minimum(t / 0.05, 1.0) * np.exp(-t) * np.clip((dur - t) / 0.03, 0.0, 1.0)

def v_piano(f, dur, vel):
    """Struck stiff string: partials are slightly sharp (f_n = n f0 sqrt(1 + B n^2)), upper partials die faster,
    the hammer hits 1/7 along the string (so the 7th partial is missing), harder hits sound brighter."""
    d = min(dur, 14.0)
    t = np.arange(int((d + 0.25) * SR)) / SR
    B = 1.2e-4 * (1 + (f / 700.0) ** 2)
    tau1 = np.clip(7.0 * (261.63 / f) ** 0.5, 1.5, 14.0)       # low notes ring longer
    y = np.zeros_like(t)
    for n in range(1, 17):
        fn = n * f * np.sqrt(1 + B * n * n)
        if fn > 15000:
            break
        amp = abs(np.sin(np.pi * n / 7.0)) / n ** 0.8 * (0.35 + 0.65 * vel) ** (n - 1)
        y += amp * np.exp(-t * (1 + 0.6 * (n - 1)) / tau1) * np.sin(2 * np.pi * fn * t)
    y *= np.minimum(t / 0.003, 1.0) * np.clip((d + 0.25 - t) / 0.25, 0.0, 1.0)   # damper falls when the key is released
    return normalize(y)

def v_strings(f, dur, vel):
    """Bowed string section: sawtooth (the bow's stick-slip), three slightly detuned players with their own
    vibrato, then a low-pass 'body'."""
    t, env = gate(dur, 0.12, 0.35)
    mix = np.zeros_like(t)
    for cents, rate, start in ((-5, 5.2, 0.0), (0, 5.6, 2.1), (5, 5.9, 4.2)):
        ph, fi = vib_phase(f * 2 ** (cents / 1200), t, rate, 0.006, 0.25, start)
        mix += saw(ph, fi)
    return normalize(lowpass(mix, np.clip(f * 5 * (0.6 + 0.8 * vel), 900, 3500)) * env)

def v_flute(f, dur, vel):
    """Nearly a pure tone (weak harmonics) plus breath noise."""
    t, env = gate(dur, 0.08, 0.15)
    ph, _ = vib_phase(f, t, 5.0, 0.004, 0.3)
    y = (np.sin(2 * np.pi * ph) + 0.30 * np.sin(4 * np.pi * ph) + 0.10 * np.sin(6 * np.pi * ph)
         + 0.04 * np.sin(8 * np.pi * ph) + 0.05 * lowpass(RNG.standard_normal(len(t)), 6000))
    return normalize(y * env)

def v_clarinet(f, dur, vel):
    """Closed-open pipe: only odd harmonics (1, 3, 5, ...), amplitude ~ 1/n."""
    t, env = gate(dur, 0.06, 0.12)
    ph, _ = vib_phase(f, t, 5.0, 0.002, 0.4)
    y = np.sin(2 * np.pi * ph)
    for n in range(3, 16, 2):
        if n * f < 9000:
            y += np.sin(2 * np.pi * n * ph) / n
    return normalize(y * env)

def v_oboe(f, dur, vel):
    """Double reed: every harmonic, boosted around 1.2 kHz by the reed/bell resonance (a formant)."""
    t, env = gate(dur, 0.07, 0.12)
    ph, _ = vib_phase(f, t, 5.6, 0.005, 0.25)
    y = np.sin(2 * np.pi * ph)
    for n in range(2, 25):
        fn = n * f
        if fn > 9000:
            break
        y += (1.0 / n ** 0.7) * (1.0 + 3.0 * np.exp(-((fn - 1200.0) / 450.0) ** 2)) * np.sin(2 * np.pi * n * ph)
    return normalize(y * env)

def v_brass(f, dur, vel, bright=2600.0, attack=0.07):
    """Lip buzz (sawtooth) through a bore that gets brighter as the note settles."""
    t, env = gate(dur, attack, 0.2)
    ph, fi = vib_phase(f, t, 5.0, 0.002, 0.5)
    y = saw(ph, fi)
    cutoff = bright * (0.4 + 0.6 * vel)
    swell = np.clip(t / 0.25, 0.0, 1.0)
    return normalize((lowpass(y, cutoff * 0.35) * (1 - swell) + lowpass(y, cutoff) * swell) * env)

def v_horn(f, dur, vel):
    return v_brass(f, dur, vel, bright=1400.0, attack=0.14)

def v_harp(f, dur, vel):
    """Plucked string: an ideal string plucked at fraction x0 of its length has partials ~ sin(n*pi*x0)/n;
    higher partials fade faster."""
    d = min(dur, 8.0)
    t = np.arange(int((d + 0.4) * SR)) / SR
    x0 = 0.18
    tau1 = np.clip(3.2 * (261.63 / f) ** 0.4, 0.8, 6.0)
    y = np.zeros_like(t)
    for n in range(1, 26):
        fn = n * f * np.sqrt(1 + 2e-5 * n * n)
        if fn > 12000:
            break
        y += abs(np.sin(np.pi * n * x0)) / n ** 1.2 * np.exp(-t * (1 + 0.5 * (n - 1)) / tau1) * np.sin(2 * np.pi * fn * t)
    y *= np.minimum(t / 0.002, 1.0) * np.clip((d + 0.4 - t) / 0.4, 0.0, 1.0)
    return normalize(y)

def _modes(f, dur, ratios, amps, taus, tremolo=0.0):
    d = min(dur, 10.0)
    t = np.arange(int((d + 0.5) * SR)) / SR
    y = np.zeros_like(t)
    for r, a, tau in zip(ratios, amps, taus):
        if f * r < 14000:
            y += a * np.exp(-t / tau) * np.sin(2 * np.pi * f * r * t)
    if tremolo:                                   # the vibraphone's motor fan opens and closes the resonators
        y *= 1 - tremolo * 0.5 * (1 - np.cos(2 * np.pi * 4.5 * t))
    return normalize(y * np.minimum(t / 0.003, 1.0) * np.clip((d + 0.5 - t) / 0.5, 0.0, 1.0))

def v_celesta(f, dur, vel):
    """Struck bar: free-free bar modes sit at 1 : 2.76 : 5.40 : 8.93 times the fundamental (not harmonic)."""
    return _modes(f, dur, (1, 2.757, 5.404, 8.933), (1.0, 0.2 * vel, 0.08 * vel, 0.03 * vel), (1.6, 0.5, 0.25, 0.12))

def v_vibes(f, dur, vel):
    """Tuned bar (modes 1 : 3.99 : 10) with the motor tremolo."""
    return _modes(f, dur, (1, 3.99, 10.0), (1.0, 0.25 * vel, 0.06), (3.5, 1.2, 0.4), tremolo=0.35)

def v_timpani(f, dur, vel):
    """Membrane modes are not harmonic: 1 : 1.5 : 1.99 : 2.44 : 2.92; the pitch dips as the head relaxes."""
    d = min(dur, 3.0)
    t = np.arange(int((d + 0.4) * SR)) / SR
    ph = np.cumsum(f * (1 + 0.05 * np.exp(-t / 0.06))) / SR
    y = np.zeros_like(t)
    for r, a, tau in ((1.0, 1.0, 1.4), (1.5, 0.6, 0.9), (1.99, 0.4, 0.6), (2.44, 0.25, 0.45), (2.92, 0.15, 0.35)):
        y += a * np.exp(-t / tau) * np.sin(2 * np.pi * r * ph)
    return normalize(y * np.minimum(t / 0.004, 1.0) * np.clip((d + 0.4 - t) / 0.4, 0.0, 1.0))

# Vowels as vocal-tract resonances: (formant centre Hz, level dB, bandwidth Hz). Rounded textbook values.
VOWELS = {
    ("ah", "f"): [(800, 0, 80), (1150, -6, 90), (2900, -32, 120), (3900, -20, 130)],
    ("oh", "f"): [(450, 0, 40), (800, -11, 80), (2830, -22, 100), (3800, -22, 120)],
    ("oo", "f"): [(325, 0, 50), (700, -16, 60), (2700, -35, 170), (3800, -40, 180)],
    ("ah", "m"): [(650, 0, 80), (1080, -6, 90), (2650, -7, 120), (2900, -8, 130)],
    ("oh", "m"): [(400, 0, 40), (800, -10, 80), (2600, -12, 100), (2800, -12, 120)],
    ("oo", "m"): [(350, 0, 40), (600, -20, 60), (2700, -17, 100), (2900, -14, 120)],
}

def v_choir(f, dur, vel, vowel="ah"):
    """Source-filter model of singing: glottal buzz (a sawtooth) -> vocal-tract resonances (formants).
    Several singers, each a little out of tune, with their own vibrato and entry time."""
    t, env = gate(dur, 0.22, 0.45)
    n = len(t)
    voices = np.zeros(n)
    for _ in range(CHOIR_VOICES):
        ph, fi = vib_phase(f * 2 ** (RNG.normal(0, 7) / 1200), t, RNG.uniform(4.8, 6.0),
                           RNG.uniform(0.004, 0.008), 0.3, RNG.uniform(0, 6.28))
        s = saw(ph, fi)
        lag = int(RNG.uniform(0, 0.05) * SR)                     # singers never enter at exactly the same instant
        voices[lag:] += s[:n - lag]
    source = lowpass(voices, 900, order=1) + 0.03 * np.sqrt(CHOIR_VOICES) * RNG.standard_normal(n)   # + breath
    y = np.zeros(n)
    for fc, db, bw in VOWELS[(vowel, "f" if f >= 190 else "m")]:
        b, a = iirpeak(fc, fc / bw, fs=SR)
        y += 10 ** (db / 20) * lfilter(b, a, source)
    return normalize(y * env)

VOICES = {
    "piano": v_piano, "piano_classic": v_piano_classic, "strings": v_strings, "flute": v_flute,
    "clarinet": v_clarinet, "oboe": v_oboe, "horn": v_horn, "brass": v_brass, "harp": v_harp,
    "celesta": v_celesta, "vibes": v_vibes, "timpani": v_timpani,
    "choir_ah": lambda f, d, v: v_choir(f, d, v, "ah"),
    "choir_oh": lambda f, d, v: v_choir(f, d, v, "oh"),
    "choir_oo": lambda f, d, v: v_choir(f, d, v, "oo"),
}

def gm_instrument(p):
    """General MIDI program number -> one of our instruments."""
    if p <= 7: return "piano"
    if p in (8, 9, 10, 14, 15): return "celesta"
    if p in (11, 12, 13): return "vibes"
    if 24 <= p <= 31 or p in (45, 46): return "harp"
    if p == 47: return "timpani"
    if p in (52, 54): return "choir_ah"
    if p == 53: return "choir_oo"
    if 32 <= p <= 51: return "strings"
    if p == 60: return "horn"
    if 55 <= p <= 63: return "brass"
    if p in (68, 69): return "oboe"
    if 64 <= p <= 71: return "clarinet"
    if 72 <= p <= 79: return "flute"
    return "piano"

# =============================== THE SCORE ===============================
NOTES = []    # (instrument, Hz, start s, length s, velocity 0..1, loudness)

def play(inst, pitch, start, dur, vel=0.8, gain=1.0):
    """pitch = a note name ('Db4') or a frequency in Hz."""
    NOTES.append((inst, hz(pitch), float(start), float(dur), float(vel), float(gain)))

def sketch():
    """Full-length programmatic transcription of Debussy's Clair de Lune (72 measures)."""
    NOTES.clear()

    # Measure clock helper: 1 measure = ~4.6 seconds in 9/8 time
    def bar(m_num, beat=1.0):
        # Applies extra rubato time to expressive sections
        rubato = 0.0
        if m_num >= 15: rubato += 2.0    # Tempo rubato (m. 15-26)
        if m_num >= 27: rubato += 4.0    # Un poco mosso (m. 27-42)
        if m_num >= 54: rubato += 6.0    # Morendo / Finale (m. 54-72)
        
        sec_per_measure = 4.6
        return (m_num - 1) * sec_per_measure + ((beat - 1.0) / 9.0 * sec_per_measure) + rubato

    # --- SECTION A: Andante très expressif (mm. 1-14) ---
    # mm. 1-4: Opening Motif
    play("flute", "F5", bar(1, 4), 3.0, vel=0.75, gain=0.9)
    play("oboe", "F5", bar(1, 4), 3.0, vel=0.70, gain=0.85)
    play("strings", "F4", bar(1, 4), 3.0, vel=0.50, gain=0.6)

    play("flute", "Eb5", bar(2, 4), 3.0, vel=0.70, gain=0.9)
    play("clarinet", "Eb5", bar(2, 4), 3.0, vel=0.65, gain=0.8)

    play("flute", "Db5", bar(3, 4), 3.5, vel=0.75, gain=0.9)
    play("strings", "Db4", bar(3, 4), 3.5, vel=0.55, gain=0.6)

    play("flute", "F5", bar(4, 4), 3.0, vel=0.80, gain=0.9)
    play("oboe", "F5", bar(4, 4), 3.0, vel=0.75, gain=0.85)

    # mm. 5-9: Deepening harmony
    play("horn", "Db3", bar(5, 1), 8.0, vel=0.60, gain=0.7)
    play("clarinet", "F3", bar(5, 1), 8.0, vel=0.55, gain=0.7)
    play("choir_ah", "F4", bar(5, 4), 7.0, vel=0.65, gain=0.85)
    play("choir_ah", "Db4", bar(5, 4), 7.0, vel=0.60, gain=0.8)

    play("flute", "Eb5", bar(7, 4), 3.0, vel=0.70, gain=0.9)
    play("flute", "Db5", bar(8, 4), 3.5, vel=0.75, gain=0.9)
    play("clarinet", "C5", bar(9, 1), 3.5, vel=0.65, gain=0.8)
    play("clarinet", "Bb4", bar(9, 5), 3.5, vel=0.65, gain=0.8)

    # mm. 10-14: Bass pedal & Harp entry
    play("strings", "Ab2", bar(10, 1), 18.0, vel=0.60, gain=0.8)
    play("strings", "F2", bar(10, 1), 18.0, vel=0.60, gain=0.8)
    play("timpani", "Db2", bar(10, 1), 10.0, vel=0.50, gain=0.9)
    
    # Harp arpeggios across mm. 10-14
    harp_m10 = ["Db3", "F3", "Ab3", "Db4", "F4", "Ab4", "Db5"]
    for m_idx in range(10, 15):
        for b_idx, note in enumerate(harp_m10):
            play("harp", note, bar(m_idx, 1 + b_idx), 4.0, vel=0.65, gain=0.8)

    # --- SECTION B: Tempo Rubato (mm. 15-26) ---
    vln_duplets = ["F5", "Eb5", "Db5", "C5", "Bb4", "Ab4", "Gb4", "F4"]
    for m_idx in range(15, 19):
        for step, pitch in enumerate(vln_duplets):
            play("strings", pitch, bar(m_idx, 1 + step * 1.1), 1.2, vel=0.65, gain=0.7)
            play("clarinet", pitch, bar(m_idx, 1 + step * 1.1), 1.0, vel=0.60, gain=0.65)

    # mm. 19-26: Crescendo swell into choir & horns
    for m_idx in range(19, 27):
        play("horn", "F3", bar(m_idx, 1), 4.5, vel=0.70, gain=0.75)
        play("horn", "Db4", bar(m_idx, 1), 4.5, vel=0.70, gain=0.75)
        play("brass", "Ab3", bar(m_idx, 4), 4.0, vel=0.65, gain=0.70)
        play("choir_ah", "Db4", bar(m_idx, 1), 4.5, vel=0.75, gain=0.8)
        play("choir_ah", "F4", bar(m_idx, 1), 4.5, vel=0.75, gain=0.8)

    # --- SECTION C: Un poco mosso / Full Orchestra Peak (mm. 27-42) ---
    harp_pattern = ["Db3", "Ab3", "Db4", "F4", "Ab4", "Db5", "F5", "Ab5"]
    for m_idx in range(27, 33):
        for b_idx, note in enumerate(harp_pattern):
            play("harp", note, bar(m_idx, 1 + (b_idx % 9)), 3.0, vel=0.65, gain=0.8)

    # mm. 33-42: Full Tutti Swell
    for m_idx in range(33, 43):
        tutti_notes = ["Db2", "Db3", "F3", "Ab3", "Db4", "F4", "Ab4", "Db5", "F5"]
        for p in tutti_notes:
            if p in ["Db2", "Db3"]:
                play("strings", p, bar(m_idx, 1), 4.5, vel=0.85, gain=0.85)
                play("brass", p, bar(m_idx, 1), 4.5, vel=0.75, gain=0.75)
            else:
                play("flute", p, bar(m_idx, 1), 4.5, vel=0.80, gain=0.85)
                play("oboe", p, bar(m_idx, 1), 4.5, vel=0.80, gain=0.80)
                play("choir_ah", p, bar(m_idx, 1), 4.5, vel=0.85, gain=0.90)

        play("celesta", "Db6", bar(m_idx, 2), 3.0, vel=0.8, gain=0.85)
        play("celesta", "F6", bar(m_idx, 5), 3.0, vel=0.8, gain=0.85)
        play("vibes", "Ab5", bar(m_idx, 3), 3.5, vel=0.75, gain=0.75)

    # --- SECTION D: Calmato (mm. 43-53) ---
    for m_idx in range(43, 54):
        play("horn", "F4", bar(m_idx, 1), 4.0, vel=0.65, gain=0.8)
        play("horn", "Db4", bar(m_idx, 5), 4.0, vel=0.65, gain=0.8)
        play("flute", "Db5", bar(m_idx, 3), 3.0, vel=0.60, gain=0.75)
        play("oboe", "Ab4", bar(m_idx, 7), 3.0, vel=0.60, gain=0.75)

        play("strings", "Db3", bar(m_idx, 1), 4.6, vel=0.45, gain=0.6)
        play("strings", "Ab3", bar(m_idx, 1), 4.6, vel=0.45, gain=0.6)

        for step in range(3):
            play("harp", "Db4", bar(m_idx, 1 + step * 3), 2.0, vel=0.50, gain=0.7)
            play("harp", "F4", bar(m_idx, 2 + step * 3), 2.0, vel=0.45, gain=0.7)
            play("harp", "Ab4", bar(m_idx, 3 + step * 3), 2.0, vel=0.45, gain=0.7)

    # --- SECTION E: Morendo / Finale (mm. 54-72) ---
    for m_idx in range(54, 62):
        play("flute", "Db5", bar(m_idx, 1), 4.5, vel=0.55, gain=0.75)
        play("clarinet", "F3", bar(m_idx, 3), 4.5, vel=0.50, gain=0.70)
        play("horn", "Db4", bar(m_idx, 5), 4.5, vel=0.50, gain=0.70)
        play("choir_oo", "Db4", bar(m_idx, 1), 4.5, vel=0.50, gain=0.75)
        play("choir_oo", "F4", bar(m_idx, 1), 4.5, vel=0.50, gain=0.75)

    # Final resolving hold (mm. 62-72)
    final_chord = ["Db2", "Db3", "Ab3", "Db4", "F4", "Ab4", "Db5"]
    for note in final_chord:
        if note in ["Db2", "Db3"]:
            play("strings", note, bar(62, 1), 45.0, vel=0.35, gain=0.7)
        elif note in ["Ab3", "Db4"]:
            play("horn", note, bar(62, 1), 40.0, vel=0.30, gain=0.65)
            play("choir_oo", note, bar(62, 1), 42.0, vel=0.35, gain=0.70)
        else:
            play("flute", note, bar(62, 1), 38.0, vel=0.30, gain=0.65)
            play("celesta", note, bar(62, 1), 30.0, vel=0.40, gain=0.75)

    # Closing harp arpeggio upward
    harp_final = ["Db4", "F4", "Ab4", "Db5", "F5", "Ab5", "Db6"]
    for idx, p in enumerate(harp_final):
        play("harp", p, bar(69, 1) + (idx * 0.4), 15.0, vel=0.40, gain=0.75)
    
# ============================== MIDI IMPORT ==============================
def read_vlq(data, pos):
    value = 0
    while True:
        byte = data[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos

def load_midi(path):
    """Parse a Standard MIDI File -> list of notes with times in seconds (tempo changes and sustain pedal included)."""
    data = open(path, "rb").read()
    if data[:4] != b"MThd":
        raise ValueError(path + " is not a standard MIDI file")
    header_len = struct.unpack(">I", data[4:8])[0]
    _fmt, n_tracks, division = struct.unpack(">HHH", data[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    pos = 8 + header_len
    tempos = {0: 500000}                  # tick -> microseconds per quarter note
    pedals = {}                           # channel -> [(tick, is_down)]
    raw = []                              # (track name, program, channel, pitch, velocity, start tick, end tick)
    for ti in range(n_tracks):
        while data[pos:pos + 4] != b"MTrk":
            pos += 8 + struct.unpack(">I", data[pos + 4:pos + 8])[0]
        end = pos + 8 + struct.unpack(">I", data[pos + 4:pos + 8])[0]
        pos += 8
        tick, status, name = 0, 0, "track %d" % ti
        named, held, programs, notes = False, {}, {}, []
        while pos < end:
            delta, pos = read_vlq(data, pos)
            tick += delta
            if data[pos] >= 0x80:
                status = data[pos]
                pos += 1                  # (otherwise: running status, the byte at pos is already data)
            if status == 0xFF:            # meta event
                mtype = data[pos]
                length, pos = read_vlq(data, pos + 1)
                payload = data[pos:pos + length]
                pos += length
                if mtype == 0x51 and length == 3:
                    tempos[tick] = int.from_bytes(payload, "big")
                elif mtype == 0x03 and not named:
                    name, named = payload.decode("latin-1").strip(), True
            elif status in (0xF0, 0xF7):  # sysex
                length, pos = read_vlq(data, pos)
                pos += length
            else:
                kind, ch = status & 0xF0, status & 0x0F
                if kind in (0xC0, 0xD0):
                    if kind == 0xC0:
                        programs.setdefault(ch, []).append((tick, data[pos]))
                    pos += 1
                else:
                    d1, d2 = data[pos], data[pos + 1]
                    pos += 2
                    if kind == 0x90 and d2 > 0:
                        held.setdefault((ch, d1), []).append((tick, d2))
                    elif kind == 0x80 or kind == 0x90:
                        queue = held.get((ch, d1))
                        if queue:
                            st, vel = queue.pop(0)
                            notes.append((ch, d1, vel, st, tick))
                    elif kind == 0xB0 and d1 == 64:
                        pedals.setdefault(ch, []).append((tick, d2 >= 64))
        for (ch, pitch), queue in held.items():          # notes that never got a note-off
            for st, vel in queue:
                notes.append((ch, pitch, vel, st, tick))
        for ch, pitch, vel, st, en in notes:
            prog_list = programs.get(ch, [(0, 0)])
            prog = prog_list[max(bisect.bisect_right([p[0] for p in prog_list], st) - 1, 0)][1]
            raw.append((name, prog, ch, pitch, vel, st, en))

    ticks = sorted(tempos)                                # tick -> seconds, piecewise linear between tempo changes
    secs = [0.0]
    for a, b in zip(ticks[:-1], ticks[1:]):
        secs.append(secs[-1] + (b - a) * tempos[a] / 1e6 / division)

    def to_sec(tick):
        i = bisect.bisect_right(ticks, tick) - 1
        return secs[i] + (tick - ticks[i]) * tempos[ticks[i]] / 1e6 / division

    for ev in pedals.values():
        ev.sort()
    pedal_ticks = {ch: [t for t, _ in ev] for ch, ev in pedals.items()}

    def pedal_end(ch, en):
        ev = pedals.get(ch)
        if not ev:
            return en
        i = bisect.bisect_right(pedal_ticks[ch], en) - 1
        if i < 0 or not ev[i][1]:
            return en                                      # pedal is up when the key is released: the damper falls
        for t, down in ev[i + 1:]:
            if not down:
                return max(en, t)
        return max(en, ev[-1][0])

    out = [dict(track=n, program=p, pitch=pi, vel=v / 127.0, start=to_sec(st), end=to_sec(en),
                end_ped=to_sec(pedal_end(ch, en))) for n, p, ch, pi, v, st, en in raw if ch != 9]   # channel 10 = drums
    out.sort(key=lambda n: n["start"])
    return out

def make_warp(curve, t_max):
    """Time map for TEMPO_CURVE: played time = integral of 1/speed."""
    if not curve:
        return lambda x: x
    ts, ss = zip(*sorted(curve))
    grid = np.arange(0, t_max + 1.0, 0.01)
    played = np.concatenate([[0.0], np.cumsum(0.01 / np.interp(grid[:-1] + 0.005, ts, ss))])
    return lambda x: float(np.interp(x, grid, played))

def route(note):
    """One MIDI note -> list of (instrument, loudness, octave shift)."""
    if LAYERS:
        out = []
        for track, lo, hi, inst, gain, shift in LAYERS:
            lo = midi_number(lo) if isinstance(lo, str) else lo
            hi = midi_number(hi) if isinstance(hi, str) else hi
            if track.lower() in note["track"].lower() and lo <= note["pitch"] <= hi:
                out.append((inst, gain, shift))
        return out
    for key, inst in TRACK_TO_INSTRUMENT.items():
        if key.lower() in note["track"].lower():
            return [(inst, 1.0, 0)]
    return [(gm_instrument(note["program"]), 1.0, 0)]

def midi_to_notes(path):
    notes = load_midi(path)
    if not notes:
        raise ValueError("no notes found in " + path)
    print("MIDI: %d notes, %.1f s long" % (len(notes), max(n["end_ped"] for n in notes)))
    summary = {}
    for n in notes:
        k = (n["track"], n["program"])
        summary[k] = summary.get(k, 0) + 1
    for (track, program), count in summary.items():
        print("  track %-28s GM program %-3d %5d notes -> %s" % (
            "'" + track + "'", program, count, "layers" if LAYERS else
            route(dict(track=track, program=program, pitch=60))[0][0]))
    warp = make_warp(TEMPO_CURVE, max(n["end_ped"] for n in notes))
    for n in notes:
        for inst, gain, shift in route(n):
            end = n["end_ped"] if inst in PEDAL_INSTRUMENTS else n["end"]
            s, e = warp(n["start"]), warp(end)
            play(inst, midi_hz(n["pitch"] + shift), s, max(e - s, 0.05), n["vel"], gain)

# ================================ RENDERING ================================
def render(notes):
    last = max(s + d for _, _, s, d, _, _ in notes)
    canvas = np.zeros(int((last + 2.0 + REVERB_TAIL) * SR), dtype=np.float32)
    t0 = time.time()
    for k, (inst, f, start, dur, vel, gain) in enumerate(sorted(notes, key=lambda n: n[2])):
        w = VOICES[inst](f, max(dur, 0.05), vel) * (gain * BALANCE.get(inst, 1.0) * vel ** 1.3)
        i = int(round(start * SR))
        canvas[i:i + len(w)] += w.astype(np.float32)
        if (k + 1) % 500 == 0:
            print("  %d / %d notes (%.0f s)" % (k + 1, len(notes), time.time() - t0))
    return canvas

def cathedral(x, d1=0.85, d2=0.42, fb=0.52):
    """Same echoes as the earlier script: wall reflection + pillar reflection that feeds back on itself."""
    d1, d2 = int(d1 * SR), int(d2 * SR)
    y = np.zeros_like(x)
    for k in range(8):
        g = (fb * 0.5) ** k
        for delay, level in ((k * d2, 1.0), (d1 + k * d2, fb)):
            y[delay:] += x[:len(x) - delay] * np.float32(g * level)
    return y

def main():
    path = next((a for a in sys.argv[1:] if a.lower().endswith((".mid", ".midi"))), MIDI_FILE)
    if path:
        if not os.path.exists(path) and os.path.exists(os.path.join(HERE, path)):
            path = os.path.join(HERE, path)
        midi_to_notes(path)
    else:
        sketch()
    print("Synthesising %d voices..." % len(NOTES))
    audio = cathedral(render(NOTES))
    final = np.int16(audio / np.max(np.abs(audio)) * 32767 * 0.55)
    out_path = os.path.join(HERE, OUTPUT)
    wavfile.write(out_path, SR, final)
    print("Done: %.1f s of music saved to %s" % (len(final) / SR, out_path))

if __name__ == "__main__":
    main()