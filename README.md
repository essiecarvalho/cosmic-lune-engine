# Cosmic Lune Engine  ☆𝄞

an open source, physics driven orchestra and vocal synthesizer built **entirely from scratch** using only standard mathematical libraries (`numpy`) and audio writing tools (`scipy.io.wavfile`). 

this project demonstrates how to programmatically transcribe, orchestrate, and render complex classical scores (such as Claude Debussy's *Clair de Lune*, arranged by Arianna Cunningham) directly in pure python without requiring pre-formatted MIDI files. you'll probably need to edit your generated wavfile using FL Studio for enhancement since the audio is gonna come out very raw lol

---

# 𑣲𝄞 key features

* **zero external sound fonts or samples!** all instruments are synthesized using physical modeling equations, acoustic mechanics, and formant filter models!
* **acoustic sound engines:**
  * **piano:** stiff string strike mechanics with inharmonic partials ($f_n = n f_0 \sqrt{1 + B n^2}$).
  * **choir (`choir_ah`, `choir_oo`):** vocal tract formant filtering ($R_i$) over detuned glottal sawtooth waves.
  * **strings:** bowed stick-slip motion with multiplayer detuune chorusing and dynamic vibrato bloom.
  * **woodwinds & brass:** closed/open pipe odd harmonic modeling (clarinet), resonant bell formants (oboe), and lip-buzz low-pass filters (horn/brass).
  * **percussion:** non harmonic circular membrane modes (timpani) and struck metal bar modes (celesta, vibraphone).
* **cathedral acoustic reverb:** dual-stage delay feedback network simulating wall reflections and pillar dispersion
* **flexible measure clock:** procedural timeline mapping allowing dynamic rubato, tempo changes, and multi-meter time signatures.

---

## 𑣲𝄞 prerequisites & installation

to run or edit this project, you only need Python 3.8+ and two fundamental scientific Python packages.

### 1. requirements
* **Python 3.8+**
* **NumPy** (`pip install numpy`)
* **SciPy** (`pip install scipy`)

### 2. environment setup
Clone the repository and install dependencies:
```bash
git clone https://github.com/YOUR_USERNAME/cosmic-lune-engine.git
cd cosmic-lune-engine
pip install numpy scipy
```

---

## 𑣲𝄞 quick start (running in VS code)

1. open the project folder in **VS Code**.
2. run the main engine script:
   ```bash
   python cosmic_lune_engine.py
   ```
3. the engine will calculate note vectors, synthesize dynamic envelopes, process spatial convolution, and output **`cosmic_lune_orchestra.wav`** directly into your project folder.

---

## 𑣲𝄞 how to orchestrate ANY song from scratch! (guide)

want to orchestrate your favorite piece by hand using this engine? there goes a step by step process for transcribing sheet music directly into pure code.

### step 1: set up the measure clock system
music is measured in bars and beats, not raw seconds. use a measure clock function `bar(measure, beat)` inside your `sketch()` function to handle timing effortlessly:

```python
# For a piece in 4/4 time at 120 BPM (1 measure = 2.0 seconds):
def bar(m_num, beat=1.0):
    sec_per_measure = 2.0  # (60 / BPM) * beats_per_measure
    return (m_num - 1) * sec_per_measure + ((beat - 1.0) / 4.0 * sec_per_measure)
```

### step 2: understand note pitch inputs
the engine automatically converts string note names or frequencies into exact Hz:
* pitch strings: `"C4"` (Middle C), `"Db4"`, `"F#5"`, `"A0"`, `"C8"`.
* frequencies in Hz: `440.0`, `277.18`.

### step 3: write instrument voice calls
use the `play()` function to trigger note instances:

$$\text{play}(\text{instrument}, \text{pitch}, \text{start\_time}, \text{duration}, \text{velocity}, \text{gain})$$

* **`instrument`**: Select from `"piano"`, `"strings"`, `"flute"`, `"clarinet"`, `"oboe"`, `"horn"`, `"brass"`, `"harp"`, `"celesta"`, `"vibes"`, `"timpani"`, `"choir_ah"`, `"choir_oo"`.
* **`pitch`**: Note string (e.g., `"Db5"`) or frequency.
* **`start_time`**: Calculated using `bar(m, beat)`.
* **`duration`**: Key hold length in seconds.
* **`velocity`**: Hit hardness ($0.0 \rightarrow 1.0$). Affects brightness and attack timbre.
* **`gain`**: Volume multiplier ($0.0 \rightarrow 1.0$).

### step 4: layering & orchestral density
to turn a piano melody into an orchestral wall of sound:
1. **double melodies:** pair high woodwinds (`flute`, `oboe`) with `choir_ah` octave doubles.
2. **harmonic foundation:** hold deep root notes in `strings` (cellos/basses) and soft `horn` sustained chords.
3. **textural arpeggios:** loop rolling `harp` or `celesta` notes across beat fractions (`bar(m, 1 + i * 0.25)`).

---

## 𑣲𝄞 exporting to github via VS code

if your VS Code is connected to github, follow these quick commands in the VS Code integrated terminal (`Ctrl + ~`):

1. **initialize git repository (if not already done):**
   ```bash
   git init
   ```
2. **stage your files:**
   ```bash
   git add cosmic_lune_engine.py README.md
   ```
3. **commit your changes:**
   ```bash
   git commit -m "Feat: Complete programmatic orchestration of Clair de Lune in pure Python"
   ```
4. **publish:**
   * open the VS Code **Source Control tab** (`Ctrl + Shift + G`).
   * click **Publish to GitHub**.
   * choose **Public Repository** and select the files to upload.

---

## 𑣲𝄞 development & iteration history

before finalizing this 72-measure engine, this project went through iterative physics-based DSP experiments, building raw sine waves (`make_wave.py`), dial tones (`actual_dial_tone.wav`), ambient pads (`space_pad.py`), and multi synth layers for 3 whole months before arriving at the full orchestrator:

![iteration workspace](docs/trials_and_errors.png)

*figure 1: early development workspace showing the step by step trial and error history.*

* **audio output:** synthesized directly using pure python physics routines (`numpy`, `scipy.io.wavfile`)
* **final mastering:** multi track arrangement and ambient spatial mixing polished in FL studiO
* **stream full version:** [Listen on YouTube](https://www.youtube.com/watch?v=njOm03XYeUg)

---

# Cosmic Lune Engine

[![Listen on YouTube](https://img.shields.io/badge/YouTube-Watch%20%26%20Listen-red?style=for-the-badge&logo=youtube)](https://www.youtube.com/watch?v=njOm03XYeUg)

> **𑣲𝄞 full track**: listen to [clair de lune (orchestra + ethereal chorus version)](https://www.youtube.com/watch?v=njOm03XYeUg) synthesized in pure python using NumPy/SciPy and post-processed in FL studio.

---

## 𑣲𝄞 license
distributed under the MIT license. feel free to use, modify, and build your own procedural symphonies!