# Sound Pointer — Reachy part (steps 1–3)

Reachy learns the sounds in *your* home, turns toward them, and shows which sound it was with its antennas.

| File | What it does |
|---|---|
| `step1_check.py` | Step 1: connection, motors, and a guided direction-of-arrival test |
| `ears.py` | Steps 2–3: teach sounds, recognise them, point, react |
| `postures.py` | The antenna "dance" for each sound — edit freely |
| `common.py` | Shared helpers (audio, direction, WAV) |

## Setup (once, on the Mac)

Python 3.11, 3.12 or 3.13.

```bash
cd ~/Desktop/reachy
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then make sure the robot's daemon is running:
- **Reachy Lite (USB):** start the Reachy Mini desktop app, or run `reachy-mini-daemon` in a second terminal.
- **Reachy Wireless:** turn it on; the Mac must be on the same Wi-Fi.

The first run of `ears.py` downloads the YAMNet sound model (~15 MB) into `models/`.

## Step 1 — check the robot (≈ 5 min)

```bash
python step1_check.py
```

It moves the head and antennas, then walks you through 9 short tests (clap, talk, ringtone, knock on Reachy's left / front / right). Stand about 1 m away. Reachy's left = your right when you face it.

At the end you get a **VERDICT**:
- **plan A**: Reachy's direction works for claps / ringtones → we use it as is.
- **plan B**: direction only works for voices → we compute our own direction or add the second-room sensor.

Send me `results/step1_report.txt`.
Just want to watch the direction live? `python step1_check.py --live 60`

## Step 2 — teach sounds

```bash
python ears.py teach doorbell          # make the sound 5 times
python ears.py teach knock
python ears.py teach kettle --n 8      # more examples = more reliable
python ears.py list                    # shows how well the sounds are separated
```

Teach with the real sounds, in the room you'll demo in, from where they really happen.
**Where does the sound come from?** Reachy's mic chip localises *tonal* sounds well (voice, ringtone,
doorbell, alarm, kettle whistle) but not *short bangs* (knock, clap) - step 1 showed this.
Bangs usually come from a fixed place anyway (the door), so teach them with a place:
```bash
python ears.py teach knock --place left      # left / front-left / front / front-right / right, or degrees
python ears.py place knock 30                # change it later; 'live' = use the live direction again
```

Phone recordings work too: `python ears.py teach doorbell --wav ring1.wav ring2.wav` (16-bit WAV).

`list` prints a similarity table and a **suggested threshold**. Use it in step 3.

## Step 3 — run the companion

```bash
python ears.py run                     # or: python ears.py run --threshold 0.75
```

For each sound: Reachy turns toward it, plays that sound's antenna posture, holds for 2.5 s, and returns.
An untaught sound gets "unknown", a curious head tilt, and a hint like *"sounds like: Knock"*.
Every event is logged in `results/events.csv` (this becomes the event-log screen later).

**Dashboard.** `run` also serves a live page: open **http://localhost:8765 (the exact address is printed when it starts)** on the Mac.
It shows the current sound (big icon, name, arrow), the recent-sounds log, the mic level,
a **simulated wristband screen**, and **demo buttons** that make Reachy react without a real
sound (backup if the hall is too loud). The tick box "arrows as seen facing Reachy" mirrors
left/right for someone standing in front of the robot.

On the **Raspberry Pi touchscreen**: connect the Pi to the same Wi-Fi as the Mac (phone hotspot
is safest), then on the Pi run
```bash
chromium-browser --kiosk http://<Mac IP>:8765      # the IP is printed when ears.py starts
```
(macOS may ask once whether Python may accept incoming connections: click Allow.)

**Phone app.** On your phone (same Wi-Fi) open the "Phone app" address printed at start,
`http://<Mac IP>:8765/phone`. It shows:
- **What it saw:** a photo taken right after Reachy turned to each sound (also saved in `results/snaps/`).
- **Live camera** view, plus buttons that make Reachy look left / right / up / front, **Look around**
  (a slow sweep of the room) and **Home**.
- **History** of sounds with their photos (tap a photo to enlarge it).
- **Alerts:** tap "Alerts off" once to turn on vibration (Android) and a beep for every new sound.
In Safari/Chrome choose "Add to Home Screen" to get it as an app icon, full screen.
For a smoother camera: `pip install mediapipe` (it brings OpenCV). `--no-camera` turns the camera off.

**Touchscreen menu: two modes.** The page opens on a menu: **Sound Pointer** (everything above) or
**Sign to Speech**. Tap one to switch; "☰ Menu" goes back. Start straight in a mode with `--mode sign`.

**Sign to Speech.** Reachy watches a signer with its camera, recognises the signs, shows the words big
on the touchscreen and says them out loud (macOS voice, through Reachy's speaker). Two sources, combined:
- **Built-in: 250 everyday ASL signs**, no teaching needed (hello, thank you, yes, no, please, water, mom, dad,
  hungry, sleepy, where, why, wait, …; the full list is in the "Teach a sign" window). This is the winning model
  of Google's Kaggle "Isolated Sign Language Recognition" contest (MIT licence, hf.co/sign/kaggle-asl-signs-1st-place).
  It uses face + body + hands, so sit/stand so your face and upper body are in the picture.
- **Your signs:** tap **Teach a sign** for words it doesn't know (help, bathroom, sorry, goodbye, your name…)
  or a sign it keeps getting wrong. Pick or type a word, sign it **5 times**. A good match with your sign wins.
- Under the sentence it shows which one recognised the word ("built-in" or "your sign") and how sure it was.
  **Built-in signs: on/off** switches the 250-sign model off (only your signs).
- Setup once: `pip uninstall -y opencv-python-headless` (if you installed it), then `pip install mediapipe`.
  The first time you open Sign to Speech it downloads the hand, face and body models and the ASL model (~30 MB).
- Signing: about 1 m from Reachy. After each sign drop your hands, or hold the last shape still for a moment.
  **Speak: each word / whole sentence**, **Undo**, **Clear**, **Say again**.
- The terminal prints, for every sign, the top guesses of both (`[signs] yours: … built-in: …`): useful for tuning.
  Thresholds are at the top of `signs.py` (`BUILTIN_MIN`, `MATCH_MIN`, `TAUGHT_STRONG`).
- Not full ASL translation: single signs, no grammar.
- Voice on the Mac speaker instead: `--voice mac`. Test without the robot, with the Mac webcam:
  `python ears.py run --no-robot --laptop-mic --webcam --mode sign`

**Live Captions** (third tile in the menu). A hearing person (e.g. a courier) talks to Reachy, and their
words appear in big text on the touchscreen, newest at the bottom. Runs offline on the Mac (Whisper).
- Setup once: `pip install faster-whisper "onnxruntime==1.27.0" "huggingface-hub<2"` (the two pins keep the
  versions reachy-mini needs). The speech model downloads the first time (~150 MB).
- After a doorbell or knock, the Sound Pointer screen shows **"💬 See what they say"**: one tap opens captions.
- **Reply with signs** jumps to Sign to Speech; captions keep running there too ("THEY SAID" box), so it's a
  two-way conversation: the deaf person signs (Reachy speaks), the hearing person talks (screen shows text).
- **Language: auto / English / Deutsch** (tap to switch). Auto guesses per sentence; fixing it is more reliable.
- Better accuracy: `python ears.py run --stt-model small` (~480 MB, a bit slower). Turn off: `--no-captions`.
- The speaker should be about 1 m from Reachy and louder than the room. Reachy ignores its own voice.

**Demo backup** (no sound needed):
```bash
python ears.py fake doorbell left
python ears.py fake unknown right
```

**No robot at hand?** Use the laptop microphone (no motion, no direction):
```bash
python ears.py teach doorbell --laptop-mic --no-robot
python ears.py run --laptop-mic --no-robot
```
(macOS will ask to allow Terminal to use the microphone.)

## Tuning

| Problem | Fix |
|---|---|
| Ignores quiet sounds | `--trigger-db 8` (default 12) |
| Reacts to everything (talking, steps) | `--trigger-db 16` |
| Mixes two sounds up | teach more examples of both; check `list` |
| Too many "unknown" | lower `--threshold` (see `list` suggestion) |
| Wrong sounds accepted | raise `--threshold` |
| Antennas move the "wrong" way | flip signs in `postures.py` |

## Notes
- The direction comes from the daemon (`/api/state/doa`), so it works for both Lite and Wireless.
- The mic array is a straight line, so Reachy can't tell front from back. Place it with its back to a wall for the demo.
- The `--wrist http://<ip>` option already sends `/alert?sound=...&dir=...` to the wristband; that receiver is step 4.

## Changes 5 Dec (evening)
- **Sound Pointer ignores people talking** (YAMNet's top guess is speech). Use `--alert-speech` to get the old behaviour. Speech is what Live Captions is for.
- **Sounds YAMNet already knows** are named even when untaught or when the taught match is weak: doorbell, knock, alarm (smoke/fire alarm, siren, buzzer), phone, baby crying, dog, glass breaking. Edit `BUILTIN_SOUNDS` in `ears.py`.
- **Built-in signs never say "airplane" or "arm"**: the model guessed these for a raised or low hand. Edit `BUILTIN_SKIP` in `signs.py`.
- **Framing tip** on the Sign screen ("Step back a little", "Come a bit closer", "Face Reachy"): the built-in model works best when Reachy sees head to waist.
- Camera runs at 30 fps in Sign mode (was 15): more frames per sign.
- One bad event no longer stops the program; sound, sign and captions loops print the error and carry on.
- Wristband: the terminal prints `[wrist] sent ... -> ok` or `[wrist] could not reach ...`.
