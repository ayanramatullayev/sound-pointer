"""Live captions: Reachy listens to a hearing person and shows their words on the screen.

Runs inside ears.py run, in the touchscreen modes "Live Captions" and "Sign to Speech"
(there it's the other half of the conversation: you sign, they talk).

How it works
  1. Reachy's microphone audio (the same 16 kHz stream the sound detector uses).
  2. A loudness gate finds when someone starts and stops talking near Reachy
     (louder than the room by START_DB, ends after END_SILENCE of quiet).
  3. The utterance goes to Whisper (faster-whisper, runs offline on the Mac), which also
     drops non-speech parts (its built-in voice detector).
  4. The text appears on the screen. Reachy's own voice is ignored.

Two ways to listen (button on the screen switches):
  * BUTTON (default, for crowded places): the speaker taps "Tap to talk", talks, taps
    again when done. Only that stretch is written down, so crowd noise never gets in.
  * AUTOMATIC: a loudness gate finds when someone near Reachy starts and stops talking.

Install once:  pip install faster-whisper "onnxruntime==1.27.0" "huggingface-hub<2"
The Whisper model downloads the first time (base: ~150 MB, small: ~480 MB).
"""

import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WHISPER_DIR = HERE / "models" / "whisper"
SR = 16000

# ---- tuning ---------------------------------------------------------------- #
CHUNK = 0.1            # s per loudness step
START_DB = 9.0         # speech must be this much louder than the room
END_DB = 5.0           # ... and counts as over when it drops below this
START_CHUNKS = 2       # loud for this many steps -> someone is talking
END_SILENCE = 0.8      # s of quiet -> the sentence is over
MAX_UTTERANCE = 9.0    # s; longer talk is cut into pieces (the audio buffer holds 12 s)
PRE_ROLL = 0.35        # s of audio before the start (first syllable)
MIN_UTTERANCE = 0.4    # s; shorter = a noise, ignored
MUTE_AFTER_VOICE = 0.7  # s after Reachy stops talking before listening again
KEEP_ITEMS = 30
MAX_BUTTON = 60.0      # s; a button recording stops by itself after this

# Whisper sometimes "hears" these in noise
HALLUCINATIONS = {"thank you.", "thanks for watching!", "thank you for watching.", "you", "bye.",
                  "untertitel der amara.org-community", "untertitelung des zdf, 2020",
                  "untertitel im auftrag des zdf, 2017", "vielen dank.", "danke.", "♪", "."}


def _db(x):
    return float(20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-9))


class Captioner(threading.Thread):
    def __init__(self, dash, ring, voice=None, model_size="base", language=None):
        super().__init__(daemon=True)
        self.dash = dash
        self.ring = ring
        self.voice = voice
        self.model_size = model_size
        self.model = None
        self.hist = []
        self.speaking_since = None
        self.last_loud = 0.0
        self.loud_count = 0
        self.voice_quiet_since = 0.0
        self.busy = threading.Lock()
        self.rec = None        # button recording: list of audio pieces
        self.rec_idx = 0
        self.rec_t0 = 0.0
        c = dash.captions
        c.update(language=language or "auto", model=model_size, listen="button", recording=False, rec_sec=0.0)

    # ---- helpers ----
    def _set(self, **kw):
        with self.dash.lock:
            self.dash.captions.update(kw)

    def _active(self):
        return self.dash.mode in ("captions", "sign") and self.dash.captions.get("on", True)

    def _load(self):
        if self.model is not None:
            return True
        self._set(status=f"loading speech model ({self.model_size}) ...")
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            self._set(ready=False, status="not installed",
                      error='pip install faster-whisper "onnxruntime==1.27.0" "huggingface-hub<2"')
            return False
        try:
            WHISPER_DIR.mkdir(parents=True, exist_ok=True)
            self.model = WhisperModel(self.model_size, device="cpu", compute_type="int8",
                                      download_root=str(WHISPER_DIR))
            self._set(ready=True, error=None, status="listening")
            print(f"[captions] speech model ready ({self.model_size})")
            return True
        except Exception as e:  # noqa: BLE001
            self._set(ready=False, status="not available", error=f"{type(e).__name__}: {e}")
            print(f"[captions] {e}")
            return False

    def _reachy_talking(self, now):
        if self.voice is not None and getattr(self.voice, "speaking", False):
            self.voice_quiet_since = now
            return True
        return now - self.voice_quiet_since < MUTE_AFTER_VOICE

    # ---- main loop ----
    def run(self):
        failed_at = 0.0
        while True:
            if not self._active():
                self.speaking_since = None
                if self.rec is not None:
                    self.rec = None
                    self._set(recording=False)
                self._set(hearing=False)
                time.sleep(0.2)
                continue
            if self.model is None:
                if time.time() - failed_at < 10:
                    time.sleep(0.5)
                    continue
                if not self._load():
                    failed_at = time.time()
                    continue
            time.sleep(CHUNK)
            try:
                self.step(time.time())
            except Exception as e:  # noqa: BLE001  (keep captions alive)
                print(f"[captions] error: {type(e).__name__}: {e}  -- carrying on")
                self.rec = None
                self._set(recording=False)
                time.sleep(0.5)

    # ---- button mode ----
    def _start_rec(self):
        if self.rec is not None:
            return
        self.rec = []
        self.rec_idx = max(0, self.ring.total - int(PRE_ROLL * SR))
        self.rec_t0 = time.time()
        self._set(recording=True, rec_sec=0.0, hearing=True)

    def _stop_rec(self):
        if self.rec is None:
            return
        x, self.rec_idx = self.ring.read_from(self.rec_idx)
        self.rec.append(x)
        clip = np.concatenate(self.rec) if self.rec else np.zeros(0, np.float32)
        self.rec = None
        self._set(recording=False, rec_sec=0.0, hearing=False)
        if len(clip) >= MIN_UTTERANCE * SR:
            threading.Thread(target=self._transcribe, args=(clip,), daemon=True).start()

    def _button_step(self, now):
        if self.rec is None:
            return
        x, self.rec_idx = self.ring.read_from(self.rec_idx)
        self.rec.append(x)
        dur = now - self.rec_t0
        self._set(rec_sec=round(dur, 1))
        if dur > MAX_BUTTON:
            self._stop_rec()

    def step(self, now):
        """One step: button recording, or automatic start / continue / finish of an utterance."""
        if self.dash.captions.get("listen") == "button":
            self.speaking_since = None
            self._button_step(now)
            return
        x = self.ring.last(int(CHUNK * SR))
        if len(x) == 0:
            return
        lvl = _db(x)
        if self._reachy_talking(now):
            self.speaking_since = None
            self.loud_count = 0
            self._set(hearing=False, level=round(lvl, 1))
            return
        if self.speaking_since is None:
            self.hist.append(lvl)
            del self.hist[:-80]  # last ~8 s of room level
        floor = float(np.percentile(self.hist, 30)) if len(self.hist) >= 10 else float(lvl)
        self._set(level=round(lvl, 1), floor=round(floor, 1))
        if self.speaking_since is None:
            self.loud_count = self.loud_count + 1 if lvl > floor + START_DB else 0
            if self.loud_count >= START_CHUNKS:
                self.speaking_since = now - START_CHUNKS * CHUNK
                self.last_loud = now
                self._set(hearing=True)
            return
        if lvl > floor + END_DB:
            self.last_loud = now
        dur = now - self.speaking_since
        if now - self.last_loud > END_SILENCE or dur > MAX_UTTERANCE:
            t0 = self.speaking_since
            cut = dur > MAX_UTTERANCE
            self.speaking_since = now if cut else None  # keep listening if they're still talking
            self.loud_count = 0
            self._set(hearing=cut)
            if dur - (0 if cut else END_SILENCE) >= MIN_UTTERANCE:
                clip = self.ring.since(t0 - PRE_ROLL)
                threading.Thread(target=self._transcribe, args=(clip,), daemon=True).start()

    def _transcribe(self, clip):
        with self.busy:  # one at a time, in order
            lang = self.dash.captions.get("language", "auto")
            self._set(status="writing ...")
            try:
                segs, info = self.model.transcribe(
                    clip.astype(np.float32), language=None if lang == "auto" else lang, beam_size=1,
                    vad_filter=True, condition_on_previous_text=False, without_timestamps=True)
                parts = [sg.text.strip() for sg in segs
                         if sg.no_speech_prob < 0.6 and sg.avg_logprob > -1.0 and sg.text.strip()]
                text = " ".join(parts).strip()
                detected = getattr(info, "language", None)
            except Exception as e:  # noqa: BLE001
                self._set(status="listening", error=f"{type(e).__name__}: {e}")
                return
            self._set(status="listening")
            if not text or text.lower() in HALLUCINATIONS:
                return
            self.add(text, detected)

    wrist = ""  # wristband address, e.g. http://soundpointer.local (set by ears.py --wrist)

    def add(self, text, language=None):
        item = {"text": text, "time": time.strftime("%H:%M:%S"), "ts": time.time(), "lang": language}
        print(f"[captions] {text}")
        if self.wrist:
            def _send():
                try:
                    import requests
                    requests.get(f"{self.wrist.rstrip('/')}/text", params={"t": text[:190]}, timeout=2)
                except Exception as e:  # noqa: BLE001
                    print(f"[wrist] could not reach {self.wrist}: {type(e).__name__}")
            threading.Thread(target=_send, daemon=True).start()
        with self.dash.lock:
            items = self.dash.captions["items"]
            items.append(item)
            del items[:-KEEP_ITEMS]

    def command(self, cmd, arg=None):
        if cmd == "clear":
            with self.dash.lock:
                self.dash.captions["items"] = []
        elif cmd == "language" and arg:
            self._set(language=arg)
        elif cmd == "on":
            self._set(on=arg != "off")
        elif cmd == "listen" and arg in ("button", "auto"):
            if arg == "auto":
                self.rec = None
            self._set(listen=arg, recording=False, hearing=False)
        elif cmd == "talk":  # the button: start / stop
            if arg == "start" or (arg == "toggle" and self.rec is None):
                self._set(listen="button")
                self._start_rec()
            else:
                self._stop_rec()
