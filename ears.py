"""SOUND POINTER - Reachy learns your home sounds and turns toward them.

Steps 2 and 3 of the plan:
  2. Sound recognition: teach mode + "unknown" handling   (YAMNet embeddings + nearest neighbour)
  3. Head pointing + antenna posture for each sound

Commands
    python ears.py teach doorbell          # make the sound 5 times; Reachy learns it
    python ears.py teach knock --n 8       # more examples = more reliable
    python ears.py teach kettle --wav a.wav b.wav   # learn from recordings instead
    python ears.py teach knock --place left         # sound with a FIXED home (door, washer):
                                                    #   Reachy always turns there
                                                    # NOTE: left/right = REACHY's left/right.
                                                    # Facing Reachy? use my-left / my-right.
    python ears.py place knock 30                   # change a sound's place later (deg, 0=left 90=front 180=right)
    python ears.py list                    # what Reachy knows + how separable the sounds are
    python ears.py run                     # the companion: listen, recognise, point, react
    python ears.py fake doorbell left      # demo backup: play a reaction without any sound
    python ears.py forget knock            # delete a taught sound

Testing without the robot (laptop microphone, no motion):
    python ears.py teach doorbell --laptop-mic
    python ears.py run --laptop-mic

Sound names matching postures.py (doorbell, knock, kettle, phone, alarm, name,
washer) get their own antenna dance; any other name gets the default one.
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import threading
import time
import zipfile
from collections import deque
from pathlib import Path

import numpy as np
import requests

import postures
from common import (
    SR,
    DoaReader,
    LaptopAudio,
    ReachyAudio,
    direction_word,
    read_wav_mono16k,
    rms_db,
    robot_host,
    write_wav,
)

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
SOUNDS = HERE / "sounds"
RESULTS = HERE / "results"

# Several mirrors: Google moves these files around. The first one that works is used.
EMBEDDER_URLS = [
    "https://storage.googleapis.com/mediapipe-assets/yamnet_embedding_metadata.tflite",
    "https://storage.googleapis.com/mediapipe-models/audio_embedder/yamnet_embedder/float32/1/yamnet_embedder.tflite",
    "https://huggingface.co/litert-community/MediaPipe-AudioEmbedder-YAMNet/resolve/main/yamnet_embedder.tflite",
]
CLASSIFIER_URLS = [
    "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/latest/yamnet.tflite",
    "https://storage.googleapis.com/mediapipe-models/audio_classifier/yamnet/float32/1/yamnet.tflite",
    "https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet/resolve/main/yamnet.tflite",
]

# --- tuning (all can be overridden on the command line) ---------------------
TRIGGER_DB = 12.0  # an event = this many dB louder than the background
MIN_EVENT_DB = -55.0  # ...and at least this loud overall
PRE_ROLL = 0.25  # seconds of audio kept from before the onset
CLIP_AFTER = 1.25  # seconds recorded after the onset
THRESHOLD = 0.80  # cosine similarity needed to accept a match (else "unknown")
COOLDOWN = 1.5  # seconds to ignore after a reaction (lets a ringtone finish its burst)

# Sounds YAMNet already knows by name: used when no taught sound matches, so a doorbell is
# still a doorbell in a noisy hall. (our name: (YAMNet class names, minimum score))
BUILTIN_SOUNDS = {
    "doorbell": (["doorbell", "ding-dong"], 0.30),
    "knock": (["knock"], 0.30),
    "alarm": (["smoke alarm", "fire alarm", "alarm", "alarm clock", "buzzer", "car alarm",
               "siren", "civil defense siren"], 0.35),
    "phone": (["telephone bell ringing", "ringtone", "telephone"], 0.35),
    "baby": (["infant cry"], 0.35),
    "dog": (["dog", "bark"], 0.60),
    "glass breaking": (["shatter"], 0.40),
}
# People talking is not an alert (Live Captions handles speech): ignored when it is YAMNet's top guess.
SPEECH = {"speech", "kid speaking", "conversation", "monologue", "babbling", "whispering",
          "laughter", "chatter", "crowd", "speech babble", "speech synthesizer"}


def builtin_sound(classes):
    """classes: [(YAMNet name, score), ...] best first -> (our name, score) or (None, 0).
    A named sound must beat people talking when talking is YAMNet's top guess."""
    best = (None, 0.0)
    talk = classes[0][1] if is_speech(classes) else 0.0
    for name, (keys, need) in BUILTIN_SOUNDS.items():
        for cname, sc in classes:
            if cname.lower() in keys and sc >= need and sc > talk and sc > best[1]:
                best = (name, float(sc))
    return best


def is_speech(classes):
    return bool(classes) and classes[0][0].lower() in SPEECH

WIN = 15600  # YAMNet window: 0.975 s at 16 kHz
HOP = 4000  # 0.25 s between windows


# =========================================================================== #
# Audio model (YAMNet via LiteRT - runs fine on a laptop CPU)
# =========================================================================== #
def _download(urls, path):
    """Download the first URL that returns a real .tflite file. Returns the path or None."""
    if path.exists() and path.stat().st_size > 10_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"Downloading {path.name} from {url.split('/')[2]} ...")
            r = requests.get(url, timeout=60)
            if r.status_code == 200 and len(r.content) > 10_000 and r.content[4:8] == b"TFL3":
                path.write_bytes(r.content)
                return path
            print(f"   not there (HTTP {r.status_code})")
        except Exception as e:  # noqa: BLE001
            print(f"   failed ({type(e).__name__})")
    return None


def _make_interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:  # older setups
        from tensorflow.lite.python.interpreter import Interpreter  # type: ignore
    return Interpreter(model_path=str(path))


class _TfliteWaveModel:
    """Runs a YAMNet .tflite on one 0.975 s window; copes with the input/output
    shape differences between the MediaPipe and TF-Hub versions of the model."""

    def __init__(self, path, want_dim):
        self.it = _make_interpreter(path)
        inp = self.it.get_input_details()[0]
        self.inp_idx = inp["index"]
        sig = list(inp.get("shape_signature", inp["shape"]))
        if any(d == -1 for d in sig) or int(np.prod(inp["shape"])) != WIN:
            new_shape = [WIN] if len(sig) == 1 else [1, WIN]
            self.it.resize_tensor_input(self.inp_idx, new_shape)
        self.it.allocate_tensors()
        self.inp_shape = self.it.get_input_details()[0]["shape"]
        outs = self.it.get_output_details()
        match = [o for o in outs if o["shape"][-1] == want_dim]
        if not match:
            raise RuntimeError(f"{path.name}: no output with size {want_dim}; outputs = "
                               f"{[list(o['shape']) for o in outs]}")
        self.out_idx = match[0]["index"]
        self.dim = want_dim

    def __call__(self, window):
        self.it.set_tensor(self.inp_idx, window.astype(np.float32).reshape(self.inp_shape))
        self.it.invoke()
        return self.it.get_tensor(self.out_idx).reshape(-1, self.dim).mean(axis=0)


def _windows(x):
    x = np.asarray(x, dtype=np.float32)
    if len(x) < WIN:
        x = np.pad(x, (0, WIN - len(x)))
    return [x[s:s + WIN] for s in range(0, len(x) - WIN + 1, HOP)]


class SoundModel:
    """Fingerprints come from the YAMNet embedder (1024 numbers). If it can't be
    downloaded, the YAMNet classifier's 521 class scores are used instead (works,
    slightly less precise). `kind` records which, so old fingerprints aren't mixed."""

    def __init__(self, with_hints=True):
        self.classifier, self.labels, self.embedder = None, None, None
        p_cls = _download(CLASSIFIER_URLS, MODELS / "yamnet.tflite")
        if p_cls:
            try:
                self.classifier = _TfliteWaveModel(p_cls, 521)
                self.labels = _labels_from_tflite(p_cls)
            except Exception as e:  # noqa: BLE001
                print(f"[info] classifier not usable ({e})")
        p_emb = _download(EMBEDDER_URLS, MODELS / "yamnet_embedder.tflite")
        if p_emb:
            try:
                self.embedder = _TfliteWaveModel(p_emb, 1024)
            except Exception as e:  # noqa: BLE001
                print(f"[info] embedder not usable ({e})")
        if self.embedder is not None:
            self.kind = "yamnet-embedding-1024"
        elif self.classifier is not None:
            self.kind = "yamnet-scores-521"
            print("[info] using YAMNet class scores as fingerprints (embedder not available)")
        else:
            raise SystemExit(
                "Could not get the YAMNet model. Download yamnet.tflite manually from\n"
                "  https://huggingface.co/litert-community/MediaPipe-AudioClassifier-YAMNet\n"
                f"and put it in {MODELS}/yamnet.tflite")
        if not with_hints:
            pass  # hints are cheap once the classifier is loaded; keep it

    def embed(self, clip):
        """One L2-normalised fingerprint for a clip (loudness-weighted average)."""
        wins = _windows(clip)
        net = self.embedder if self.embedder is not None else self.classifier
        embs = np.stack([net(w) for w in wins])
        weights = np.array([np.sqrt(np.mean(w ** 2)) + 1e-6 for w in wins])
        e = (embs * weights[:, None]).sum(axis=0) / weights.sum()
        return e / (np.linalg.norm(e) + 1e-9)

    def hint(self, clip, k=2):
        """Top AudioSet class names, e.g. [('Knock', 0.62), ('Door', 0.21)]."""
        if self.classifier is None:
            return []
        scores = np.max(np.stack([self.classifier(w) for w in _windows(clip)]), axis=0)
        top = np.argsort(scores)[::-1][:k]
        names = self.labels or [str(i) for i in range(len(scores))]
        return [(names[i] if i < len(names) else str(i), float(scores[i])) for i in top]


def _labels_from_tflite(path):
    """MediaPipe .tflite models carry their label file inside (the file is also a zip)."""
    try:
        with zipfile.ZipFile(path) as z:
            for n in z.namelist():
                if n.endswith(".txt") or n.endswith(".csv"):
                    lines = z.read(n).decode("utf-8", "ignore").splitlines()
                    lines = [ln.split(",")[-1].strip() for ln in lines if ln.strip()]
                    if lines and lines[0].lower() in ("display_name", "name"):
                        lines = lines[1:]
                    if len(lines) >= 500:
                        return lines
    except zipfile.BadZipFile:
        pass
    return None


# =========================================================================== #
# What Reachy has been taught
# =========================================================================== #
class Library:
    def __init__(self, root=SOUNDS):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.data = {}
        self.meta = {}
        self.reload()

    def check_kind(self, kind):
        """Fingerprints made by a different model can't be compared - ask for a rebuild."""
        f = self.root / "_model.txt"
        if not f.exists():
            f.write_text(kind)
            return
        old = f.read_text().strip()
        if old != kind and self.data:
            raise SystemExit(f"Taught sounds were made with '{old}', the model now is '{kind}'.\n"
                             "Run:  python ears.py rebuild")
        f.write_text(kind)

    def reload(self):
        self.data, self.meta = {}, {}
        for d in sorted(p for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("_")):
            vecs = [np.load(f) for f in sorted(d.glob("*.npy"))]
            if vecs:
                self.data[d.name] = np.stack(vecs)
                m = d / "meta.json"
                self.meta[d.name] = json.loads(m.read_text()) if m.exists() else {}

    def set_place(self, label, place_deg):
        d = self.root / label
        d.mkdir(parents=True, exist_ok=True)
        meta = self.meta.get(label, {})
        if place_deg is None:
            meta.pop("place_deg", None)
        else:
            meta["place_deg"] = float(place_deg)
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        self.reload()

    def place(self, label):
        """Fixed direction (radians) of a sound with a home, or None."""
        v = self.meta.get(label, {}).get("place_deg")
        return None if v is None else math.radians(v)

    def learned(self, label):
        """Direction learned automatically while teaching (radians), or None."""
        v = self.meta.get(label, {}).get("learned_place_deg")
        return None if v is None else math.radians(v)

    def add_doa_example(self, label, deg):
        d = self.root / label
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        ex = meta.get("doa_examples", []) + [round(float(deg), 1)]
        meta["doa_examples"] = ex[-20:]
        if len(ex) >= 3:
            med = float(np.median(ex))
            spread = float(np.median(np.abs(np.array(ex) - med)))
            if spread < 25:
                meta["learned_place_deg"] = round(med, 1)
            else:
                meta.pop("learned_place_deg", None)
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        self.reload()

    def add(self, label, emb, clip):
        d = self.root / label
        d.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
        np.save(d / f"{stem}.npy", emb.astype(np.float32))
        write_wav(d / f"{stem}.wav", clip)
        self.reload()

    def scores(self, emb):
        """Best similarity to each taught sound, highest first."""
        out = [(lab, float(np.max(m @ emb))) for lab, m in self.data.items()]
        return sorted(out, key=lambda t: -t[1])

    def classify(self, emb, threshold):
        ranked = self.scores(emb)
        if not ranked:
            return "unknown", 0.0, ranked
        label, s = ranked[0]
        return (label if s >= threshold else "unknown"), s, ranked


# =========================================================================== #
# Loudness-based event detector
# =========================================================================== #
class OnsetDetector:
    def __init__(self, ring, trigger_db=TRIGGER_DB, min_db=MIN_EVENT_DB, frame=0.05):
        self.ring, self.trigger, self.min_db, self.frame = ring, trigger_db, min_db, frame
        self.hist = deque(maxlen=int(8 / frame))  # last 8 s of background levels

    def floor(self):
        return float(np.percentile(self.hist, 30)) if len(self.hist) >= 10 else None

    manual = None  # optional queue.Queue of demo events (from the dashboard buttons)
    on_level = None  # optional callback(level_db) for the dashboard meter

    def wait(self, timeout=None):
        """Block until a sound starts. Returns (t_onset, level_db, floor_db), a dict for a
        demo-button event, or None on timeout."""
        t0 = time.time()
        while timeout is None or time.time() - t0 < timeout:
            time.sleep(self.frame)
            if self.manual is not None and not self.manual.empty():
                return self.manual.get_nowait()
            lvl = rms_db(self.ring.last(int(SR * self.frame)))
            if self.on_level:
                self.on_level(lvl)
            fl = self.floor()
            if fl is not None and lvl > fl + self.trigger and lvl > self.min_db:
                return time.time() - self.frame, lvl, fl
            self.hist.append(lvl)
        return None

    def settle(self, seconds):
        """Ignore audio for a while (robot moving, sound still ringing)."""
        time.sleep(seconds)

    def capture(self, t_onset):
        """Wait until the clip is complete, then return it."""
        time.sleep(max(0.0, t_onset + CLIP_AFTER - time.time()))
        return self.ring.since(t_onset - PRE_ROLL)


# =========================================================================== #
# Robot body: pointing + antenna postures
# =========================================================================== #
class Body:
    """All head motions end with the head level (no pitch, no roll); only yaw changes.
    If your robot's "level" looks tilted, set HEAD_PITCH_TRIM / HEAD_ROLL_TRIM in postures.py."""

    def __init__(self, mini):
        self.mini = mini
        from reachy_mini.utils import create_head_pose
        self._create = create_head_pose

    def pose(self, roll=0.0, pitch=0.0, yaw=0.0):
        return self._create(roll=roll + postures.HEAD_ROLL_TRIM, pitch=pitch + postures.HEAD_PITCH_TRIM, yaw=yaw)

    def current_yaw(self):
        R = self.mini.get_current_head_pose()[:3, :3]
        return math.degrees(math.atan2(R[1, 0], R[0, 0]))

    def neutral(self, duration=1.0):
        self._safe(lambda: self.mini.goto_target(head=self.pose(), antennas=np.deg2rad([0, 0]),
                                                 body_yaw=0.0, duration=duration))

    def listening(self):
        """Teach mode 'I'm listening' pose: antennas straight up, head level."""
        self._safe(lambda: self.mini.goto_target(head=self.pose(), antennas=np.deg2rad([0, 0]),
                                                 duration=0.6))

    def got_it(self):
        """Small nod, back to level."""
        self._safe(lambda: [self.mini.goto_target(head=self.pose(pitch=10), duration=0.25),
                            self.mini.goto_target(head=self.pose(), duration=0.25)])

    def point_to(self, angle_rad, duration=0.7):
        """Turn toward a DoA angle (0 = left, pi/2 = front, pi = right), head level."""
        x, y = math.sin(angle_rad), math.cos(angle_rad)  # head frame: x forward, y left (mics are in the head)
        R = self.mini.get_current_head_pose()[:3, :3]
        p = R @ np.array([x, y, 0.0])
        yaw = math.degrees(math.atan2(p[1], p[0]))  # direction in the world, ignoring any tilt
        self._safe(lambda: self.mini.goto_target(head=self.pose(yaw=yaw), duration=duration, body_yaw=0.0))

    def react(self, label, known):
        frames = postures.POSTURES.get(label, postures.DEFAULT) if known else postures.UNKNOWN
        # quick head gesture where we are looking, then back to level
        yaw = self.current_yaw()
        g = self.pose(yaw=yaw, roll=postures.HEAD_ROLL_UNKNOWN) if not known \
            else self.pose(yaw=yaw, pitch=postures.HEAD_PITCH_ALERT)
        level = self.pose(yaw=yaw)
        self._safe(lambda: [self.mini.goto_target(head=g, duration=0.25, body_yaw=None),
                            self.mini.goto_target(head=level, duration=0.3, body_yaw=None)])
        # antenna frames also name the level head pose: with head=None the robot would keep
        # whatever (still moving, slightly tilted) pose it measures at that moment
        for r_deg, l_deg, dur in frames:
            self._safe(lambda r=r_deg, l=l_deg, d=dur: self.mini.goto_target(
                head=level, antennas=np.deg2rad([r, l]), duration=max(0.05, d), body_yaw=None))
        self._safe(lambda: self.mini.goto_target(head=level, duration=0.2, body_yaw=None))

    @staticmethod
    def _safe(fn):
        try:
            fn()
        except Exception as e:  # noqa: BLE001  (e.g. MoveBusyError when the dashboard is moving it)
            print(f"   [motion skipped: {type(e).__name__}: {e}]")


# =========================================================================== #
# Wristband / dashboard notification (step 4 will implement the receiver)
# =========================================================================== #
def notify(url, label, direction, score):
    if not url:
        return

    def _send():
        try:
            requests.get(f"{url.rstrip('/')}/alert",
                         params={"sound": label, "dir": direction, "score": f"{score:.2f}"}, timeout=1.5)
            print(f"[wrist] sent {label} -> ok")
        except Exception as e:  # noqa: BLE001
            print(f"[wrist] could not reach {url}: {type(e).__name__}. Is the Mac on the same Wi-Fi as the wristband?")

    threading.Thread(target=_send, daemon=True).start()


# =========================================================================== #
# Commands
# =========================================================================== #
class Session:
    """Opens whatever the command needs: robot or laptop mic, DoA, model."""

    def __init__(self, args, need_model=True, need_audio=True):
        self.args = args
        self.mini = None
        self.body = None
        self.doa = None
        self.audio = None
        self.model = SoundModel(with_hints=not getattr(args, "no_hints", False)) if need_model else None
        self._ctx = None
        if not args.laptop_mic or not args.no_robot:
            from reachy_mini import ReachyMini
            self._ctx = ReachyMini()
            self.mini = self._ctx.__enter__()
            self.body = Body(self.mini)
        if need_audio:
            if args.laptop_mic:
                self.audio = LaptopAudio().start()
            else:
                self.audio = ReachyAudio(self.mini).start()
            if self.mini is not None and not args.laptop_mic:
                self.doa = DoaReader(robot_host(self.mini)).start()

    def close(self):
        if self.audio:
            self.audio.stop()
        if self.doa:
            self.doa.stop()
        if self._ctx:
            self._ctx.__exit__(None, None, None)


def _mirror(word):
    return {"left": "right", "right": "left"}.get(word, word)


def parse_place(v):
    if v is None:
        return None
    # Reachy's point of view (0 = Reachy's left). "my-..." = yours when you face Reachy.
    named = {"left": 10.0, "front-left": 45.0, "front": 90.0, "front-right": 135.0, "right": 170.0,
             "my-left": 170.0, "my-front-left": 135.0, "my-front-right": 45.0, "my-right": 10.0}
    if v in named:
        return named[v]
    return max(0.0, min(180.0, float(v)))


def cmd_teach(args):
    label = args.label.strip().lower().replace(" ", "_")
    lib = Library()
    if args.place is not None:
        lib.set_place(label, parse_place(args.place))
        pd = parse_place(args.place)
        print(f"'{label}' has a fixed place: {pd:.0f} deg = Reachy's {direction_word(math.radians(pd))} "
              f"(your {_mirror(direction_word(math.radians(pd)))} when you face it). Reachy will always turn there.")
    if args.wav:  # learn from files, no robot needed
        model = SoundModel(with_hints=False)
        lib.check_kind(model.kind)
        for f in args.wav:
            clip = read_wav_mono16k(f)
            emb = model.embed(clip)
            _report_teach(lib, label, emb)
            lib.add(label, emb, clip)
        print(f"Learned '{label}' from {len(args.wav)} file(s).")
        return

    s = Session(args)
    try:
        lib.check_kind(s.model.kind)
        det = OnsetDetector(s.audio.ring, trigger_db=args.trigger_db)
        print(f"\nTEACH '{label}'. Measuring background for 2 s - stay quiet ...")
        if s.body:
            s.body.listening()
        det.wait(timeout=2.0)
        print(f"Background: {det.floor():.1f} dB\n")
        n_ok = 0
        while n_ok < args.n:
            print(f"[{n_ok + 1}/{args.n}] Make the '{label}' sound now (waiting up to 30 s) ...")
            hit = det.wait(timeout=30)
            if hit is None:
                print("   nothing heard - try louder or closer (or lower --trigger-db)")
                continue
            t_on, lvl, fl = hit
            clip = det.capture(t_on)
            emb = s.model.embed(clip)
            _report_teach(lib, label, emb)
            lib.add(label, emb, clip)
            n_ok += 1
            where = ""
            if s.doa is not None:
                ang, info = s.doa.estimate_event(t_on, t_on + CLIP_AFTER)
                if ang is not None and info["confident"]:
                    lib.add_doa_example(label, math.degrees(ang))
                    where = f", heard from Reachy's {direction_word(ang)} ({math.degrees(ang):.0f} deg)"
                else:
                    where = ", direction unclear"
            print(f"   got it ({lvl:.0f} dB, background {fl:.0f} dB{where})")
            if s.body:
                s.body.got_it()
            det.settle(1.5)
        print(f"\nDone. Reachy knows '{label}' from {len(lib.data.get(label, []))} examples.")
        if lib.place(label) is None:
            lp = lib.learned(label)
            if lp is not None:
                print(f"Learned its place: {math.degrees(lp):.0f} deg (Reachy's {direction_word(lp)}). "
                      "Used when the live direction is unsure.")
            elif s.doa is not None:
                print("No stable place learned (directions disagreed) - live direction only. "
                      f"For a fixed source use: python ears.py place {label} <where>")
        if s.body:
            s.body.neutral()
    finally:
        s.close()


def _report_teach(lib, label, emb):
    ranked = lib.scores(emb)
    if ranked:
        txt = ", ".join(f"{lab} {sc:.2f}" for lab, sc in ranked[:3])
        print(f"   similarity to known sounds: {txt}")
        other = [(lab, sc) for lab, sc in ranked if lab != label]
        if other and other[0][1] > THRESHOLD:
            print(f"   [!] this sounds a lot like '{other[0][0]}' ({other[0][1]:.2f}). "
                  "The two may get confused - use more examples of both.")


def cmd_list(args):  # noqa: ARG001
    lib = Library()
    if not lib.data:
        print("Nothing taught yet. Try: python ears.py teach doorbell")
        return
    labels = list(lib.data)
    print("\nTaught sounds:")
    for lab in labels:
        pl = lib.meta.get(lab, {}).get("place_deg")
        lp = lib.meta.get(lab, {}).get("learned_place_deg")
        if pl is not None:
            where = f"fixed place {pl:.0f} deg (Reachy's {direction_word(math.radians(pl))})"
        elif lp is not None:
            where = f"live direction, learned place {lp:.0f} deg (Reachy's {direction_word(math.radians(lp))})"
        else:
            where = "live direction"
        print(f"  {lab:14s} {len(lib.data[lab])} examples   {where}")
    print("\nSimilarity (within a sound should be HIGH, between sounds LOW):")
    print(" " * 16 + "".join(f"{lab[:9]:>10s}" for lab in labels))
    within = []
    between = []
    for a in labels:
        row = f"  {a[:13]:14s}"
        for b in labels:
            m = lib.data[a] @ lib.data[b].T
            if a == b:
                v = m[~np.eye(len(m), dtype=bool)]
                val = float(v.mean()) if v.size else float("nan")
                if v.size:
                    within.append(float(v.min()))
            else:
                val = float(m.max())
                between.append(val)
            row += f"{val:10.2f}"
        print(row)
    if within and between:
        lo, hi = min(within), max(between)
        print(f"\nLowest same-sound similarity : {lo:.2f}")
        print(f"Highest cross-sound similarity: {hi:.2f}")
        if lo > hi:
            print(f"Suggested --threshold: about {(lo + hi) / 2:.2f}")
        else:
            print("Some sounds overlap - add examples, or merge/rename sounds that are really the same.")


def cmd_rebuild(args):  # noqa: ARG001
    """Recompute every fingerprint from the saved .wav clips (after a model change)."""
    model = SoundModel()
    n = 0
    for d in sorted(p for p in SOUNDS.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for w in sorted(d.glob("*.wav")):
            np.save(w.with_suffix(".npy"), model.embed(read_wav_mono16k(w)).astype(np.float32))
            n += 1
    (SOUNDS / "_model.txt").write_text(model.kind)
    print(f"Rebuilt {n} fingerprints with {model.kind}.")


def cmd_place(args):
    lib = Library()
    if args.label not in lib.data:
        print(f"No sound called '{args.label}'. Teach it first.")
        return
    if args.where == "live":
        lib.set_place(args.label, None)
        print(f"'{args.label}' now uses the live direction.")
    else:
        lib.set_place(args.label, parse_place(args.where))
        print(f"'{args.label}' fixed place: {parse_place(args.where):.0f} deg")


def cmd_forget(args):
    d = SOUNDS / args.label
    if not d.exists():
        print(f"No sound called '{args.label}'.")
        return
    shutil.rmtree(d)
    print(f"Forgot '{args.label}'.")


def cmd_fake(args):
    angle = {"left": 0.15, "front": math.pi / 2, "right": math.pi - 0.15}[args.direction]
    from reachy_mini import ReachyMini
    with ReachyMini() as mini:
        body = Body(mini)
        known = args.label != "unknown"
        _announce(args.label, f"Reachy's {args.direction}", 1.0, [], None)
        notify(args.wrist, args.label, args.direction, 1.0)
        body.point_to(angle)
        body.react(args.label, known)
        time.sleep(postures.HOLD_SEC)
        body.neutral()


def _announce(label, direction, score, ranked, hint):
    bar = "=" * 46
    print(f"\n{bar}\n  {label.upper():14s} from {direction}  (match {score:.2f})")
    if ranked:
        print("  candidates: " + ", ".join(f"{lab} {sc:.2f}" for lab, sc in ranked[:3]))
    if hint:
        print("  sounds like: " + ", ".join(f"{n} ({p:.2f})" for n, p in hint))
    print(bar, flush=True)


def _snapshot(dash, ev_id, label):
    """Keep what Reachy sees right after turning to the sound (shown in the phone app)."""
    if not dash or not dash.cam or ev_id is None:
        return
    t_req = time.time()

    def _go():
        j = dash.cam.frame_after(t_req + 0.1)
        if not j:
            return
        dash.attach_snap(ev_id, j)
        try:
            d = RESULTS / "snaps"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{time.strftime('%Y%m%d_%H%M%S')}_{label}.jpg").write_bytes(j)
        except OSError:
            pass

    threading.Thread(target=_go, daemon=True).start()


LOOK_ANGLES = {"left": 0.15, "front-left": math.pi / 4, "front": math.pi / 2,
               "front-right": 3 * math.pi / 4, "right": math.pi - 0.15}


def _remote_look(body, where, dash):
    """Phone buttons: point the head (and camera) somewhere, or sweep the room."""
    if dash:
        dash.status = f"looking {where} (phone)"
    if where == "home":
        body.neutral(duration=0.8)
    elif where == "up":
        body._safe(lambda: body.mini.goto_target(head=body.pose(pitch=-20), duration=0.6, body_yaw=None))
    elif where == "sweep":
        for k in ("left", "front-left", "front", "front-right", "right", "front"):
            body.point_to(LOOK_ANGLES[k], duration=0.9)
            time.sleep(0.6)
    elif where in LOOK_ANGLES:
        body.point_to(LOOK_ANGLES[where], duration=0.8)
    if dash:
        dash.status = "listening"


def cmd_run(args):
    lib = Library()
    if not lib.data:
        print("[warn] nothing taught yet - every sound will be 'unknown'. Run: python ears.py teach doorbell")
    s = Session(args)
    lib.check_kind(s.model.kind)
    RESULTS.mkdir(exist_ok=True)
    log_path = RESULTS / "events.csv"
    if log_path.exists() and "source" not in log_path.read_text().split("\n", 1)[0]:
        log_path.rename(RESULTS / f"events_old_{time.strftime('%H%M%S')}.csv")  # old column layout
    new_log = not log_path.exists()
    logf = open(log_path, "a", newline="")
    log = csv.writer(logf)
    if new_log:
        log.writerow(["time", "label", "score", "direction", "doa_deg", "level_db", "hint",
                      "source", "live_deg", "fresh_readings", "spread_deg"])
    dash = None
    if not args.no_dashboard:
        import dashboard
        dash = dashboard.State()
        dash.known = list(lib.data)
        port = None
        for cand in range(args.port, args.port + 20):  # skip ports other programs already use
            try:
                dashboard.start(dash, cand)
                port = cand
                break
            except OSError:
                continue
        if port:
            ip = dashboard.lan_ip()
            print(f"\n>>> Dashboard: http://localhost:{port}   (Pi / other devices: http://{ip}:{port})")
            print(f">>> Phone app: http://{ip}:{port}/phone   (phone on the same Wi-Fi)\n")
            if s.mini is not None and not args.no_camera:
                from common import ReachyCamera
                dash.cam = ReachyCamera(s.mini).start()
            elif args.webcam:
                from common import LaptopCamera
                dash.cam = LaptopCamera().start()
            if dash.cam is not None and dash.cam.error:
                print(f"[warn] camera: {dash.cam.error}")
            # Sign to Speech (second mode in the touchscreen menu)
            import signs
            voice = signs.Voice(None if args.voice == "mac" else s.mini, out=args.voice,
                                on_speak=signs.antenna_talk(s.body) if s.body else None)
            dash.sign["available"] = dash.cam is not None
            signs.SignEngine(dash, dash.cam, s.body, voice).start()
            # Live Captions (third mode; also shown in Sign to Speech)
            if not args.no_captions:
                import captions
                dash.captioner = captions.Captioner(dash, s.audio.ring, voice, model_size=args.stt_model,
                                                    language=args.stt_lang)
                dash.captioner.wrist = args.wrist
                dash.captioner.start()
            dash.mode = args.mode
        else:
            print("[warn] dashboard not started: no free port")
            dash = None
    try:
        det = OnsetDetector(s.audio.ring, trigger_db=args.trigger_db)
        if dash:
            det.manual = dash.manual

            def _lvl(v):
                dash.level_db = v
            det.on_level = _lvl
            dash.status = "listening"
        if s.body:
            s.body.neutral()
        print("\nSOUND POINTER running. Known sounds: " + (", ".join(lib.data) or "none")
              + f".  Threshold {args.threshold:.2f}.  Ctrl+C to stop.\n")
        det.wait(timeout=2.0)  # learn the background
        while True:
            try:
                hit = det.wait()
                if hit is None:
                    continue
                if isinstance(hit, dict) and "mode" in hit:  # touchscreen menu switched mode
                    print(f"\n[mode] {dict(sound='Sound Pointer', sign='Sign to Speech', captions='Live Captions')[hit['mode']]}")
                    if hit["mode"] == "sound" and s.body:
                        s.body.neutral(duration=0.8)
                    det.settle(1.0)
                    continue
                if dash and dash.mode != "sound":  # Sign to Speech is running: ignore sounds
                    continue
                if isinstance(hit, dict) and "look" in hit:  # phone: "look there" buttons
                    if s.body:
                        _remote_look(s.body, hit["look"], dash)
                    det.settle(0.3)
                    continue
                if isinstance(hit, dict):  # demo button on the dashboard
                    label, dword = hit["label"], hit["dir"]
                    angle = {"left": 0.15, "front": math.pi / 2, "right": math.pi - 0.15}.get(dword)
                    _announce(label, f"Reachy's {dword} [demo button]", 1.0, [], None)
                    ev_id = dash.add_event(label, dword, 1.0, "demo button", None if angle is None else math.degrees(angle))
                    notify(args.wrist, label, dword, 1.0)
                    if s.body:
                        dash.status = "reacting"
                        if angle is not None:
                            s.body.point_to(angle)
                        _snapshot(dash, ev_id, label)
                        s.body.react(label, label != "unknown")
                        time.sleep(postures.HOLD_SEC)
                        s.body.neutral(duration=0.8)
                        dash.status = "listening"
                    det.settle(0.5)
                    continue
                t_on, lvl, fl = hit
                clip = det.capture(t_on)
                live, dinfo = s.doa.estimate_event(t_on, t_on + CLIP_AFTER) if s.doa else (None, {})
                emb = s.model.embed(clip)
                label, score, ranked = lib.classify(emb, args.threshold)
                known = label != "unknown"
                classes = s.model.hint(clip, k=10) if not known else []
                if not known:
                    b_name, b_score = builtin_sound(classes)
                    if b_name is not None:  # not taught (or not matching), but YAMNet is sure what it is
                        label, score, known = b_name, b_score, True
                        print(f"[sound] recognised by YAMNet: {classes[0][0]} -> {b_name} ({b_score:.2f})")
                    elif is_speech(classes) and not args.alert_speech:
                        print(f"[sound] ignored: people talking ({classes[0][0]} {classes[0][1]:.2f})")
                        det.settle(0.5)
                        continue
                # Where to look, best source first:
                #  1. a fixed place set by you (knock = door; the chip can't localise bangs)
                #  2. the live direction, if the chip was confident
                #  3. the place learned while teaching
                #  4. the live direction anyway (best guess), or nowhere
                fixed = lib.place(label) if known else None
                learned = lib.learned(label) if known else None
                if fixed is not None:
                    angle, src = fixed, "its place"
                elif live is not None and dinfo.get("confident"):
                    angle, src = live, "heard"
                elif learned is not None:
                    angle, src = learned, "learned place"
                elif live is not None:
                    angle, src = live, "heard, unsure"
                else:
                    angle, src = None, "no direction"
                hint = classes[:2] if label == "unknown" else None
                direction = direction_word(angle)
                _announce(label, f"Reachy's {direction} [{src}]", score, ranked, hint)
                log.writerow([time.strftime("%H:%M:%S"), label, f"{score:.3f}", direction,
                              "" if angle is None else f"{math.degrees(angle):.0f}", f"{lvl:.1f}",
                              json.dumps(hint) if hint else "", src,
                              "" if live is None else f"{math.degrees(live):.0f}",
                              dinfo.get("n_fresh", ""),
                              "" if dinfo.get("spread_deg") is None else f"{dinfo['spread_deg']:.0f}"])
                logf.flush()
                if args.save_clips:
                    d = RESULTS / "clips"
                    d.mkdir(exist_ok=True)
                    write_wav(d / f"{time.strftime('%H%M%S')}_{label}.wav", clip)
                notify(args.wrist, label, direction, score)
                ev_id = None
                if dash:
                    ev_id = dash.add_event(label, direction if angle is not None else "", score, src,
                                           None if angle is None else math.degrees(angle))
                    dash.status = "reacting"
                if s.body:
                    if angle is not None:
                        s.body.point_to(angle)
                    _snapshot(dash, ev_id, label)
                    s.body.react(label, known)
                    time.sleep(postures.HOLD_SEC)
                    s.body.neutral(duration=0.8)
                det.settle(COOLDOWN)
                if dash:
                    dash.status = "listening"
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001  (one bad event must not stop the demo)
                print(f"[error] {type(e).__name__}: {e}  -- carrying on")
                if dash:
                    dash.status = "listening"
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        logf.close()
        if s.body:
            s.body.neutral()
        s.close()


def main():
    ap = argparse.ArgumentParser(description="Sound Pointer: Reachy learns your home sounds.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common_opts(p):
        p.add_argument("--laptop-mic", action="store_true", help="use the computer's microphone")
        p.add_argument("--no-robot", action="store_true", help="with --laptop-mic: don't connect to Reachy")
        p.add_argument("--trigger-db", type=float, default=TRIGGER_DB)
        p.add_argument("--no-hints", action="store_true", help="skip the AudioSet name hints")

    p = sub.add_parser("teach")
    p.add_argument("label")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--wav", nargs="*")
    p.add_argument("--place", help="fixed home: left/front/right (Reachy's view), my-left/my-right (yours, facing it), or degrees")
    common_opts(p)

    p = sub.add_parser("run")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--wrist", default=os.environ.get("WRIST_URL", ""),
                   help="wristband address, e.g. http://192.168.1.50")
    p.add_argument("--save-clips", action="store_true", help="keep every detected clip in results/clips")
    p.add_argument("--alert-speech", action="store_true",
                   help="also alert for people talking (default: ignored, use Live Captions for speech)")
    p.add_argument("--port", type=int, default=8765, help="dashboard port (open http://localhost:PORT)")
    p.add_argument("--no-dashboard", action="store_true")
    p.add_argument("--no-camera", action="store_true", help="don't use the camera (phone app shows no pictures)")
    p.add_argument("--mode", choices=["sound", "sign", "captions"], default="sound",
                   help="mode at start (switch on the touchscreen)")
    p.add_argument("--stt-model", default="base", help="Whisper model for captions: tiny, base, small, medium")
    p.add_argument("--stt-lang", default="auto", help="captions language: auto, en, de, ...")
    p.add_argument("--no-captions", action="store_true", help="don't load speech-to-text")
    p.add_argument("--voice", choices=["reachy", "mac"], default="reachy", help="speak through Reachy's or the Mac's speaker")
    p.add_argument("--webcam", action="store_true", help="use the Mac webcam (with --no-robot, to test Sign to Speech)")
    common_opts(p)

    sub.add_parser("list")
    sub.add_parser("rebuild")

    p = sub.add_parser("place")
    p.add_argument("label")
    p.add_argument("where", help="left/front/right (Reachy's view), my-left/my-right (facing it), degrees (0=Reachy's left), or 'live'")

    p = sub.add_parser("forget")
    p.add_argument("label")

    p = sub.add_parser("fake")
    p.add_argument("label")
    p.add_argument("direction", choices=["left", "front", "right"])
    p.add_argument("--wrist", default=os.environ.get("WRIST_URL", ""))

    args = ap.parse_args()
    {"teach": cmd_teach, "run": cmd_run, "list": cmd_list, "forget": cmd_forget, "fake": cmd_fake,
     "place": cmd_place, "rebuild": cmd_rebuild}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
