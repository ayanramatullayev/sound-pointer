"""Sign to Speech: Reachy watches a signer, recognises signs it was taught, and says them.

How it works
  1. MediaPipe Hand Landmarker finds up to 2 hands in each camera frame (21 points each).
  2. Each frame becomes a feature vector: hand shape (points relative to the wrist,
     scaled by hand size) + where the wrist is in the picture.
  3. A sign = one "segment": it starts when a hand comes up, and ends when the hands
     drop / leave the picture, or when the hand is held still (static signs, letters).
  4. The segment is resampled to 16 frames and compared to the signs you taught
     (nearest neighbour with dynamic time warping, so speed doesn't matter much).
  5. A match is shown on the touchscreen and spoken by Reachy (macOS 'say' voice,
     played through Reachy's speaker).

Two sources of signs, combined:
  * BUILT-IN: 250 everyday ASL signs from the winning model of Google's Kaggle
    "Isolated Sign Language Recognition" contest (MIT licence, hf.co/sign/kaggle-asl-signs-1st-place).
    It needs face + body + hand points per frame (543 points), so face and pose
    trackers run too.
  * YOUR SIGNS: words you teach on the touchscreen (5 examples each), for words the
    built-in model doesn't know (help, bathroom, your name...) or gets wrong.
    A good match with one of your signs wins over the built-in guess.
Still not full ASL translation (no grammar, isolated signs only).

Used by ears.py run (mode "Sign to Speech" in the touchscreen menu).
"""

import json
from collections import deque
import math
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIGNS_DIR = HERE / "models" / "signs"
HAND_MODEL = HERE / "models" / "hand_landmarker.task"
HAND_MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "https://huggingface.co/spaces/HuggingFace-SK/Sign-Language-Interpreter/resolve/main/hand_landmarker.task",
    "https://huggingface.co/the-main-method/NSL-Model-Alpha/resolve/main/hand_landmarker.task",
]

FACE_MODEL = HERE / "models" / "face_landmarker.task"
FACE_MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task",
]
POSE_MODEL = HERE / "models" / "pose_landmarker_lite.task"
POSE_MODEL_URLS = [
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "https://huggingface.co/AndorML/Public/resolve/main/pose_landmarker_lite.task",
]
ASL_DIR = HERE / "models" / "asl250"
ASL_REPO = "https://huggingface.co/sign/kaggle-asl-signs-1st-place/resolve/main/"
ASL_MODEL = ASL_DIR / "model.tflite"
ASL_LABELS = ASL_DIR / "sign_to_prediction_index_map.json"
# how built-in labels are said / shown (the rest: as they are)
ASL_SAY = {"thankyou": "thank you", "callonphone": "call on the phone", "frenchfries": "french fries",
           "minemy": "my", "hesheit": "he", "weus": "we", "haveto": "have to", "glasswindow": "window",
           "icecream": "ice cream", "shhh": "shh", "owie": "ouch", "TV": "TV", "bye": "bye bye"}

# ---- tuning ---------------------------------------------------------------- #
N_FRAMES = 16          # every sign is resampled to this many frames
REST_Y = 0.92          # a wrist below this (0 = top, 1 = bottom of picture) counts as "hands down"
END_GAP = 0.45         # s without active hands -> the sign is finished
HOLD_SEC = 0.7         # s of holding still -> the sign is finished (static signs / letters)
HOLD_STD = 0.45        # hand "still" = features vary less than this over ~0.5 s
REARM_DIST = 1.2       # movement needed before a new sign can start after a hold
MIN_SEC = 0.25         # shorter segments are ignored
MAX_SEC = 4.0          # longer segments are cut
MATCH_MIN = 0.35       # minimum score to accept one of YOUR signs (0..1)
TAUGHT_STRONG = 0.5    # your sign at least this good -> it wins over the built-in model
BUILTIN_MIN = 0.35     # minimum probability to accept a BUILT-IN sign
BUILTIN_FPS = 30.0     # the contest videos were ~30 fps: our frames are resampled to this
# Built-in words the model guesses when a hand is only raised or moving low in Reachy's
# picture (about half of all clips on 5 Dec): never accepted. Remove a word here to allow it.
BUILTIN_SKIP = {"airplane", "arm"}
SAVE_CLIPS = True      # save every sign's landmarks to results/sign_clips (for tuning)
PRE_ROLL = 6           # frames before the hands came up, given to the built-in model
SENTENCE_GAP = 2.5     # s after the last sign -> "whole sentence" mode speaks
SENTENCE_KEEP = 12.0   # s after the last sign -> the sentence moves to the history
SCALE_MIN = 0.2        # floor for the score scale (very consistent examples)
POS_W = 1.5            # weight of where the hand is (vs. its shape)
PRESENT_W = 2.0        # weight of "this hand is there / not there"

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
                    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def clean_word(w):
    w = "".join(c if c.isalnum() else "_" for c in w.strip().lower())
    return "_".join(p for p in w.split("_") if p)[:40]


def spoken(word):
    return word.replace("_", " ")


# =========================================================================== #
# Features
# =========================================================================== #
def _hand_vec(pts, aspect):
    """pts: (21, 3) normalised landmarks -> 66 values (shape 63 + wrist position 2 + present 1)."""
    p = np.array(pts, dtype=np.float32).copy()
    p[:, 0] *= aspect  # make x and y the same unit (picture height)
    p[:, 2] *= aspect
    wrist = p[0].copy()
    size = float(np.linalg.norm(p[9, :2] - p[0, :2])) + 1e-6
    shape = ((p - wrist) / size).ravel()
    pos = np.array([(wrist[0] - 0.5 * aspect) / 0.5, (wrist[1] - 0.5) / 0.5], np.float32) * POS_W
    return np.concatenate([shape, pos, [PRESENT_W]]).astype(np.float32)


FEAT_DIM = 2 * 66


def frame_features(hands, width, height):
    """hands: list of (21,3) arrays. Returns (feature vector, active)."""
    aspect = width / float(height)
    hands = [h for h in hands if h is not None]
    active = any(h[0][1] < REST_Y for h in hands)
    hands = sorted(hands, key=lambda h: h[0][0])[:2]  # left-to-right in the picture
    if len(hands) == 1:
        hands = [hands[0], None]
    vec = np.zeros(FEAT_DIM, np.float32)
    for i, h in enumerate(hands[:2]):
        if h is not None:
            vec[i * 66:(i + 1) * 66] = _hand_vec(h, aspect)
    return vec, active


def resample(seq, n=N_FRAMES):
    seq = np.asarray(seq, np.float32)
    if len(seq) == 1:
        return np.repeat(seq, n, axis=0)
    src = np.linspace(0, len(seq) - 1, n)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, len(seq) - 1)
    w = (src - lo)[:, None]
    return (seq[lo] * (1 - w) + seq[hi] * w).astype(np.float32)


def dtw(a, b, band=4):
    """Dynamic time warping distance between two (N, F) sequences (mean per step)."""
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    n, m = cost.shape
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            D[i, j] = cost[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return float(D[n, m] / (n + m))


# =========================================================================== #
# Taught signs
# =========================================================================== #
class SignLibrary:
    def __init__(self, root=None):
        self.root = Path(root or SIGNS_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.reload()

    def reload(self):
        self.data = {}
        for d in sorted(self.root.iterdir()):
            if d.is_dir():
                ex = [np.load(f) for f in sorted(d.glob("*.npy"))]
                ex = [e for e in ex if e.shape == (N_FRAMES, FEAT_DIM)]
                if ex:
                    self.data[d.name] = ex
        self.scale = self._scale()

    def _scale(self):
        """Typical distance between two examples of the same sign (sets the score scale)."""
        ds = []
        for ex in self.data.values():
            for i in range(len(ex)):
                for j in range(i + 1, len(ex)):
                    ds.append(dtw(ex[i], ex[j]))
        return max(float(np.median(ds)), SCALE_MIN) if ds else 1.0

    def add(self, word, seq):
        d = self.root / word
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{time.strftime('%Y%m%d-%H%M%S')}-{int(time.time() * 1000) % 1000:03d}.npy",
                resample(seq))

    def forget(self, word):
        d = self.root / word
        if d.exists():
            shutil.rmtree(d)
        self.reload()

    def counts(self):
        return {w: len(ex) for w, ex in self.data.items()}

    def classify(self, seq, min_score=MATCH_MIN):
        """Returns (word or None, score 0..1, [(word, score), ...])."""
        if not self.data:
            return None, 0.0, []
        x = resample(seq)
        best = {}
        for w, ex in self.data.items():
            d = min(dtw(x, e) for e in ex)
            best[w] = math.exp(-0.6 * d / self.scale)
        ranked = sorted(best.items(), key=lambda t: -t[1])
        w, s = ranked[0]
        return (w if s >= min_score else None), s, ranked


# =========================================================================== #
# Hand tracking (MediaPipe)
# =========================================================================== #
def _ensure(path, urls, min_bytes=1_000_000, what="model"):
    path = Path(path)
    if path.exists() and path.stat().st_size >= min_bytes:
        return path
    import requests
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            print(f"[signs] downloading {what} from {url.split('/')[2]} ...")
            r = requests.get(url, timeout=90)
            if r.status_code == 200 and len(r.content) >= min_bytes:
                path.write_bytes(r.content)
                return path
            errors.append(f"{url.split('/')[2]}: HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{url.split('/')[2]}: {type(e).__name__}")
    raise RuntimeError(f"could not download the {what} (" + "; ".join(errors) + f"). Put {path.name} into {path.parent}")


def ensure_hand_model():
    return _ensure(HAND_MODEL, HAND_MODEL_URLS, what="hand model")


class HandTracker:
    """Hands always; face + body (pose) too when the built-in signs are on."""

    def __init__(self):
        try:
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
        except ImportError as e:
            raise RuntimeError("mediapipe is not installed. Run: pip install mediapipe") from e
        self.mp, self.vision, self.BaseOptions = mp, vision, BaseOptions
        opts = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
        self.det = vision.HandLandmarker.create_from_options(opts)
        self.face = None
        self.pose = None
        self.t0 = time.monotonic()
        self.last_ts = -1

    def enable_body(self):
        """Load face + pose trackers (needed by the built-in signs)."""
        if self.face is not None:
            return
        v, B = self.vision, self.BaseOptions
        face = _ensure(FACE_MODEL, FACE_MODEL_URLS, what="face model")
        pose = _ensure(POSE_MODEL, POSE_MODEL_URLS, what="body model")
        self.pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
            base_options=B(model_asset_path=str(pose)), running_mode=v.RunningMode.VIDEO, num_poses=1))
        self.face = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=B(model_asset_path=str(face)), running_mode=v.RunningMode.VIDEO, num_faces=1))

    def detect(self, frame_bgr, body=False):
        """Returns {"hands": [(21,3)...], "labels": ["Left"/"Right"...], "face": (468,3)|None, "pose": (33,3)|None}."""
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self.t0) * 1000)
        if ts <= self.last_ts:
            ts = self.last_ts + 1
        self.last_ts = ts
        res = self.det.detect_for_video(img, ts)
        out = {"hands": [np.array([[p.x, p.y, p.z] for p in hand], np.float32) for hand in (res.hand_landmarks or [])],
               "labels": [(h[0].category_name if h else "") for h in (res.handedness or [])],
               "face": None, "pose": None}
        if body and self.face is not None:
            fr = self.face.detect_for_video(img, ts)
            if fr.face_landmarks:
                out["face"] = np.array([[p.x, p.y, p.z] for p in fr.face_landmarks[0][:468]], np.float32)
            pr = self.pose.detect_for_video(img, ts)
            if pr.pose_landmarks:
                out["pose"] = np.array([[p.x, p.y, p.z] for p in pr.pose_landmarks[0]], np.float32)
        return out


# =========================================================================== #
# Built-in signs (Kaggle ASL Signs winner, 250 signs)
# =========================================================================== #
def framing_hint(det):
    """Tip for the signer so the built-in model sees what it was trained on (head to waist,
    like a phone video). Empty string = framing is fine."""
    face, pose = det.get("face"), det.get("pose")
    if pose is None:
        return "" if face is not None else "Stand in front of Reachy"
    nose_y = float(pose[0, 1])
    shoulders = abs(float(pose[11, 0] - pose[12, 0]))
    sh_y = float((pose[11, 1] + pose[12, 1]) / 2)
    if nose_y < 0.08 or shoulders > 0.6 or sh_y > 0.95:
        return "Step back a little: Reachy should see your head and chest"
    if shoulders < 0.13:
        return "Come a bit closer"
    if face is None and not det.get("hands"):  # (a hand in front of the face is normal while signing)
        return "Face Reachy"
    return ""


def frame543(det):
    """One frame in the contest's layout: face 0-467, left hand 468-488, pose 489-521, right hand 522-542.
    Missing parts are NaN (as in the contest data). Left/right = the signer's own hands."""
    a = np.full((543, 3), np.nan, np.float32)
    face, pose = det.get("face"), det.get("pose")
    if face is not None:
        a[0:468] = face[:468]
    if pose is not None:
        a[489:522] = pose[:33]
    used = set()
    for pts, lab in zip(det.get("hands", []), det.get("labels", []) + [""] * 4):
        if pose is not None:  # nearest wrist of the body = which hand it is
            dl = float(np.linalg.norm(pts[0, :2] - pose[15, :2]))
            dr = float(np.linalg.norm(pts[0, :2] - pose[16, :2]))
            side = "L" if dl < dr else "R"
        else:  # MediaPipe's label assumes a mirrored selfie picture; Reachy's camera isn't mirrored
            side = "R" if lab == "Left" else "L"
        if side in used:
            side = "R" if side == "L" else "L"
        if side in used:
            continue
        used.add(side)
        if side == "L":
            a[468:489] = pts
        else:
            a[522:543] = pts
    return a


class BuiltinSigns:
    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        model = _ensure(ASL_MODEL, [ASL_REPO + "model.tflite"], min_bytes=1_000_000, what="ASL sign model")
        labels = _ensure(ASL_LABELS, [ASL_REPO + "sign_to_prediction_index_map.json"], min_bytes=500,
                         what="ASL sign list")
        idx = json.loads(Path(labels).read_text())
        self.labels = [None] * len(idx)
        for name, i in idx.items():
            self.labels[int(i)] = name
        self.interp = Interpreter(model_path=str(model))
        self.runner = None
        try:
            sigs = self.interp.get_signature_list()
            if sigs:
                key = "serving_default" if "serving_default" in sigs else next(iter(sigs))
                self.runner = self.interp.get_signature_runner(key)
                self.in_name = sigs[key]["inputs"][0]
        except Exception:  # noqa: BLE001
            self.runner = None

    def words(self):
        return [self.say(w) for w in self.labels]

    @staticmethod
    def say(label):
        return clean_word(ASL_SAY.get(label, label))

    @staticmethod
    def resample(extras, fps=BUILTIN_FPS):
        """extras: [(time, (543,3)), ...] -> (n,543,3) at a steady frame rate (nearest frame)."""
        ts = np.array([t for t, _ in extras])
        fr = np.stack([a for _, a in extras]).astype(np.float32)
        n = max(2, int(round((ts[-1] - ts[0]) * fps)) + 1)
        grid = np.linspace(ts[0], ts[-1], n)
        idx = np.clip(np.searchsorted(ts, grid), 0, len(ts) - 1)
        prev = np.clip(idx - 1, 0, len(ts) - 1)
        idx = np.where(np.abs(ts[prev] - grid) < np.abs(ts[idx] - grid), prev, idx)
        return fr[idx]

    def classify(self, extras):
        """extras: [(time, (543,3)), ...] -> ([(word, probability), ...] best first, variant name).
        Tries the hands as tracked and swapped (left/right), keeps the more confident one."""
        x = self.resample(extras)
        sw = x.copy()
        sw[:, 468:489], sw[:, 522:543] = x[:, 522:543], x[:, 468:489]
        best = None
        for name, v in (("normal", x), ("hands swapped", sw)):
            r = self._run(v)
            if best is None or r[0][1] > best[0][0][1]:
                best = (r, name)
        return best

    def _run(self, x):
        if self.runner is not None:
            out = self.runner(**{self.in_name: x})
            y = np.asarray(next(iter(out.values())), np.float32).reshape(-1)
        else:
            inp = self.interp.get_input_details()[0]
            self.interp.resize_tensor_input(inp["index"], x.shape)
            self.interp.allocate_tensors()
            self.interp.set_tensor(inp["index"], x)
            self.interp.invoke()
            y = np.asarray(self.interp.get_tensor(self.interp.get_output_details()[0]["index"]), np.float32).reshape(-1)
        if not (np.all(y >= 0) and abs(float(y.sum()) - 1.0) < 0.05):  # logits -> probabilities
            e = np.exp(y - y.max())
            y = e / e.sum()
        order = np.argsort(-y)[:5]
        return [(self.say(self.labels[i]), float(y[i])) for i in order]


# =========================================================================== #
# Cutting the stream of frames into signs
# =========================================================================== #
class Segmenter:
    """Cuts the stream of frames into signs.

    Start: a hand is up (wrist above REST_Y) for 2 frames.
    End:   hands down / gone for END_GAP s,  or  held still for HOLD_SEC (static signs),
           or MAX_SEC reached. After a hold, the hand must move (or drop) before the next sign.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames, self.times = [], []
        self.extras = []      # per-frame payload kept with the sign (543-point frames for the built-in model)
        self.pre = []         # payloads of the last few frames before the sign started
        self.last_extras = []
        self.recent = []  # last few features (for stillness / movement)
        self.recording = False
        self.armed = True
        self.last_active = 0.0
        self.n_active = 0

    def _still(self, n):
        if len(self.recent) < n:
            return False
        return float(np.linalg.norm(np.std(np.array(self.recent[-n:]), axis=0))) < HOLD_STD

    def _moved(self):
        return len(self.recent) >= 5 and float(np.linalg.norm(self.recent[-1] - self.recent[-5])) > REARM_DIST

    def feed(self, t, feat, active, extra=None):
        """Feed one frame. Returns a finished segment (list of features) or None.
        The matching payloads (with a few frames of pre-roll) are then in .last_extras."""
        if not active:
            self.n_active = 0
            self.recent = []
            self.armed = True  # hands down -> the next sign can start
            if self.recording:
                self.extras.append(extra)
                if t - self.last_active > END_GAP:
                    return self._finish()
            else:
                self.pre.append(extra)
                del self.pre[:-PRE_ROLL]
            return None
        self.recent.append(feat)
        del self.recent[:-12]
        self.last_active = t
        self.n_active += 1
        if not self.recording:
            if not self.armed:
                self.armed = self._moved()
                if not self.armed:
                    self.pre.append(extra)
                    del self.pre[:-PRE_ROLL]
                    return None
            if self.n_active < 2:
                self.pre.append(extra)
                del self.pre[:-PRE_ROLL]
                return None
            self.recording = True
            self.frames, self.times = [], []
            self.extras = list(self.pre)
            self.pre = []
        self.extras.append(extra)
        self.frames.append(feat)
        self.times.append(t)
        dur = t - self.times[0]
        n_hold = 8
        if dur > HOLD_SEC + 0.2 and self._still(n_hold):
            self.armed = False  # held still: finish, then wait for movement
            return self._finish(drop_last=n_hold // 2)
        if dur > MAX_SEC:
            self.armed = False
            return self._finish()
        return None

    def _finish(self, drop_last=0):
        frames, times, extras = self.frames, self.times, self.extras
        self.recording = False
        self.frames, self.times, self.extras = [], [], []
        if not times or times[-1] - times[0] < MIN_SEC or len(frames) < 4:
            return None
        if drop_last and len(frames) > drop_last + 4:  # the long still part adds nothing
            frames = frames[:-drop_last]
            extras = extras[:-drop_last]
        self.last_extras = [e for e in extras if e is not None]
        return frames


# =========================================================================== #
# Voice
# =========================================================================== #
class Voice:
    """Speaks text: macOS 'say' voice, played through Reachy's speaker (or the Mac's)."""

    def __init__(self, mini=None, out="reachy", on_speak=None):
        self.mini = mini
        self.out = out if mini is not None else "mac"
        self.on_speak = on_speak  # callback(seconds) e.g. antenna wiggle
        self.q = queue.Queue()
        self.speaking = False
        self.tmp = Path(tempfile.mkdtemp(prefix="reachy_tts_"))
        self.n = 0
        self.has_say = sys.platform == "darwin" and shutil.which("say") is not None
        threading.Thread(target=self._run, daemon=True).start()

    def say(self, text):
        if text.strip():
            self.q.put(text.strip())

    def _run(self):
        while True:
            text = self.q.get()
            self.speaking = True
            try:
                self._speak(text)
            except Exception as e:  # noqa: BLE001
                print(f"[voice] {type(e).__name__}: {e}")
            self.speaking = False

    def _speak(self, text):
        print(f"[voice] \"{text}\"")
        if not self.has_say:
            return  # no TTS here: the words are still shown on screen
        if self.out == "reachy":
            self.n += 1
            path = self.tmp / f"say_{self.n % 20}.wav"
            subprocess.run(["say", "-o", str(path), "--file-format=WAVE", "--data-format=LEI16@22050", text],
                           check=True, timeout=20)
            with wave.open(str(path)) as w:
                dur = w.getnframes() / float(w.getframerate())
            try:
                self.mini.media.play_sound(str(path))
            except Exception as e:  # noqa: BLE001
                print(f"[voice] Reachy speaker failed ({type(e).__name__}: {e}); using the Mac speaker")
                self.out = "mac"
                subprocess.run(["say", text], timeout=30)
                return
            if self.on_speak:
                threading.Thread(target=self.on_speak, args=(dur,), daemon=True).start()
            time.sleep(max(0.0, dur + 0.1))
        else:
            if self.on_speak:
                threading.Thread(target=self.on_speak, args=(0.8,), daemon=True).start()
            subprocess.run(["say", text], timeout=30)


# =========================================================================== #
# The engine (runs in its own thread inside ears.py run)
# =========================================================================== #
class SignEngine(threading.Thread):
    def __init__(self, dash, cam, body=None, voice=None):
        super().__init__(daemon=True)
        self.dash = dash
        self.cam = cam
        self.body = body
        self.voice = voice
        self.lib = SignLibrary()
        self.seg = Segmenter()
        self.tracker = None
        self.builtin = None      # BuiltinSigns, loaded when Sign to Speech opens
        self.builtin_on = True
        self.teach = None  # {"word", "n", "done"}
        self.sentence = []
        self.last_word_t = 0.0
        self.spoken_upto = 0
        self.was_on = False
        self._framing = deque(maxlen=12)
        s = dash.sign
        s["words"] = self.lib.counts()

    # ---- helpers ----
    def _set(self, **kw):
        with self.dash.lock:
            self.dash.sign.update(kw)

    def _push_history(self):
        if self.sentence:
            with self.dash.lock:
                h = self.dash.sign["history"]
                h.insert(0, {"text": " ".join(spoken(w) for w in self.sentence), "time": time.strftime("%H:%M")})
                del h[8:]
        self.sentence = []
        self.spoken_upto = 0
        self._set(sentence=[])

    def _say(self, text):
        if self.voice:
            self.voice.say(text)

    # ---- commands from the touchscreen ----
    def _command(self, cmd):
        kind = cmd[0]
        if kind == "teach":
            word, n = clean_word(cmd[1]), int(cmd[2])
            if word:
                self.teach = {"word": word, "n": max(1, min(10, n)), "done": 0}
                self.seg.reset()
                self._set(teach=dict(self.teach), status=f"teaching '{spoken(word)}'")
        elif kind == "cancel":
            self.teach = None
            self._set(teach=None, status="ready")
        elif kind == "clear":
            self._push_history()
        elif kind == "undo":
            if self.sentence:
                self.sentence.pop()
                self.spoken_upto = min(self.spoken_upto, len(self.sentence))
                self._set(sentence=list(self.sentence))
        elif kind == "speak":
            text = " ".join(spoken(w) for w in self.sentence)
            if not text:
                h = self.dash.sign["history"]
                text = h[0]["text"] if h else ""
            self._say(text)
        elif kind == "say":
            self._say(cmd[1])
        elif kind == "forget":
            self.lib.forget(clean_word(cmd[1]))
            self._set(words=self.lib.counts())
        elif kind == "speak_mode":
            self._set(speak_mode="sentence" if cmd[1] == "sentence" else "word")
        elif kind == "builtin":
            self.builtin_on = cmd[1] != "off"
            self._set(builtin_on=self.builtin_on)

    def _enter(self):
        if self.body:
            self.body.neutral(duration=0.8)
            self.body._safe(lambda: self.body.mini.goto_target(
                head=self.body.pose(), antennas=np.deg2rad([-25, 25]), duration=0.4, body_yaw=None))
        if self.tracker is None:
            self._set(status="loading hand model ...")
            try:
                self.tracker = HandTracker()
                self._set(ready=True, error=None, status="ready - sign to Reachy")
            except Exception as e:  # noqa: BLE001
                self._set(ready=False, error=str(e), status="not available")
                print(f"[signs] {e}")
        if self.tracker is not None and self.builtin is None:
            self._set(status="loading built-in ASL signs ...")
            try:
                self.tracker.enable_body()
                self.builtin = BuiltinSigns()
                self._set(builtin_ready=True, builtin_error=None, builtin_words=sorted(w for w in self.builtin.words() if w not in BUILTIN_SKIP),
                          status="ready - sign to Reachy")
                print(f"[signs] built-in ASL model ready ({len(self.builtin.labels)} signs)")
            except Exception as e:  # noqa: BLE001
                self._set(builtin_ready=False, builtin_error=str(e), status="ready - your signs only")
                print(f"[signs] built-in signs not available: {e}")
        self.seg.reset()
        self._framing.clear()
        if self.cam:
            self.cam.fps = 30  # the loop takes the newest frame as soon as it is free

    def _leave(self):
        self._push_history()
        self.teach = None
        self._set(teach=None, hands=[], active=False, framing="")
        if self.cam:
            self.cam.fps = 5

    # ---- main loop ----
    def run(self):
        last_fid = -1
        while True:
            try:
                last_fid = self._loop_once(last_fid)
            except Exception as e:  # noqa: BLE001  (keep Sign to Speech alive)
                print(f"[signs] error: {type(e).__name__}: {e}  -- carrying on")
                self.seg.reset()
                time.sleep(0.3)

    def _loop_once(self, last_fid):
        """One frame of work. Returns the id of the last frame used."""
        if True:
            try:
                while True:
                    self._command(self.dash.sign_cmds.get_nowait())
            except queue.Empty:
                pass
            on = self.dash.mode == "sign"
            if on != self.was_on:
                self.was_on = on
                (self._enter if on else self._leave)()
            if not on or self.tracker is None or self.cam is None:
                time.sleep(0.1)
                return last_fid
            got = self.cam.raw_after(last_fid, timeout=0.5)
            if got is None:
                self._set(status="no camera picture")
                return last_fid
            frame, last_fid, t = got
            use_builtin = self.builtin is not None and self.builtin_on
            try:
                det = self.tracker.detect(frame, body=use_builtin)
            except Exception as e:  # noqa: BLE001
                self._set(error=f"hand tracking: {e}")
                time.sleep(0.2)
                return last_fid
            hands = det["hands"]
            h, w = frame.shape[:2]
            feat, active = frame_features(hands, w, h)
            self._framing.append(framing_hint(det) if use_builtin else "")
            hint = max(set(self._framing), key=self._framing.count)
            if self._framing.count(hint) < 0.7 * len(self._framing):
                hint = self.dash.sign.get("framing", "")  # not clear yet: keep what is shown
            self._set(hands=[[[round(float(p[0]), 3), round(float(p[1]), 3)] for p in hd] for hd in hands],
                      active=bool(active), recording=self.seg.recording, framing=hint)
            segment = self.seg.feed(t, feat, active, (t, frame543(det)) if use_builtin else None)
            now = time.time()
            if segment is not None:
                self._on_segment(segment, now)
            self._sentence_timers(now)
            return last_fid

    def _on_segment(self, segment, now):
        if self.teach:
            self.lib.add(self.teach["word"], segment)
            self.teach["done"] += 1
            if self.body:
                self.body.got_it()
            if self.teach["done"] >= self.teach["n"]:
                word = self.teach["word"]
                self.teach = None
                self.lib.reload()
                self._set(teach=None, words=self.lib.counts(), status=f"learned '{spoken(word)}'")
                self._say(f"Learned {spoken(word)}")
            else:
                self._set(teach=dict(self.teach))
            return
        word, score, src, top = self._decide(segment, self.seg.last_extras)
        if word is None:
            self._set(last={"word": None, "score": round(score, 2), "top": top, "ts": now, "src": src})
            return
        self.sentence.append(word)
        self.last_word_t = now
        self._set(sentence=list(self.sentence),
                  last={"word": word, "score": round(score, 2), "top": top, "ts": now, "src": src})
        if self.dash.sign.get("speak_mode", "word") == "word":
            self._say(spoken(word))
            self.spoken_upto = len(self.sentence)

    def _decide(self, segment, extras):
        """Your taught signs vs the built-in model. Returns (word|None, score, source, top3)."""
        t_word, t_score, t_ranked = self.lib.classify(segment) if self.lib.data else (None, 0.0, [])
        b_ranked = []
        if self.builtin is not None and self.builtin_on and len(extras) >= 4:
            try:
                b_ranked, variant = self.builtin.classify(extras)
                self._save_clip(extras, t_ranked, b_ranked, variant)
            except Exception as e:  # noqa: BLE001
                self._set(builtin_error=f"{type(e).__name__}: {e}")
                print(f"[signs] built-in model failed: {e}")
        b_ranked = [(w, x) for w, x in b_ranked if w not in BUILTIN_SKIP]
        b_word, b_score = b_ranked[0] if b_ranked else (None, 0.0)
        print(f"[signs] yours: {[(w, round(x, 2)) for w, x in t_ranked[:2]]}  built-in: "
              f"{[(w, round(x, 2)) for w, x in b_ranked[:3]]}  ({len(extras)} frames)")
        if t_word is not None and t_score >= TAUGHT_STRONG:
            return t_word, t_score, "yours", self._top(t_ranked, b_ranked)
        if b_word is not None and b_score >= BUILTIN_MIN:
            return b_word, b_score, "built-in", self._top(t_ranked, b_ranked)
        if t_word is not None:
            return t_word, t_score, "yours", self._top(t_ranked, b_ranked)
        best = max(t_score, b_score)
        return None, best, None, self._top(t_ranked, b_ranked)

    def _save_clip(self, extras, t_ranked, b_ranked, variant):
        if not SAVE_CLIPS:
            return
        try:
            d = HERE / "results" / "sign_clips"
            d.mkdir(parents=True, exist_ok=True)
            top = b_ranked[0][0] if b_ranked else "none"
            np.savez_compressed(d / f"{time.strftime('%H%M%S')}_{top}.npz",
                                times=np.array([t for t, _ in extras]), frames=np.stack([a for _, a in extras]),
                                builtin=json.dumps(b_ranked), yours=json.dumps(t_ranked[:3]), variant=variant)
        except Exception as e:  # noqa: BLE001
            print(f"[signs] could not save clip: {e}")

    @staticmethod
    def _top(t_ranked, b_ranked):
        both = [(w, s, "yours") for w, s in t_ranked[:2]] + [(w, s, "built-in") for w, s in b_ranked[:2]]
        both.sort(key=lambda r: -r[1])
        return [[w, round(s, 2), src] for w, s, src in both[:3]]

    def _sentence_timers(self, now):
        if not self.sentence:
            return
        idle = now - self.last_word_t
        if self.dash.sign.get("speak_mode") == "sentence" and idle > SENTENCE_GAP \
                and self.spoken_upto < len(self.sentence):
            self._say(" ".join(spoken(w) for w in self.sentence[self.spoken_upto:]))
            self.spoken_upto = len(self.sentence)
        if idle > SENTENCE_KEEP and not self.teach:
            self._push_history()


def antenna_talk(body):
    """Little antenna wiggle while Reachy speaks."""
    def go(seconds):
        end = time.time() + min(seconds, 6.0)
        level = body.pose()  # keep the head level and facing the signer while talking
        k = 0
        while time.time() < end:
            a = 20 if k % 2 == 0 else -5
            body._safe(lambda a=a: body.mini.goto_target(head=level, antennas=np.deg2rad([-a, a]),
                                                         duration=0.18, body_yaw=None))
            k += 1
        body._safe(lambda: body.mini.goto_target(head=level, antennas=np.deg2rad([-25, 25]), duration=0.2,
                                                 body_yaw=None))
    return go


if __name__ == "__main__":
    print(json.dumps(SignLibrary().counts(), indent=2))
