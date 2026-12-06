"""Shared helpers: audio streaming, direction-of-arrival (DoA), WAV files, directions.

Direction convention (from the Reachy Mini SDK):
    DoA angle 0 rad = LEFT, pi/2 = FRONT (or back - the mic array is linear,
    so it can't tell front from back), pi = RIGHT.
"""

import collections
import math
import threading
import time
import wave

import numpy as np
import requests

SR = 16000  # sample rate used everywhere in this project (YAMNet needs 16 kHz)


# --------------------------------------------------------------------------- #
# Directions
# --------------------------------------------------------------------------- #
def direction_word(angle_rad):
    """Turn a DoA angle into 'left' / 'front' / 'right' (or '?')."""
    if angle_rad is None:
        return "?"
    deg = math.degrees(angle_rad)
    if deg < 60:
        return "left"
    if deg > 120:
        return "right"
    return "front"


def direction_bar(angle_rad, width=31):
    """ASCII picture of the direction: L|-----*-----|R"""
    if angle_rad is None:
        return "L|" + " " * width + "|R"
    pos = int(round((angle_rad / math.pi) * (width - 1)))
    pos = max(0, min(width - 1, pos))
    return "L|" + "-" * pos + "*" + "-" * (width - 1 - pos) + "|R"


# --------------------------------------------------------------------------- #
# Robot connection
# --------------------------------------------------------------------------- #
def robot_host(mini):
    """IP of the robot's daemon: localhost for Reachy Lite, the Wi-Fi IP for Wireless."""
    try:
        status = mini.client.get_status()
        if getattr(status, "wireless_version", False) and getattr(status, "wlan_ip", None):
            return status.wlan_ip
    except Exception as e:  # noqa: BLE001
        print(f"[warn] could not read daemon status ({e}); assuming localhost")
    return "localhost"


def is_wireless(mini):
    try:
        return bool(getattr(mini.client.get_status(), "wireless_version", False))
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- #
# Direction of arrival, read from the daemon's REST endpoint in a background thread.
# (The SDK's media.get_DoA() talks to the mic array over USB, which only works on
# the computer the mic array is plugged into. The REST endpoint works everywhere.)
# --------------------------------------------------------------------------- #
class DoaReader:
    def __init__(self, host, port=8000, rate_hz=20, keep_sec=15):
        self.url = f"http://{host}:{port}/api/state/doa"
        self.period = 1.0 / rate_hz
        self.readings = collections.deque(maxlen=int(rate_hz * keep_sec))  # (t, angle, speech)
        self.ok = None  # None = unknown yet, True = got data, False = endpoint gives nothing
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _run(self):
        session = requests.Session()
        while not self._stop.is_set():
            t0 = time.time()
            try:
                r = session.get(self.url, timeout=2.0)
                r.raise_for_status()
                data = r.json()
                if data is not None:
                    self.readings.append((time.time(), float(data["angle"]), bool(data["speech_detected"])))
                    self.ok = True
                elif self.ok is None:
                    self.ok = False
            except Exception:  # noqa: BLE001
                if self.ok is None:
                    self.ok = False
            time.sleep(max(0.0, self.period - (time.time() - t0)))

    def latest(self):
        return self.readings[-1] if self.readings else None

    def window(self, t0, t1):
        return [r for r in list(self.readings) if t0 <= r[0] <= t1]

    def estimate_event(self, t_on, t_end, lag=0.15):
        """Direction of a sound that started at t_on.

        The chip needs ~0.1-0.3 s to settle and keeps old values when it isn't sure,
        so: skip the first `lag` seconds, prefer readings flagged as fresh (VAD on),
        and reject a reading that never moved from before the sound (stale).
        Returns (angle_rad or None, info dict with n, n_fresh, spread_deg, stale, confident).
        """
        rs = self.window(t_on + lag, t_end)
        info = {"n": len(rs), "n_fresh": 0, "spread_deg": None, "stale": False, "confident": False}
        if not rs:
            return None, info
        fresh = [r for r in rs if r[2]]
        info["n_fresh"] = len(fresh)
        use = fresh if len(fresh) >= 2 else rs
        angs = np.array([r[1] for r in use])
        med = float(np.median(angs))
        info["spread_deg"] = float(np.degrees(np.median(np.abs(angs - med))))
        pre = self.window(t_on - 0.8, t_on)
        if pre and len(fresh) == 0:
            info["stale"] = bool(np.all(np.abs(angs - pre[-1][1]) < np.radians(3)))
        info["confident"] = (not info["stale"]) and len(fresh) >= 2 and info["spread_deg"] < 20
        return med, info

    def estimate(self, t0, t1, require_speech=False):
        """Median angle of the readings between t0 and t1 (None if there are none)."""
        rs = self.window(t0, t1)
        if require_speech:
            rs = [r for r in rs if r[2]]
        if not rs:
            return None
        return float(np.median([r[1] for r in rs]))


# --------------------------------------------------------------------------- #
# Audio input: one interface for Reachy's mics and for the laptop mic.
# Keeps the last few seconds in a ring buffer, mono float32 at 16 kHz,
# and remembers the wall-clock time of the newest sample.
# --------------------------------------------------------------------------- #
class _Ring:
    def __init__(self, seconds=12):
        self.buf = np.zeros(int(SR * seconds), dtype=np.float32)
        self.total = 0  # samples written since start
        self.t_last = None  # wall time of the newest sample
        self.lock = threading.Lock()

    def write(self, x):
        x = np.asarray(x, dtype=np.float32)
        n = len(x)
        if n == 0:
            return
        with self.lock:
            if n >= len(self.buf):
                self.buf[:] = x[-len(self.buf):]
            else:
                i = self.total % len(self.buf)
                end = i + n
                if end <= len(self.buf):
                    self.buf[i:end] = x
                else:
                    k = len(self.buf) - i
                    self.buf[i:] = x[:k]
                    self.buf[: n - k] = x[k:]
            self.total += n
            self.t_last = time.time()

    def last(self, n):
        """Most recent n samples."""
        with self.lock:
            n = min(n, self.total, len(self.buf))
            if n <= 0:
                return np.zeros(0, dtype=np.float32)
            end = self.total % len(self.buf)
            start = end - n
            if start >= 0:
                return self.buf[start:end].copy()
            return np.concatenate([self.buf[start:], self.buf[:end]])

    def read_from(self, idx):
        """Samples written after sample index idx (as counted by .total). Returns (samples, new_idx)."""
        with self.lock:
            n = min(self.total - idx, self.total, len(self.buf))
            if n <= 0:
                return np.zeros(0, dtype=np.float32), self.total
            end = self.total % len(self.buf)
            start = end - n
            x = self.buf[start:end].copy() if start >= 0 else np.concatenate([self.buf[start:], self.buf[:end]])
            return x, self.total

    def since(self, t_wall):
        """Samples recorded after wall time t_wall (approximate)."""
        if self.t_last is None:
            return np.zeros(0, dtype=np.float32)
        n = int((self.t_last - t_wall) * SR)
        return self.last(max(0, n))


def _to_mono_16k(chunk, sr):
    x = np.asarray(chunk, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr and sr != SR and len(x) > 1:
        n_out = int(round(len(x) * SR / sr))
        x = np.interp(np.linspace(0, len(x) - 1, n_out), np.arange(len(x)), x).astype(np.float32)
    return x


class ReachyAudio:
    """Pulls audio from Reachy's mic array in a background thread."""

    def __init__(self, mini, keep_raw_stereo=False):
        self.mini = mini
        self.ring = _Ring()
        self.raw = [] if keep_raw_stereo else None  # list of (arrival_time, (n,2) chunk), step 1 only
        self.sr = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self, timeout=3.0):
        self.mini.media.start_recording()
        self.sr = self.mini.media.get_input_audio_samplerate()
        self._thread.start()
        t0 = time.time()
        while self.ring.t_last is None and time.time() - t0 < timeout:
            time.sleep(0.02)
        if self.ring.t_last is None:
            raise RuntimeError("Reachy's microphone sent no audio. Is the daemon running and media enabled?")
        return self

    def _run(self):
        while not self._stop.is_set():
            chunk = self.mini.media.get_audio_sample()
            if chunk is None or len(chunk) == 0:
                time.sleep(0.005)
                continue
            if self.raw is not None:
                self.raw.append((time.time(), np.array(chunk, dtype=np.float32)))
            self.ring.write(_to_mono_16k(chunk, self.sr))

    def stop(self):
        self._stop.set()
        try:
            self.mini.media.stop_recording()
        except Exception:  # noqa: BLE001
            pass


class ReachyCamera:
    """Keeps the latest camera frame (raw for hand tracking, JPEG for the phone/screen).

    Grabbed in one background thread so only one thread touches the camera.
    Uses OpenCV if installed (comes with mediapipe): frames scaled down to ~640 px wide.
    Without OpenCV: the SDK's own JPEG encoder, no raw frames (no sign mode).
    """

    def __init__(self, mini, fps=5, width=640):
        self.mini = mini
        self.width = width
        self.fps = fps          # sign mode sets 30
        self.jpeg_fps = 8
        self.jpeg = None
        self.t = 0.0
        self.frame = None       # latest BGR frame (downscaled)
        self.frame_id = 0
        self.frame_t = 0.0
        self.error = None
        self._jpeg_t = 0.0
        self._lock = threading.Lock()
        self._new = threading.Condition(self._lock)
        self._stop = threading.Event()
        try:
            import cv2
            self._cv2 = cv2
        except ImportError:
            self._cv2 = None
            self.fps = min(fps, 3)

    @property
    def available(self):
        return getattr(self.mini.media, "camera", None) is not None

    def _read_bgr(self):
        return self.mini.media.get_frame()

    def start(self):
        if not self.available:
            self.error = self.error or "no camera (media off?)"
            return self
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _step(self):
        if self._cv2 is None:
            j = self.mini.media.get_frame_jpeg()
            if j:
                with self._lock:
                    self.jpeg, self.t = bytes(j), time.time()
            return
        frame = self._read_bgr()
        if frame is None:
            return
        step = max(1, int(frame.shape[1] // self.width))
        if step > 1:
            frame = frame[::step, ::step]
        frame = np.ascontiguousarray(frame)
        now = time.time()
        with self._new:
            self.frame, self.frame_t = frame, now
            self.frame_id += 1
            self._new.notify_all()
        if now - self._jpeg_t >= 1.0 / self.jpeg_fps:
            self._jpeg_t = now
            ok, buf = self._cv2.imencode(".jpg", frame, [int(self._cv2.IMWRITE_JPEG_QUALITY), 70])
            if ok:
                with self._lock:
                    self.jpeg, self.t = buf.tobytes(), now

    def _run(self):
        while not self._stop.is_set():
            t0 = time.time()
            try:
                self._step()
                self.error = None
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
            time.sleep(max(0.0, 1.0 / max(self.fps, 1) - (time.time() - t0)))

    def latest(self, max_age=3.0):
        with self._lock:
            if self.jpeg is not None and time.time() - self.t < max_age:
                return self.jpeg
        return None

    def raw_after(self, last_id, timeout=0.5):
        """Next raw frame newer than last_id: (frame, id, time) or None."""
        with self._new:
            if self.frame_id <= last_id or self.frame is None:
                self._new.wait(timeout)
            if self.frame is None or self.frame_id <= last_id:
                return None
            return self.frame, self.frame_id, self.frame_t

    def frame_after(self, t_min, timeout=1.5):
        """Wait for a frame taken after t_min (e.g. after the head finished turning)."""
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if self.jpeg is not None and self.t >= t_min:
                    return self.jpeg
            time.sleep(0.03)
        return self.latest()

    def stop(self):
        self._stop.set()


class LaptopCamera(ReachyCamera):
    """Same interface, using the Mac's webcam (testing without the robot)."""

    def __init__(self, index=0, fps=5, width=640):
        super().__init__(mini=None, fps=fps, width=width)
        self.cap = None
        if self._cv2 is None:
            self.error = "OpenCV missing (pip install mediapipe)"
            return
        self.cap = self._cv2.VideoCapture(index)
        if not self.cap.isOpened():
            self.error = "webcam not available (allow camera access for Terminal)"
            self.cap = None

    @property
    def available(self):
        return self.cap is not None

    def _read_bgr(self):
        ok, frame = self.cap.read()
        return frame if ok else None


class LaptopAudio:
    """Same interface, but uses the computer's microphone (for testing without the robot)."""

    def __init__(self):
        self.ring = _Ring()
        self.sr = SR
        self._stream = None

    def start(self):
        import sounddevice as sd  # only needed for laptop mode

        def cb(indata, frames, t, status):  # noqa: ARG001
            self.ring.write(indata[:, 0].copy())

        self._stream = sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=cb, blocksize=800)
        self._stream.start()
        time.sleep(0.3)
        return self

    def stop(self):
        if self._stream:
            self._stream.stop()
            self._stream.close()


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def rms_db(x):
    if len(x) == 0:
        return -120.0
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-9)


def write_wav(path, samples, sr=SR):
    """Write mono or (n, channels) float32 audio as 16-bit WAV."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 1:
        x = x[:, None]
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def read_wav_mono16k(path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: only 16-bit WAV is supported")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    x = x.reshape(-1, ch)
    return _to_mono_16k(x, sr)


def gcc_phat_lag(a, b, max_lag):
    """Delay (in samples) between two channels, via GCC-PHAT. Used in step 1 as plan B."""
    n = len(a) + len(b)
    A = np.fft.rfft(a, n=n)
    B = np.fft.rfft(b, n=n)
    R = A * np.conj(B)
    R /= np.abs(R) + 1e-12
    cc = np.fft.irfft(R, n=n)
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    return int(np.argmax(np.abs(cc)) - max_lag)
