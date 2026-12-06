"""Live dashboard for Sound Pointer, served by ears.py (no extra installs).

    python ears.py run                 -> open the address it prints (default http://localhost:8765) on the Mac
    On the Pi touchscreen:  chromium-browser --kiosk http://<Mac IP>:8765

Shows the current alert (big icon, name, direction arrow), the event log, the
mic level, a simulated wristband OLED, and demo buttons that make Reachy react
without a real sound (backup for the live demo).

Phone app:  http://<Mac IP>:8765/phone  (same Wi-Fi). Shows what Reachy saw when it
turned to each sound, a live camera view, remote "look there" buttons, and
vibrates/beeps on new sounds. Safari/Chrome "Add to Home Screen" makes it an app icon.
"""

import json
import queue
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse


def _plain(o):
    """numpy numbers etc. -> plain JSON values (so the page never breaks on a stray float32)."""
    return o.item() if hasattr(o, "item") else str(o)


def _copy(d):
    return json.loads(json.dumps(d, default=_plain))


BOOT = str(time.time())  # changes every time ears.py starts -> open pages reload themselves


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = []  # newest first
        self.current = None  # the latest alert (dict)
        self.level_db = -120.0
        self.status = "starting"
        self.known = []
        self.next_id = 1
        self.manual = queue.Queue()  # demo-button / look events for the main loop
        self.cam = None  # common.ReachyCamera, or None
        self.mode = "sound"  # "sound" = Sound Pointer, "sign" = Sign to Speech, "captions" = Live Captions
        self.captioner = None  # captions.Captioner
        self.captions = {"on": True, "ready": False, "error": None, "status": "off", "items": [], "hearing": False,
                         "level": -120.0, "floor": -120.0, "language": "auto", "model": ""}
        self.sign_cmds = queue.Queue()  # touchscreen commands for signs.SignEngine
        self.sign = {"ready": False, "error": None, "status": "off", "hands": [], "active": False,
                     "recording": False, "sentence": [], "last": None, "history": [], "teach": None,
                     "words": {}, "speak_mode": "word", "available": False,
                     "builtin_on": True, "builtin_ready": False, "builtin_error": None, "builtin_words": [],
                     "framing": ""}
        self.snaps = {}  # event id -> JPEG of what Reachy saw after turning

    def add_event(self, label, direction, score, source, deg):
        with self.lock:
            ev = {"id": self.next_id, "label": label, "dir": direction, "score": round(float(score), 2),
                  "source": source, "deg": None if deg is None else round(deg),
                  "time": time.strftime("%H:%M:%S"), "ts": time.time()}
            self.next_id += 1
            self.current = ev
            self.events.insert(0, ev)
            for old in self.events[30:]:
                self.snaps.pop(old["id"], None)
            del self.events[30:]
            return ev["id"]

    def attach_snap(self, ev_id, jpeg):
        with self.lock:
            self.snaps[ev_id] = jpeg

    def snapshot(self):
        with self.lock:
            snaps = set(self.snaps)
            evs = [dict(e, snap=e["id"] in snaps) for e in self.events[:20]]
            cur = dict(self.current, snap=self.current["id"] in snaps) if self.current else None
            return {"current": cur, "events": evs, "level": round(self.level_db, 1),
                    "status": self.status, "known": self.known, "now": time.time(),
                    "camera": bool(self.cam and self.cam.latest() is not None),
                    "mode": self.mode, "sign": _copy(self.sign), "boot": BOOT,
                    "captions": _copy(self.captions),
                    "camera_error": (self.cam.error if self.cam else "no robot")}


def lan_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:  # noqa: BLE001
        return "127.0.0.1"
    finally:
        s.close()


def start(state, port=8080):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep the terminal clean
            pass

        def _send(self, code, body, ctype):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            if u.path in ("/", "/index.html"):
                self._send(200, PAGE, "text/html; charset=utf-8")
            elif u.path == "/api/state":
                self._send(200, json.dumps(state.snapshot(), default=_plain), "application/json")
            elif u.path in ("/phone", "/phone/"):
                self._send(200, PHONE, "text/html; charset=utf-8")
            elif u.path == "/manifest.json":
                self._send(200, MANIFEST, "application/manifest+json")
            elif u.path == "/api/camera.jpg":
                j = state.cam.latest() if state.cam else None
                if j is None:
                    self._send(503, "camera not ready", "text/plain")
                else:
                    self._send(200, j, "image/jpeg")
            elif u.path.startswith("/api/snap/"):
                try:
                    ev_id = int(u.path.rsplit("/", 1)[1].split(".")[0])
                except ValueError:
                    ev_id = -1
                with state.lock:
                    j = state.snaps.get(ev_id)
                if j is None:
                    self._send(404, "no snapshot", "text/plain")
                else:
                    self._send(200, j, "image/jpeg")
            elif u.path == "/api/look":
                d = parse_qs(u.query).get("dir", ["front"])[0]
                if d in ("left", "front-left", "front", "front-right", "right", "up", "sweep", "home"):
                    state.manual.put({"look": d})
                    self._send(200, '{"ok":true}', "application/json")
                else:
                    self._send(400, '{"ok":false}', "application/json")
            elif u.path == "/api/mode":
                m = parse_qs(u.query).get("m", ["sound"])[0]
                if m in ("sound", "sign", "captions"):
                    state.mode = m
                    state.manual.put({"mode": m})  # wakes the main loop
                self._send(200, json.dumps({"mode": state.mode}), "application/json")
            elif u.path == "/api/captions":
                q = parse_qs(u.query)
                if state.captioner is not None:
                    state.captioner.command(q.get("do", [""])[0], q.get("v", [None])[0])
                self._send(200, '{"ok":true}', "application/json")
            elif u.path == "/api/sign":
                q = parse_qs(u.query)
                do = q.get("do", [""])[0]
                if do == "teach":
                    state.sign_cmds.put(("teach", q.get("word", [""])[0], int(q.get("n", ["5"])[0])))
                elif do in ("forget", "say", "speak_mode", "builtin"):
                    state.sign_cmds.put((do, q.get("word", q.get("text", q.get("m", [""])))[0]))
                elif do in ("cancel", "clear", "undo", "speak"):
                    state.sign_cmds.put((do,))
                self._send(200, '{"ok":true}', "application/json")
            elif u.path == "/api/trigger":
                q = parse_qs(u.query)
                state.manual.put({"label": q.get("sound", ["doorbell"])[0], "dir": q.get("dir", ["left"])[0]})
                self._send(200, '{"ok":true}', "application/json")
            else:
                self._send(404, "not found", "text/plain")

    ThreadingHTTPServer.allow_reuse_address = False  # fail if the port is taken, so we try the next
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sound Pointer</title>
<style>
:root{--bg:#0d0f12;--panel:#171a1f;--line:#2a2f37;--text:#f2f4f7;--dim:#8a93a0;--accent:#ffb020;--ok:#3ddc84}
*{box-sizing:border-box;margin:0;padding:0}
html,body{height:100%;background:var(--bg);color:var(--text);font-family:-apple-system,"Segoe UI",Roboto,sans-serif;overflow:hidden}
.app{display:grid;grid-template-columns:1.55fr 1fr;grid-template-rows:auto 1fr auto;gap:12px;height:100vh;padding:12px}
header{grid-column:1/3;display:flex;align-items:center;gap:14px}
header h1{font-size:20px;letter-spacing:.06em;font-weight:700}
.pill{font-size:13px;padding:4px 10px;border-radius:99px;background:var(--panel);border:1px solid var(--line);color:var(--dim)}
.pill.live{color:var(--ok);border-color:#1f5a3a}
.meter{flex:1;height:8px;background:var(--panel);border-radius:4px;overflow:hidden;border:1px solid var(--line)}
.meter i{display:block;height:100%;width:0;background:linear-gradient(90deg,#3ddc84,#ffb020,#ff5a4f);transition:width .15s}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:16px;min-height:0}
#alert{display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;position:relative;transition:border-color .3s}
#alert.flash{animation:flash 1s ease-out 3}
@keyframes flash{0%{border-color:var(--accent);box-shadow:0 0 0 6px rgba(255,176,32,.35)}100%{border-color:var(--line);box-shadow:none}}
#icon svg{width:min(26vh,190px);height:min(26vh,190px)}
#name{font-size:min(9vh,64px);font-weight:800;letter-spacing:.04em;margin-top:6px}
#where{display:flex;align-items:center;gap:14px;margin-top:6px;font-size:min(5vh,30px);color:var(--accent);font-weight:700}
#arrow svg{width:min(9vh,64px);height:min(9vh,64px)}
#meta{margin-top:8px;color:var(--dim);font-size:14px}
#idle{color:var(--dim);font-size:min(5vh,28px)}
.side{display:grid;grid-template-rows:1fr auto;gap:12px;min-height:0}
#log h2,.wrist h2,.demo h2{font-size:13px;color:var(--dim);letter-spacing:.08em;margin-bottom:8px;font-weight:600}
#log{overflow:hidden}
#log ul{list-style:none}
#log li{display:grid;grid-template-columns:28px 1fr auto auto;gap:10px;align-items:center;padding:7px 0;border-bottom:1px solid var(--line);font-size:16px}
#log li:first-of-type{color:var(--accent)}
#log li svg{width:24px;height:24px}
#log .d{color:var(--dim);font-size:14px}
#log .t{color:var(--dim);font-size:13px;font-variant-numeric:tabular-nums}
.wrist{display:flex;flex-direction:column;align-items:center}
.band{background:#222;border-radius:16px;padding:10px 14px;border:2px solid #333}
#oled{display:block;image-rendering:pixelated;width:256px;height:128px;background:#000;border-radius:4px}
.demo{grid-column:1/3;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.demo h2{margin:0 6px 0 0}
.demo button{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:9px 14px;font-size:15px;cursor:pointer}
.demo button:active{background:#262b33}
.demo select{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:9px;font-size:15px}
.offline #alert{opacity:.4}
/* screens */
.app,.menu,.sign,.capt{display:none}
body.scr-sound .app{display:grid} body.scr-menu .menu{display:flex} body.scr-sign .sign{display:grid} body.scr-captions .capt{display:grid}
.capt{grid-template-rows:auto 1fr auto;grid-template-columns:1fr;gap:12px;height:100vh;padding:12px}
.capt > *{grid-column:1/-1}
#clines{display:flex;flex-direction:column;justify-content:flex-end;overflow:hidden;gap:14px;padding:18px 22px}
#clines .ln{font-size:min(4.2vh,28px);color:var(--dim);line-height:1.25}
#clines .ln.new{font-size:min(8vh,56px);color:var(--text);font-weight:700}
#clines .ln small{font-size:13px;color:var(--dim);font-weight:400;margin-left:10px}
#clines .ph{color:var(--dim);font-size:min(5vh,32px);text-align:center;margin:auto}
.hearing{display:inline-flex;align-items:center;gap:8px;color:var(--accent);font-weight:700;font-size:20px;min-height:28px}
.hearing i{width:10px;height:10px;border-radius:50%;background:var(--accent);animation:pulse 0.8s infinite alternate}
@keyframes pulse{from{opacity:.25}to{opacity:1}}
.cbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.cbar button{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:11px 14px;font-size:16px;cursor:pointer}
#they{margin-top:12px;padding:12px 14px;border-radius:12px;background:#11161c;border:1px solid var(--line);display:none}
#they .lbl{margin-bottom:4px}
#theyt{font-size:min(4.6vh,30px);font-weight:700;line-height:1.2}
.cbar button.talk,.sbar button.talk{background:#1f7a46;border-color:#2c9a5c;font-weight:700;font-size:20px;padding:14px 22px}
.cbar button.talk.rec,.sbar button.talk.rec{background:#b3261e;border-color:#e0453b;animation:pulse .9s infinite alternate}
#visitor{margin-top:14px;display:none;background:var(--accent);color:#111;border:0;border-radius:12px;padding:12px 18px;font-size:18px;font-weight:700;cursor:pointer}
.mbtn{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:7px 12px;font-size:15px;cursor:pointer}
.menu{height:100vh;flex-direction:column;align-items:center;justify-content:center;gap:22px;padding:20px}
.menu h1{font-size:28px;letter-spacing:.06em}
.menu p.sub{color:var(--dim);margin-top:-12px}
.tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;width:min(1000px,100%)}
.tile{background:var(--panel);border:2px solid var(--line);border-radius:20px;padding:26px 22px;text-align:left;color:var(--text);cursor:pointer;position:relative}
.tile:active{background:#20252c}
.tile svg{width:64px;height:64px;color:var(--accent)}
.tile b{display:block;font-size:24px;margin:12px 0 6px}
.tile span{color:var(--dim);font-size:15px;line-height:1.35}
.tile.on{border-color:var(--ok)}
.tile .run{position:absolute;right:16px;top:16px;font-size:12px;font-weight:700;color:var(--ok);display:none}
.tile.on .run{display:block}
.sign{grid-template-columns:1.25fr 1fr;grid-template-rows:auto 1fr auto;gap:12px;height:100vh;padding:12px}
.sign header{grid-column:1/3}
.caption{display:flex;flex-direction:column;min-height:0}
.lbl{font-size:13px;color:var(--dim);letter-spacing:.08em;font-weight:600}
#sent{font-size:min(8vh,54px);font-weight:800;line-height:1.15;margin-top:10px;min-height:1.2em;word-wrap:break-word}
#sent .w{display:inline-block;margin-right:.3em}
#sent .w:last-child{color:var(--accent)}
#sent .ph{color:var(--dim);font-weight:500;font-size:min(4.5vh,28px)}
#slast{margin-top:10px;color:var(--dim);font-size:15px;min-height:1.3em}
#shist{list-style:none;margin-top:auto;padding-top:10px;overflow:hidden}
#shist li{color:var(--dim);font-size:16px;padding:5px 0;border-top:1px solid var(--line)}
#shist li time{float:right;font-size:13px}
.camv{display:flex;flex-direction:column;align-items:center;justify-content:center;position:relative;padding:10px}
.camwrap{position:relative;width:100%}
.camwrap.mirror{transform:scaleX(-1)}
.framehint{display:none;position:absolute;left:18px;right:18px;bottom:18px;padding:10px 14px;border-radius:12px;
  background:rgba(255,176,32,.92);color:#111;font-weight:700;font-size:18px;text-align:center}
.camwrap img{width:100%;display:block;border-radius:10px;background:#000;min-height:120px}
.camwrap canvas{position:absolute;left:0;top:0;pointer-events:none;background:transparent}
#camph{color:var(--dim);text-align:center;padding:30px 10px}
.teachbanner{position:absolute;left:10px;right:10px;bottom:10px;background:rgba(13,15,18,.88);border:2px solid var(--accent);border-radius:14px;padding:12px;text-align:center;display:none}
.teachbanner b{font-size:26px;display:block;color:var(--accent)}
.teachbanner .dots{margin:6px 0;font-size:22px;letter-spacing:6px}
.sbar{grid-column:1/3;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.sbar button{background:var(--panel);color:var(--text);border:1px solid var(--line);border-radius:10px;padding:11px 14px;font-size:16px;cursor:pointer}
.sbar button:active{background:#262b33}
.sbar .chips{margin-left:auto;color:var(--dim);font-size:13px;max-width:40%;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
.modal{position:fixed;inset:0;background:rgba(0,0,0,.75);display:none;align-items:center;justify-content:center;z-index:5}
.modal.on{display:flex}
.mcard{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:20px;width:min(860px,96vw);max-height:94vh;overflow:auto}
.mcard h2{font-size:22px;margin-bottom:6px}
.mcard p{color:var(--dim);margin-bottom:12px}
.wgrid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}
.wgrid button,.mcard .row button,.mcard .close{background:#20252c;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:12px 8px;font-size:16px;cursor:pointer}
.wgrid button.known{border-color:#1f5a3a}
.wgrid button.known::after{content:" ✓";color:var(--ok)}
.mcard .row{display:flex;gap:8px;margin-top:10px}
.mcard input{flex:1;background:#0d0f12;color:var(--text);border:1px solid var(--line);border-radius:10px;padding:12px;font-size:16px}
.mcard h3{font-size:13px;color:var(--dim);letter-spacing:.08em;margin:14px 0 6px}
.chip{display:inline-flex;align-items:center;gap:6px;background:#20252c;border:1px solid var(--line);border-radius:99px;padding:6px 6px 6px 12px;margin:0 6px 6px 0;font-size:15px}
.chip button{background:none;border:0;color:var(--dim);font-size:16px;padding:2px 6px;cursor:pointer}
.chip button.sure{color:var(--bad,#ff5a4f)}
.biwords{max-height:150px;overflow:auto;color:var(--dim);font-size:14px;line-height:1.7;border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.biwords span{display:inline-block;margin-right:10px}
.src{font-size:12px;padding:2px 7px;border-radius:6px;background:#20252c;margin-left:6px}
</style></head>
<body class="scr-menu">
<div class="menu" id="menu"><h1>REACHY COMPANION</h1><p class="sub">Choose what Reachy should do</p>
<div class="tiles">
<button class="tile" data-m="sound"><span class="run">● RUNNING</span>
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M3 9h4l5-5v16l-5-5H3z" fill="currentColor"/><path d="M15.5 8.5a5 5 0 0 1 0 7M18.5 5.5a9 9 0 0 1 0 13"/></svg>
<b>Sound Pointer</b><span>Hears doorbells, knocks and more, turns to where the sound came from and alerts you.</span></button>
<button class="tile" data-m="sign"><span class="run">● RUNNING</span>
<svg viewBox="0 0 24 24" fill="currentColor"><path d="M7 11V5.5a1.5 1.5 0 0 1 3 0V10h.5V3.5a1.5 1.5 0 0 1 3 0V10h.5V4.5a1.5 1.5 0 0 1 3 0V11h.5V7.5a1.5 1.5 0 0 1 3 0V14a8 8 0 0 1-8 8h-.6a7 7 0 0 1-5.4-2.6L2.6 14.6a1.6 1.6 0 0 1 2.4-2.1z"/></svg>
<b>Sign to Speech</b><span>Watches your signs and says them out loud in English. What the other person says appears as text.</span></button>
<button class="tile" data-m="captions"><span class="run">● RUNNING</span>
<svg viewBox="0 0 24 24" fill="currentColor"><path d="M4 4h16a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9l-5 4v-4a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zm2 5v2h5V9zm7 0v2h5V9zm-7 4v2h9v-2z" fill-rule="evenodd"/></svg>
<b>Live Captions</b><span>Shows what people say to you, in big text. For a courier at the door or a quick chat.</span></button>
</div></div>
<div class="app" id="app">
<header><button class="mbtn" data-menu>☰ Menu</button><h1>SOUND POINTER</h1><span class="pill" id="status">connecting…</span>
<div class="meter" title="microphone level"><i id="lvl"></i></div><span class="pill" id="known"></span></header>

<section class="card" id="alert"><div id="idle">Listening for sounds…</div>
<div id="show" style="display:none;flex-direction:column;align-items:center">
<div id="icon"></div><div id="name"></div><div id="where"><span id="arrow"></span><span id="dirtxt"></span></div>
<div id="meta"></div><button id="visitor">💬 See what they say</button></div></section>

<div class="side">
<section class="card" id="log"><h2>RECENT SOUNDS</h2><ul id="list"></ul></section>
<section class="card wrist"><h2>WRISTBAND (SIMULATED)</h2><div class="band"><canvas id="oled" width="128" height="64"></canvas></div></section>
</div>

<section class="demo"><h2>DEMO</h2>
<select id="ddir"><option value="left">Reachy's left</option><option value="front">front</option><option value="right">Reachy's right</option></select>
<button data-s="doorbell">Doorbell</button><button data-s="phone">Phone</button><button data-s="knock">Knock</button>
<button data-s="alarm">Alarm</button><button data-s="unknown">Unknown</button>
<label style="margin-left:auto;color:var(--dim);font-size:14px"><input type="checkbox" id="mirror"> arrows as seen facing Reachy</label>
</section>
</div>

<div class="sign" id="sign">
<header><button class="mbtn" data-menu>☰ Menu</button><h1>SIGN TO SPEECH</h1><span class="pill" id="sstatus">starting…</span><span class="pill" id="shand">no hands</span></header>
<section class="card caption"><div class="lbl">REACHY IS SAYING</div><div id="sent"></div><div id="slast"></div>
<div id="they"><div class="lbl">🗣 THEY SAID <span id="theyh" class="hearing" style="font-size:13px"></span></div><div id="theyt"></div></div>
<ul id="shist"></ul></section>
<section class="card camv"><div class="camwrap mirror" id="camwrap"><img id="scam" alt=""><canvas id="sover"></canvas></div>
<div id="camph">Camera starting…</div>
<div id="sframe" class="framehint"></div>
<div class="teachbanner" id="tban"><div class="lbl">TEACHING</div><b id="tbword"></b><div class="dots" id="tbdots"></div>
<div style="color:var(--dim);font-size:14px">Sign it, then drop your hands (or hold still)</div>
<button class="mbtn" style="margin-top:8px" id="tbcancel">Stop</button></div></section>
<section class="sbar"><button id="bspeak">🔊 Say again</button><button id="bundo">↶ Undo</button><button id="bclear">✕ Clear</button>
<button id="stalk" class="talk" style="font-size:16px;padding:11px 14px">🎤 They talk</button><button id="bteach">＋ Teach a sign</button><button id="bsmode">Speak: each word</button><button id="bbuiltin">Built-in signs: on</button><button id="bmirror">⇋ Mirror</button>
<span class="chips" id="schips"></span></section>
</div>

<div class="capt" id="capt">
<header><button class="mbtn" data-menu>☰ Menu</button><h1>LIVE CAPTIONS</h1><span class="pill" id="cstatus">starting…</span>
<span class="hearing" id="chear"></span></header>
<section class="card" id="clines"><div class="ph">Tap “🎤 Tap to talk”, speak, then tap again.</div></section>
<section class="cbar"><button id="ctalk" class="talk">🎤 Tap to talk</button><button id="cclear">✕ Clear</button><button id="clang">Language: auto</button>
<button id="clisten">Listening: button</button>
<button id="creply">✋ Reply with signs</button><span style="margin-left:auto;color:var(--dim);font-size:13px" id="cinfo"></span></section>
</div>

<div class="modal" id="tmodal"><div class="mcard"><h2>Teach Reachy a sign</h2>
<p>Reachy already knows the 250 built-in signs below. Teach words it doesn't know, or a sign it keeps getting wrong:
pick a word, then sign it 5 times. After each sign drop your hands, or hold the last shape still for a moment.</p>
<div class="wgrid" id="wgrid"></div>
<div class="row"><input id="tword" placeholder="…or type any word or phrase"><button id="tgo">Teach</button></div>
<h3>YOUR SIGNS</h3><div id="tknown"></div>
<h3 id="bihead">BUILT-IN SIGNS</h3><div id="biwords" class="biwords"></div>
<div class="row"><button class="close" id="tclose" style="flex:1">Close</button></div></div></div>

<script>
const S = s => document.getElementById(s);
const ICON = {
 doorbell:'<path d="M12 3a1 1 0 0 1 1 1v1.1A6 6 0 0 1 18 11v4l2 2v1H4v-1l2-2v-4a6 6 0 0 1 5-5.9V4a1 1 0 0 1 1-1zm-2 16h4a2 2 0 0 1-4 0z"/>',
 knock:'<path d="M7 3h10v18H7zM9 5v14h6V5zm4 6.5a1 1 0 1 0 0 2 1 1 0 0 0 0-2zM2 8l3 1.5M1.5 12H5M2 16l3-1.5" stroke="currentColor" stroke-width="1.6" fill-rule="evenodd"/>',
 phone:'<path d="M8 2h8a2 2 0 0 1 2 2v16a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2zm0 3v13h8V5zm4 14.2a1 1 0 1 0 0 1.6 1 1 0 0 0 0-1.6z" fill-rule="evenodd"/><path d="M3 8v8M21 8v8" stroke="currentColor" stroke-width="1.6"/>',
 alarm:'<path d="M12 2 1 21h22zm-1 7h2v6h-2zm0 8h2v2h-2z" fill-rule="evenodd"/>',
 kettle:'<path d="M5 10h11a3 3 0 0 1 3 3v6H5zM16 12h4l1 2h-4zM3 13a3 3 0 0 1 2-3v6a3 3 0 0 1-2-3zM9 3l1 4M13 3l1 4" stroke="currentColor" stroke-width="1.4"/>',
 unknown:'<path d="M12 2a10 10 0 1 1 0 20 10 10 0 0 1 0-20zm0 4a4 4 0 0 0-4 4h2a2 2 0 1 1 3 1.7c-1.2.7-2 1.6-2 3.3v.5h2V15c0-.9.4-1.3 1-1.7A4 4 0 0 0 12 6zm-1 11v2h2v-2z" fill-rule="evenodd"/>',
 other:'<path d="M3 9h4l5-5v16l-5-5H3zM15 8a5 5 0 0 1 0 8M17.5 5.5a8.5 8.5 0 0 1 0 13" stroke="currentColor" stroke-width="1.6"/>'
};
const svg = (n,c) => `<svg viewBox="0 0 24 24" fill="${c||'currentColor'}">${ICON[n]||ICON.other}</svg>`;
const ARROW = {LEFT:'<path d="M2 12l9-8v5h11v6H11v5z"/>',RIGHT:'<path d="M22 12l-9-8v5H2v6h11v5z"/>',AHEAD:'<path d="M12 2l8 9h-5v11H9V11H4z"/>'};
function dirWord(d){ const m=S('mirror').checked; if(d==='left')return m?'RIGHT':'LEFT'; if(d==='right')return m?'LEFT':'RIGHT'; if(d==='front')return 'AHEAD'; return ''; }
function dirLabel(d){ const w=dirWord(d); if(!w) return 'direction unknown'; if(S('mirror').checked) return 'from your '+w.toLowerCase().replace('ahead','front'); return w==='AHEAD'?"in front of Reachy":"Reachy's "+w.toLowerCase(); }

let lastId = 0, lastOk = 0, state = null, boot = null;
async function tick(){
  try{
    const r = await fetch('/api/state',{cache:'no-store'}); state = await r.json(); lastOk = Date.now();
    if(boot && state.boot !== boot){ location.reload(); return; }  // ears.py restarted with new code
    boot = state.boot;
    S('app').classList.remove('offline');
    S('status').textContent = state.status; S('status').className='pill live';
    S('lvl').style.width = Math.max(0,Math.min(100,(state.level+80)*1.4))+'%';
    S('known').textContent = state.known.length ? 'knows: '+state.known.join(', ') : 'nothing taught yet';
    render();
  }catch(e){ if(Date.now()-lastOk>3000){S('app').classList.add('offline');S('status').textContent='disconnected';S('status').className='pill';} }
}
function render(){
  const c = state.current, fresh = c && (state.now - c.ts) < 20;
  S('idle').style.display = fresh?'none':'block'; S('show').style.display = fresh?'flex':'none';
  if(c){
    S('icon').innerHTML = svg(c.label);
    S('name').textContent = c.label.toUpperCase();
    const w = dirWord(c.dir);
    S('arrow').innerHTML = w ? `<svg viewBox="0 0 24 24" fill="currentColor">${ARROW[w]}</svg>` : '';
    S('dirtxt').textContent = dirLabel(c.dir);
    S('meta').textContent = `${c.time} · match ${c.score.toFixed(2)} · ${c.source}${c.deg!=null?' · '+c.deg+'°':''}`;
    if(c.id !== lastId){ lastId = c.id; const a=S('alert'); a.classList.remove('flash'); void a.offsetWidth; a.classList.add('flash'); oledAlertStart = Date.now(); }
  }
  S('list').innerHTML = state.events.map(e=>`<li>${svg(e.label)}<span>${e.label}</span><span class="d">${dirWord(e.dir).toLowerCase()||'?'}</span><span class="t">${e.time}</span></li>`).join('');
  drawOled();
}

// ---------- simulated 128x64 OLED (same layout as the real wristband) ----------
const ctx = S('oled').getContext('2d'); let oledAlertStart = 0;
function px(x,y,w,h){ ctx.fillRect(x,y,w,h); }
function oledText(t,y,size){ ctx.font = `${size===2?'bold 14px':'9px'} monospace`; const w=ctx.measureText(t).width; ctx.fillText(t,(128-w)/2,y); }
function drawOled(){
  ctx.fillStyle='#000'; ctx.fillRect(0,0,128,64); ctx.fillStyle='#e8f4ff'; ctx.textBaseline='top';
  const c = state && state.current, alert = c && (Date.now()-oledAlertStart) < 30000 && oledAlertStart>0;
  if(!alert){ oledText('LISTENING',10,2); px(20,32,88,1); oledText('Reachy is connected',40,1); oledText(`events: ${state?state.events.length:0}`,52,1); return; }
  const name = c.label.toUpperCase(); oledText(name, name.length<=10?2:6, name.length<=10?2:1); px(0,20,128,1);
  // icon (pixel version) at left
  const p = new Path2D(ICON_PATH(c.label)); ctx.save(); ctx.translate(14,26); ctx.scale(1.3,1.3); ctx.fill(p,'evenodd'); ctx.restore();
  const w = dirWord(c.dir);
  if(w){ const a=new Path2D(ARROW[w].match(/d="([^"]+)"/)[1]); ctx.save(); ctx.translate(82,24); ctx.scale(1.15,1.15); ctx.fill(a); ctx.restore(); ctx.font='9px monospace'; const tw=ctx.measureText(w).width; ctx.fillText(w,96-tw/2,55); }
  if(((Date.now()/400)|0)%2===0) { ctx.strokeStyle='#e8f4ff'; ctx.strokeRect(0.5,0.5,127,63); }
}
function ICON_PATH(n){ const m=(ICON[n]||ICON.other).match(/d="([^"]+)"/); return m?m[1]:''; }

document.querySelectorAll('.demo button').forEach(b=>b.onclick=()=>fetch(`/api/trigger?sound=${b.dataset.s}&dir=${S('ddir').value}`));
S('mirror').onchange = ()=>{ try{localStorage.setItem('mirror',S('mirror').checked?'1':'0')}catch(e){}; if(state) render(); };
try{ S('mirror').checked = localStorage.getItem('mirror')==='1'; }catch(e){}
// ================= screens / menu =================
function showScreen(n){ document.body.className = 'scr-' + n; }
function openMenu(){ showScreen('menu'); }
document.querySelectorAll('[data-menu]').forEach(b => b.onclick = openMenu);
document.querySelectorAll('.tile').forEach(t => t.onclick = () => {
  const m = t.dataset.m; fetch('/api/mode?m=' + m); showScreen(m);
});
const startScreen = new URLSearchParams(location.search).get('screen');
if(startScreen) showScreen(startScreen);

// ================= live captions =================
const LANGS = ['auto','en','de'], LNAME = {auto:'auto', en:'English', de:'Deutsch'};
S('cclear').onclick = () => fetch('/api/captions?do=clear');
const talk = () => fetch('/api/captions?do=talk&v=toggle');
S('ctalk').onclick = talk; S('stalk').onclick = talk;
S('clisten').onclick = () => { const m = state && state.captions.listen === 'button' ? 'auto' : 'button'; fetch('/api/captions?do=listen&v=' + m); };
S('clang').onclick = () => { const c = state ? state.captions.language : 'auto'; const n = LANGS[(LANGS.indexOf(c)+1) % LANGS.length]; fetch('/api/captions?do=language&v=' + n); };
S('creply').onclick = () => { fetch('/api/mode?m=sign'); showScreen('sign'); };
S('visitor').onclick = () => { fetch('/api/mode?m=captions'); showScreen('captions'); };
const esc = t => t.replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function renderCaptions(){
  const c = state.captions;
  const cur = state.current, door = cur && (state.now - cur.ts) < 60 && ['doorbell','knock'].includes(cur.label);
  S('visitor').style.display = door ? 'inline-block' : 'none';
  const rec = c.recording, secs = Math.floor(c.rec_sec || 0);
  const hear = rec ? `<i></i> recording ${Math.floor(secs/60)}:${String(secs%60).padStart(2,'0')} – tap again when finished` :
               c.hearing ? '<i></i> someone is talking…' : (c.status === 'writing ...' ? '<i></i> writing…' : '');
  for(const id of ['ctalk','stalk']){ const b = S(id); b.classList.toggle('rec', !!rec);
    b.textContent = rec ? '■ Done talking' : (id === 'ctalk' ? '🎤 Tap to talk' : '🎤 They talk'); }
  const last = c.items.length ? c.items[c.items.length-1] : null;
  if(document.body.className === 'scr-sign'){
    const fresh = last && (state.now - last.ts) < 25;
    S('they').style.display = (fresh || hear) ? 'block' : 'none';
    S('theyt').textContent = fresh ? last.text : '';
    S('theyh').innerHTML = hear;
  }
  if(document.body.className !== 'scr-captions') return;
  S('cstatus').textContent = c.error ? 'problem: ' + c.error.slice(0,70) : c.status; S('cstatus').className = 'pill' + (c.ready ? ' live' : '');
  S('chear').innerHTML = hear;
  S('clang').textContent = 'Language: ' + (LNAME[c.language] || c.language);
  S('clisten').textContent = 'Listening: ' + (c.listen === 'button' ? 'button' : 'automatic');
  S('cinfo').textContent = c.model ? 'speech model: ' + c.model + ' (offline)' : '';
  const html = c.items.length ? c.items.slice(-6).map((it, i, a) => `<div class="ln ${i===a.length-1?'new':''}">${esc(it.text)}<small>${it.time}</small></div>`).join('')
             : `<div class="ph">${c.listen === 'button' ? 'Tap “🎤 Tap to talk”, speak, then tap again.' : 'Talk to Reachy – your words appear here.'}</div>`;
  if(S('clines').dataset.h !== html){ S('clines').innerHTML = html; S('clines').dataset.h = html; }
}

// ================= sign to speech =================
const SIGN_WORDS = ['help','bathroom','sorry','goodbye','my_name_is','nice_to_meet_you','eat','excuse_me','i_love_you','how_are_you','friend','deaf'];
const sp = w => w.replace(/_/g,' ');
const api = (q) => fetch('/api/sign?' + q);
let mirror = true; try{ mirror = localStorage.getItem('signmirror') !== '0'; }catch(e){}
S('camwrap').classList.toggle('mirror', mirror);
S('bmirror').onclick = () => { mirror = !mirror; S('camwrap').classList.toggle('mirror', mirror); try{localStorage.setItem('signmirror', mirror?'1':'0')}catch(e){} };
S('bspeak').onclick = () => api('do=speak');
S('bundo').onclick = () => api('do=undo');
S('bclear').onclick = () => api('do=clear');
S('bbuiltin').onclick = () => { const on = !(state && state.sign.builtin_on); api('do=builtin&m=' + (on ? 'on' : 'off')); };
S('bsmode').onclick = () => { const m = (state && state.sign.speak_mode==='word') ? 'sentence' : 'word'; api('do=speak_mode&m=' + m); };
S('bteach').onclick = () => { renderTeach(); S('tmodal').classList.add('on'); };
S('tclose').onclick = () => S('tmodal').classList.remove('on');
S('tbcancel').onclick = () => api('do=cancel');
function teachWord(w){ w = (w||'').trim(); if(!w) return; api('do=teach&n=5&word=' + encodeURIComponent(w)); S('tmodal').classList.remove('on'); S('tword').value=''; }
S('tgo').onclick = () => teachWord(S('tword').value);
S('tword').onkeydown = e => { if(e.key==='Enter') teachWord(S('tword').value); };
let forgetArm = null;
function renderTeach(){
  const known = (state && state.sign.words) || {};
  S('wgrid').innerHTML = SIGN_WORDS.map(w => `<button class="${known[w]?'known':''}" data-w="${w}">${sp(w)}</button>`).join('');
  S('wgrid').querySelectorAll('button').forEach(b => b.onclick = () => teachWord(b.dataset.w));
  const ks = Object.keys(known);
  S('tknown').innerHTML = ks.length ? ks.map(w => `<span class="chip">${sp(w)} <small style="color:var(--dim)">×${known[w]}</small><button data-f="${w}" class="${forgetArm===w?'sure':''}">${forgetArm===w?'delete?':'✕'}</button></span>`).join('') : '<span style="color:var(--dim)">None yet.</span>';
  const bw = (state && state.sign.builtin_words) || [];
  S('bihead').textContent = bw.length ? `BUILT-IN SIGNS (${bw.length}, no teaching needed)` : 'BUILT-IN SIGNS';
  const bih = bw.length ? bw.map(w => `<span>${sp(w)}</span>`).join('') :
     (state && state.sign.builtin_error ? 'Not available: ' + state.sign.builtin_error : 'Loading… (opens with Sign to Speech)');
  if(S('biwords').dataset.h !== bih){ S('biwords').innerHTML = bih; S('biwords').dataset.h = bih; }
  S('tknown').querySelectorAll('button').forEach(b => b.onclick = () => {
    if(forgetArm === b.dataset.f){ api('do=forget&word=' + encodeURIComponent(b.dataset.f)); forgetArm = null; setTimeout(()=>{tick().then(renderTeach)}, 300); }
    else { forgetArm = b.dataset.f; renderTeach(); }
  });
}
function renderSign(){
  const g = state.sign;
  document.querySelectorAll('.tile').forEach(t => t.classList.toggle('on', t.dataset.m === state.mode));
  if(document.body.className !== 'scr-sign') return;
  S('sstatus').textContent = g.error ? 'problem: ' + g.error.slice(0,60) : g.status; S('sstatus').className = 'pill' + (g.ready ? ' live' : '');
  S('shand').textContent = g.recording ? '● signing' : (g.hands.length ? (g.hands.length===2?'2 hands':'1 hand') : 'no hands');
  S('shand').className = 'pill' + (g.recording ? ' live' : '');
  S('sent').innerHTML = g.sentence.length ? g.sentence.map(w => `<span class="w">${sp(w)}</span>`).join('') : '<span class="ph">Sign to Reachy…</span>';
  const L = g.last, fresh = L && (state.now - L.ts) < 6;
  const srcName = x => x === 'yours' ? 'your sign' : 'built-in';
  S('slast').innerHTML = !fresh ? '' : (L.word ? `recognised “${sp(L.word)}” <span class="src">${srcName(L.src)} · ${Math.round(L.score*100)}%</span>` :
     `not sure${L.top.length ? ' – closest: ' + L.top.map(t => sp(t[0])+' '+Math.round(t[1]*100)+'%').join(', ') : ''}`);
  S('shist').innerHTML = g.history.map(h => `<li>${h.text}<time>${h.time}</time></li>`).join('');
  S('bsmode').textContent = g.speak_mode === 'word' ? 'Speak: each word' : 'Speak: whole sentence';
  const ks = Object.keys(g.words);
  S('bbuiltin').textContent = 'Built-in signs: ' + (g.builtin_on ? 'on' : 'off');
  const nb = g.builtin_ready && g.builtin_on ? g.builtin_words.length : 0;
  S('schips').textContent = (nb ? nb + ' built-in' : 'built-in off') + (ks.length ? ' + yours: ' + ks.map(sp).join(', ') : ' · no own signs yet');
  const T = g.teach;
  S('tban').style.display = T ? 'block' : 'none';
  if(T){ S('tbword').textContent = sp(T.word).toUpperCase(); S('tbdots').textContent = '●'.repeat(T.done) + '○'.repeat(T.n - T.done); }
  if(S('tmodal').classList.contains('on') && !forgetArm) renderTeach();
  const fh = S('sframe'); fh.textContent = g.framing || ''; fh.style.display = (g.framing && !T) ? 'block' : 'none';
  drawHands(g.hands);
}
function drawHands(hands){
  const img = S('scam'), cv = S('sover');
  const w = img.clientWidth, h = img.clientHeight; if(!w || !h) return;
  if(cv.width !== w || cv.height !== h){ cv.width = w; cv.height = h; cv.style.width = w+'px'; cv.style.height = h+'px'; }
  const c = cv.getContext('2d'); c.clearRect(0,0,w,h);
  const C = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
  hands.forEach((hd, k) => {
    c.strokeStyle = k ? '#4fc3ff' : '#ffb020'; c.lineWidth = 3; c.fillStyle = '#fff';
    C.forEach(([a,b]) => { c.beginPath(); c.moveTo(hd[a][0]*w, hd[a][1]*h); c.lineTo(hd[b][0]*w, hd[b][1]*h); c.stroke(); });
    hd.forEach(p => { c.beginPath(); c.arc(p[0]*w, p[1]*h, 3.5, 0, 7); c.fill(); });
  });
}
let scamBusy = false;
function signCam(){
  if(document.body.className !== 'scr-sign' || scamBusy || !state) return;
  if(!state.camera){ S('camph').style.display='block'; S('camph').textContent = 'No camera picture' + (state.camera_error ? ' ('+state.camera_error+')' : ''); return; }
  scamBusy = true; const im = new Image();
  im.onload = () => { S('scam').src = im.src; S('camph').style.display='none'; scamBusy = false; };
  im.onerror = () => { scamBusy = false; };
  im.src = '/api/camera.jpg?t=' + Date.now();
}
const _render = render;
render = function(){ _render(); renderSign(); renderCaptions(); };

setInterval(tick, 200); setInterval(()=>{ if(state && document.body.className==='scr-sound') drawOled(); }, 200); setInterval(signCam, 150); tick();
</script></body></html>
"""


MANIFEST = json.dumps({"name": "Sound Pointer", "short_name": "Sound Pointer", "start_url": "/phone",
                       "display": "standalone", "background_color": "#0d0f12", "theme_color": "#0d0f12"})

PHONE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="Sound Pointer">
<meta name="theme-color" content="#0d0f12">
<link rel="manifest" href="/manifest.json">
<title>Sound Pointer</title>
<style>
:root{--bg:#0d0f12;--panel:#171a1f;--line:#2a2f37;--text:#f2f4f7;--dim:#8a93a0;--accent:#ffb020;--ok:#3ddc84;--bad:#ff5a4f}
*{box-sizing:border-box;margin:0;padding:0;-webkit-tap-highlight-color:transparent}
body{background:var(--bg);color:var(--text);font-family:-apple-system,"Segoe UI",Roboto,sans-serif;
 padding:calc(env(safe-area-inset-top) + 10px) 12px calc(env(safe-area-inset-bottom) + 16px)}
header{display:flex;align-items:center;gap:10px;margin-bottom:10px}
header h1{font-size:18px;letter-spacing:.06em;flex:1}
.dot{width:10px;height:10px;border-radius:50%;background:var(--dim)}
.dot.on{background:var(--ok);box-shadow:0 0 8px var(--ok)}
#status{font-size:13px;color:var(--dim)}
button{font:inherit;color:var(--text);background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:11px 0;cursor:pointer}
button:active{background:#262b33}
#alerts{padding:7px 11px;font-size:13px}
#alerts.on{color:var(--ok);border-color:#1f5a3a}
.card{background:var(--panel);border:1px solid var(--line);border-radius:16px;overflow:hidden;margin-bottom:12px}
h2{font-size:12px;color:var(--dim);letter-spacing:.08em;font-weight:600;margin:14px 2px 8px}
.view{position:relative;aspect-ratio:16/10;background:#000;display:flex;align-items:center;justify-content:center}
.view img{width:100%;height:100%;object-fit:cover;display:block}
.view .ph{color:var(--dim);font-size:14px;text-align:center;padding:20px}
.view .ph svg{width:72px;height:72px;display:block;margin:0 auto 8px;color:var(--accent)}
.tag{position:absolute;left:10px;top:10px;font-size:12px;font-weight:700;padding:3px 8px;border-radius:6px;background:rgba(0,0,0,.6)}
.tag.live{color:var(--bad)}
.over{position:absolute;left:0;right:0;bottom:0;padding:26px 14px 12px;background:linear-gradient(transparent,rgba(0,0,0,.85))}
.over b{font-size:26px;letter-spacing:.04em;display:block}
.over span{color:var(--accent);font-weight:700;font-size:16px}
.over small{color:#c8ced6;font-size:12px;display:block;margin-top:2px}
#latest.flash{animation:flash 1s ease-out 3}
@keyframes flash{0%{box-shadow:0 0 0 4px var(--accent)}100%{box-shadow:none}}
.pad{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:10px}
.pad .wide{grid-column:span 3}
.row{display:flex;gap:8px;padding:0 10px 10px}
.row button{flex:1}
ul{list-style:none}
li{display:grid;grid-template-columns:64px 1fr auto;gap:12px;align-items:center;padding:8px 10px;border-bottom:1px solid var(--line)}
li:last-child{border-bottom:0}
li .th{width:64px;height:40px;border-radius:6px;background:#000;object-fit:cover;display:flex;align-items:center;justify-content:center}
li .th svg{width:24px;height:24px;color:var(--dim)}
li b{display:block;font-size:16px}
li span{font-size:13px;color:var(--dim)}
li time{font-size:12px;color:var(--dim);font-variant-numeric:tabular-nums}
#big{position:fixed;inset:0;background:rgba(0,0,0,.92);display:none;align-items:center;justify-content:center;z-index:9;padding:14px}
#big img{max-width:100%;max-height:85vh;border-radius:10px}
.empty{color:var(--dim);padding:14px;font-size:14px}
label.sw{display:flex;align-items:center;gap:6px;font-size:13px;color:var(--dim);padding:0 12px 10px}
</style></head><body>
<header><span class="dot" id="dot"></span><h1>SOUND POINTER</h1><span id="status">connecting…</span>
<button id="alerts">🔔 Alerts off</button></header>

<div class="card" id="latest"><div class="view" id="lview"><div class="ph">No sounds yet.<br>Reachy is listening.</div></div></div>

<h2>WHAT REACHY SEES NOW</h2>
<div class="card">
 <div class="view" id="cview"><div class="ph" id="cph">Camera starting…</div><img id="cam" alt="" style="display:none"><span class="tag live" id="ctag" style="display:none">● LIVE</span></div>
 <div class="pad">
  <button data-l="left">◀ Left</button><button data-l="up">▲ Up</button><button data-l="right">Right ▶</button>
  <button data-l="front-left">◤ F-left</button><button data-l="front">● Front</button><button data-l="front-right">F-right ◥</button>
 </div>
 <div class="row"><button data-l="sweep">↔ Look around</button><button data-l="home">⌂ Home</button></div>
 <label class="sw"><input type="checkbox" id="mirror"> Left/right as seen facing Reachy</label>
</div>

<h2>HISTORY</h2>
<div class="card"><ul id="list"><li class="empty">Nothing yet.</li></ul></div>
<div id="big"><img id="bigimg" alt=""></div>

<script>
const S = s => document.getElementById(s);
__ICON_JS__
const svg = (n) => `<svg viewBox="0 0 24 24" fill="currentColor">${ICON[n]||ICON.other}</svg>`;
function dirText(d){
  const m = S('mirror').checked;
  if(d==='left') return m ? 'from your RIGHT' : "Reachy's LEFT";
  if(d==='right') return m ? 'from your LEFT' : "Reachy's RIGHT";
  if(d==='front') return 'in FRONT';
  return 'direction unknown';
}

// ---- alerts: vibration + beep (needs one tap to unlock sound on phones) ----
let alertsOn = false, actx = null;
function beep(){
  if(!actx) return;
  [0, .22].forEach(t => { const o = actx.createOscillator(), g = actx.createGain();
    o.frequency.value = 880; o.connect(g); g.connect(actx.destination);
    g.gain.setValueAtTime(.0001, actx.currentTime+t); g.gain.exponentialRampToValueAtTime(.4, actx.currentTime+t+.02);
    g.gain.exponentialRampToValueAtTime(.0001, actx.currentTime+t+.18); o.start(actx.currentTime+t); o.stop(actx.currentTime+t+.2); });
}
S('alerts').onclick = () => {
  alertsOn = !alertsOn;
  if(alertsOn && !actx){ try{ actx = new (window.AudioContext||window.webkitAudioContext)(); }catch(e){} }
  if(actx && actx.state==='suspended') actx.resume();
  S('alerts').textContent = alertsOn ? '🔔 Alerts on' : '🔕 Alerts off';
  S('alerts').className = alertsOn ? 'on' : '';
  if(alertsOn){ beep(); if(navigator.vibrate) navigator.vibrate(80); }
};
function alarm(ev){
  const a = S('latest'); a.classList.remove('flash'); void a.offsetWidth; a.classList.add('flash');
  document.title = '🔔 ' + ev.label.toUpperCase();
  if(!alertsOn) return;
  if(navigator.vibrate) navigator.vibrate([250,120,250,120,250]);
  beep();
}

// ---- state polling ----
let lastId = null, lastOk = 0, state = null, snapVer = {}, forceLatest = false;
async function tick(){
  try{
    const r = await fetch('/api/state', {cache:'no-store'}); state = await r.json(); lastOk = Date.now();
    if(window._boot && state.boot !== window._boot){ location.reload(); return; }
    window._boot = state.boot;
    S('dot').className = 'dot on'; S('status').textContent = state.status;
    render();
  }catch(e){ if(Date.now()-lastOk > 3000){ S('dot').className='dot'; S('status').textContent='offline'; } }
}
function snapUrl(e){ return `/api/snap/${e.id}.jpg`; }
function render(){
  const c = state.current;
  if(c){
    if(lastId !== null && c.id !== lastId) alarm(c);
    if(c.id !== lastId || forceLatest || (c.snap && !snapVer[c.id])){
      snapVer[c.id] = c.snap; forceLatest = false;
      const ago = c.time;
      S('lview').innerHTML = (c.snap ? `<img src="${snapUrl(c)}" alt="">` : `<div class="ph">${svg(c.label)}No picture for this one</div>`)
        + `<span class="tag">WHAT IT SAW</span><div class="over"><b>${c.label.toUpperCase()}</b><span>${dirText(c.dir)}</span>`
        + `<small>${ago} · match ${c.score.toFixed(2)} · ${c.source}</small></div>`;
      if(c.snap) S('lview').querySelector('img').onclick = () => openBig(snapUrl(c));
    }
    lastId = c.id;
  } else if(lastId === null){ lastId = 0; }
  S('list').innerHTML = state.events.length ? state.events.map(e =>
    `<li data-id="${e.id}" data-snap="${e.snap?1:0}">${e.snap ? `<img class="th" src="${snapUrl(e)}" alt="">` : `<div class="th">${svg(e.label)}</div>`}`
    + `<div><b>${e.label}</b><span>${dirText(e.dir)}</span></div><time>${e.time}</time></li>`).join('')
    : '<li class="empty">Nothing yet.</li>';
  S('list').querySelectorAll('li[data-snap="1"]').forEach(li => li.onclick = () => openBig(`/api/snap/${li.dataset.id}.jpg`));
  if(!state.camera){ S('cph').style.display='block'; S('cph').textContent = 'Camera not available' + (state.camera_error ? ' ('+state.camera_error+')' : ''); }
}
function openBig(u){ S('bigimg').src = u; S('big').style.display = 'flex'; }
S('big').onclick = () => S('big').style.display = 'none';

// ---- live camera: refresh a JPEG while the page is visible ----
let camBusy = false;
function camTick(){
  if(document.hidden || camBusy || !state || !state.camera) return;
  camBusy = true;
  const img = new Image();
  img.onload = () => { S('cam').src = img.src; S('cam').style.display='block'; S('ctag').style.display='block'; S('cph').style.display='none'; camBusy = false; };
  img.onerror = () => { camBusy = false; };
  img.src = '/api/camera.jpg?t=' + Date.now();
}
S('cam').onclick = () => openBig(S('cam').src);

// ---- remote look buttons ----
document.querySelectorAll('[data-l]').forEach(b => b.onclick = () => {
  let d = b.dataset.l;
  if(S('mirror').checked){ d = {left:'right', right:'left', 'front-left':'front-right', 'front-right':'front-left'}[d] || d; }
  fetch('/api/look?dir=' + d); if(navigator.vibrate) navigator.vibrate(30);
});
S('mirror').onchange = () => { try{ localStorage.setItem('mirror', S('mirror').checked?'1':'0'); }catch(e){}; forceLatest = true; if(state) render(); };
try{ S('mirror').checked = localStorage.getItem('mirror')==='1'; }catch(e){}
setInterval(tick, 500); setInterval(camTick, 200); tick();
</script></body></html>
"""
_i0 = PAGE.index("const ICON = {")
PHONE = PHONE.replace("__ICON_JS__", PAGE[_i0:PAGE.index("const svg =", _i0)])
