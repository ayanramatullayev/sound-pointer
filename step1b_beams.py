"""STEP 1b - Plan B test: do the mic chip's beam angles follow non-speech sounds?

Step 1 showed that Reachy's normal direction value (DOA) only updates for voices.
The XVF3800 mic chip also reports 4 beam angles (AEC_AZIMUTH_VALUES) and their
energies (AEC_SPENERGY_VALUES). One of them is a "free-running" beam that should
follow the loudest sound. This script checks which one (if any) gets claps,
knocks and ringtones right.

Run (Reachy app running, no other app started):
    python step1b_beams.py
    python step1b_beams.py --live 30     # just watch the values

Send me results/step1b_report.txt.
"""

import argparse
import math
import os
import statistics as st
import threading
import time

import requests

HOST = "http://localhost:8000/api"
OUT = "results"

PHASES = [
    ("Stay QUIET (background)", None, 4),
    ("CLAP 3 times on Reachy's LEFT (your right if you face it), ~1 m", "left", 8),
    ("CLAP 3 times in FRONT, ~1 m", "front", 8),
    ("CLAP 3 times on Reachy's RIGHT (your left if you face it), ~1 m", "right", 8),
    ("KNOCK on the table on Reachy's LEFT, 3 times", "left", 8),
    ("KNOCK on the table on Reachy's RIGHT, 3 times", "right", 8),
    ("RINGTONE from your phone on Reachy's LEFT", "left", 8),
    ("RINGTONE from your phone on Reachy's RIGHT", "right", 8),
]
SOURCES = ["beam0", "beam1", "beam2(free)", "beam3(auto)", "max-energy beam", "DOA (speech)"]


def word(rad):
    if rad is None:
        return "?"
    d = math.degrees(rad)
    return "left" if d < 60 else ("right" if d > 120 else "front")


class Poller:
    def __init__(self):
        self.rows = []  # (t, az[4], en[4], doa)
        self.lat = []
        self.err = None
        self.stop = False
        self.s = requests.Session()

    def get(self, name):
        r = self.s.get(f"{HOST}/audio/config/parameter/{name}", timeout=2)
        r.raise_for_status()
        return r.json()["values"]

    def run(self):
        while not self.stop:
            t0 = time.time()
            try:
                az = self.get("AEC_AZIMUTH_VALUES")
                en = self.get("AEC_SPENERGY_VALUES")
                d = self.s.get(f"{HOST}/state/doa", timeout=2).json()
                self.rows.append((time.time(), az, en, d["angle"] if d else None))
                self.lat.append(time.time() - t0)
            except Exception as e:  # noqa: BLE001
                self.err = str(e)
                time.sleep(0.2)
            time.sleep(0.02)

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()
        return self


def angles_of(row):
    _, az, en, doa = row
    i = max(range(4), key=lambda k: en[k])
    return [az[0], az[1], az[2], az[3], az[i], doa]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    p = Poller().start()
    time.sleep(1.5)
    if not p.rows:
        print(f"No data from the mic chip. Error: {p.err}")
        return
    print(f"Reading beams OK, {1 / st.mean(p.lat):.0f} readings/s")

    def line(r):
        a = angles_of(r)
        doa = f"  doa={math.degrees(a[5]):4.0f}" if a[5] is not None else "  doa=--"
        return ("  ".join(f"b{k}={math.degrees(a[k]):4.0f}" for k in range(4))
                + "  energy=" + ",".join(f"{e:.1e}" for e in r[2]) + doa)

    if args.live:
        t_end = time.time() + args.live
        while time.time() < t_end:
            if p.rows:
                print(line(p.rows[-1]))
            time.sleep(0.25)
        p.stop = True
        return

    # loudness proxy for events: total beam energy
    results = []
    floor = None
    for idx, (instr, exp, secs) in enumerate(PHASES):
        print(f"\n>>> ({idx + 1}/{len(PHASES)}) {instr}")
        for c in (3, 2, 1):
            print(f"    {c} ...")
            time.sleep(1)
        print("    GO")
        t0 = time.time()
        while time.time() - t0 < secs:
            time.sleep(0.3)
            if p.rows:
                print("    " + line(p.rows[-1]))
        rows = [r for r in p.rows if t0 <= r[0] <= time.time()]
        tot = [sum(r[2]) for r in rows]
        if exp is None:
            floor = st.median(tot) if tot else 0
            continue
        # events = readings where total energy jumps well above background
        thr = max(floor * 8, (max(tot) if tot else 0) * 0.3)
        ev_times, last = [], -9
        for r, e in zip(rows, tot):
            if e > thr and r[0] - last > 0.5:
                ev_times.append(r[0])
                last = r[0]
        res = {"phase": instr, "exp": exp, "n": len(ev_times), "correct": [0] * len(SOURCES),
               "med": [None] * len(SOURCES)}
        per_src = [[] for _ in SOURCES]
        for te in ev_times:
            win = [r for r in rows if te <= r[0] <= te + 0.5]
            for k in range(len(SOURCES)):
                vals = [angles_of(r)[k] for r in win if angles_of(r)[k] is not None]
                if vals:
                    m = st.median(vals)
                    per_src[k].append(m)
                    if word(m) == exp:
                        res["correct"][k] += 1
        res["med"] = [round(math.degrees(st.median(v))) if v else None for v in per_src]
        results.append(res)
        best = max(range(len(SOURCES)), key=lambda k: res["correct"][k])
        print(f"    -> {len(ev_times)} events; best: {SOURCES[best]} {res['correct'][best]}/{len(ev_times)}")
    p.stop = True

    lines = ["STEP 1b - BEAM TEST", time.strftime("%Y-%m-%d %H:%M"),
             f"readings/s: {1 / st.mean(p.lat):.1f}", ""]
    for r in results:
        lines.append(f"{r['phase'][:55]:55s} exp={r['exp']:5s} events={r['n']:2d}")
        for k, s in enumerate(SOURCES):
            lines.append(f"     {s:16s} {r['correct'][k]:2d}/{r['n']:<2d}  median={r['med'][k]}")
    totals = [sum(r["correct"][k] for r in results) for k in range(len(SOURCES))]
    n_all = sum(r["n"] for r in results)
    lines.append("")
    lines.append("TOTAL correct per source: " + ", ".join(f"{s}={t}/{n_all}" for s, t in zip(SOURCES, totals)))
    best = max(range(len(SOURCES)), key=lambda k: totals[k])
    rate = totals[best] / n_all if n_all else 0
    lines.append(f"BEST: {SOURCES[best]} ({rate:.0%})")
    lines.append("VERDICT: " + ("usable -> use this beam for pointing" if rate >= 0.75
                                else "not reliable -> next: 6-channel raw-mic firmware, or room sensor nodes"))
    text = "\n".join(lines)
    with open(os.path.join(OUT, "step1b_report.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
