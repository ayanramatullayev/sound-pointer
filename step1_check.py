"""STEP 1 - Is Reachy ready for Sound Pointer?

Checks, in order:
  1. Connection: Lite or Wireless, daemon address, microphone format.
  2. Motors: a short "hello" (look left/right, wiggle antennas).
  3. Direction of arrival (DoA): a guided test. You clap, talk and play a
     ringtone from different sides, and the script measures where Reachy
     thinks each sound came from.

The big question this answers: does Reachy's DoA work for NON-speech sounds
(claps, doorbells, ringtones)? The mic chip is tuned for voices, so we must
check before building on it.

Run:
    python step1_check.py              # full test
    python step1_check.py --no-move    # skip the motor test
    python step1_check.py --live 60    # just show the live direction for 60 s

Results are saved in results/step1_*.  Send me results/step1_report.txt.
"""

import argparse
import csv
import math
import os
import sys
import time

import numpy as np

from common import (
    SR,
    DoaReader,
    ReachyAudio,
    direction_bar,
    direction_word,
    gcc_phat_lag,
    is_wireless,
    rms_db,
    robot_host,
    write_wav,
)

OUT = "results"

# (instruction, expected direction or None, seconds)
PHASES = [
    ("Stay QUIET - measuring background noise", None, 4),
    ("CLAP 3 times on Reachy's LEFT  (your right if you face it), ~1 m away", "left", 9),
    ("CLAP 3 times in FRONT of Reachy, ~1 m away", "front", 9),
    ("CLAP 3 times on Reachy's RIGHT (your left if you face it), ~1 m away", "right", 9),
    ("TALK continuously on Reachy's LEFT", "left", 8),
    ("TALK continuously on Reachy's RIGHT", "right", 8),
    ("Play a RINGTONE / doorbell from your phone on Reachy's LEFT", "left", 10),
    ("Play a RINGTONE / doorbell from your phone on Reachy's RIGHT", "right", 10),
    ("KNOCK on a table on Reachy's LEFT, 3-4 times", "left", 9),
]

TRIGGER_DB = 12.0  # an "event" = this many dB above the background
FRAME = 0.05  # seconds per loudness frame


def say(msg):
    print(msg, flush=True)


def hello_motion(mini):
    from reachy_mini.utils import create_head_pose

    say("\n[2/3] Motor test: look left, right, wiggle antennas ...")
    mini.goto_target(head=create_head_pose(), antennas=np.deg2rad([0, 0]), duration=1.0)
    mini.goto_target(head=create_head_pose(yaw=35), duration=0.8)
    mini.goto_target(head=create_head_pose(yaw=-35), duration=1.2)
    mini.goto_target(head=create_head_pose(pitch=-10), duration=0.8)
    for _ in range(2):
        mini.goto_target(antennas=np.deg2rad([40, -40]), duration=0.3, body_yaw=None)
        mini.goto_target(antennas=np.deg2rad([-40, 40]), duration=0.3, body_yaw=None)
    mini.goto_target(head=create_head_pose(), antennas=np.deg2rad([0, 0]), duration=1.0)
    say("      OK - did the head and both antennas move? (If not: check the daemon / motors.)")


def stereo_between(audio, t0, t1):
    parts = [c for (t, c) in audio.raw if t0 <= t <= t1 + 0.1]
    if not parts:
        return None
    return np.concatenate(parts, axis=0)


def live_view(audio, doa, seconds):
    say(f"\nLive direction for {seconds} s. Make sounds around Reachy. Ctrl+C to stop.\n")
    t_end = time.time() + seconds
    try:
        while time.time() < t_end:
            r = doa.latest()
            lvl = rms_db(audio.ring.last(int(SR * 0.1)))
            if r:
                _, ang, sp = r
                print(f"\r{direction_bar(ang)} {math.degrees(ang):6.1f} deg  {direction_word(ang):5s} "
                      f"speech={'Y' if sp else '-'}  level={lvl:6.1f} dB   ", end="", flush=True)
            else:
                print(f"\rno DoA reading yet   level={lvl:6.1f} dB   ", end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass


def guided_test(audio, doa):
    say("\n[3/3] Direction test. Follow the instructions. Each step has a countdown.")
    say("      Tip: stand about 1 m from Reachy. Keep the room otherwise quiet.\n")
    log_rows = []
    phase_results = []
    floor_db = None

    for idx, (instr, expected, secs) in enumerate(PHASES):
        say(f"\n>>> ({idx + 1}/{len(PHASES)}) {instr}")
        for c in (3, 2, 1):
            say(f"    starting in {c} ...")
            time.sleep(1)
        say("    GO")
        t_start = time.time()
        events = []
        in_event = False
        last_print = 0
        levels = []
        while time.time() - t_start < secs:
            time.sleep(FRAME)
            now = time.time()
            lvl = rms_db(audio.ring.last(int(SR * FRAME)))
            levels.append(lvl)
            r = doa.latest()
            log_rows.append([round(now, 3), idx + 1, round(lvl, 1),
                             round(math.degrees(r[1]), 1) if r else "", int(r[2]) if r else ""])
            if floor_db is not None:
                loud = lvl > floor_db + TRIGGER_DB
                if loud and not in_event:
                    in_event = True
                    events.append(now)
                elif not loud and in_event:
                    in_event = False
            if now - last_print > 0.25:
                last_print = now
                ang = r[1] if r else None
                say(f"    {direction_bar(ang)} {('%6.1f' % math.degrees(ang)) if r else '   ---'} deg "
                    f"speech={'Y' if (r and r[2]) else '-'} level={lvl:6.1f} dB")

        if expected is None:
            floor_db = float(np.percentile(levels, 50))
            say(f"    background noise: {floor_db:.1f} dB  (events must be > {floor_db + TRIGGER_DB:.1f} dB)")
            continue

        # Evaluate this phase
        t_end = time.time()
        all_angles = [x[1] for x in doa.window(t_start, t_end)]
        speech_angles = [x[1] for x in doa.window(t_start, t_end) if x[2]]
        ev_angles, lags = [], []
        for te in events:
            a = doa.estimate(te, te + 0.6)
            if a is not None:
                ev_angles.append(a)
            st = stereo_between(audio, te - 0.05, te + 0.3)
            if st is not None and st.ndim == 2 and st.shape[1] >= 2 and len(st) > 200:
                lags.append(gcc_phat_lag(st[:, 0], st[:, 1], max_lag=8))
        res = {
            "phase": instr,
            "expected": expected,
            "n_events": len(events),
            "event_median_deg": math.degrees(np.median(ev_angles)) if ev_angles else None,
            "speech_median_deg": math.degrees(np.median(speech_angles)) if speech_angles else None,
            "angle_spread_deg": math.degrees(np.std(all_angles)) if len(all_angles) > 1 else None,
            "speech_fraction": (len(speech_angles) / len(all_angles)) if all_angles else 0.0,
            "lags": lags,
        }
        got = res["event_median_deg"]
        res["got_word"] = direction_word(math.radians(got)) if got is not None else "?"
        res["match"] = res["got_word"] == expected
        phase_results.append(res)
        say(f"    -> {len(events)} sound events, Reachy says: {res['got_word']} "
            f"({'%.0f' % got if got is not None else '-'} deg), expected {expected}  "
            f"{'OK' if res['match'] else 'MISS'}")

    return phase_results, log_rows, floor_db


def verdict(phase_results):
    lines = []

    def group(word):
        return [p for p in phase_results if word in p["phase"]]

    for name, key in (("Claps", "CLAP"), ("Speech", "TALK"), ("Ringtone", "RINGTONE"), ("Knocks", "KNOCK")):
        ps = group(key)
        if not ps:
            continue
        ok = sum(p["match"] for p in ps)
        lines.append(f"  {name:9s}: {ok}/{len(ps)} directions correct")
    tonal = group("TALK") + group("RINGTONE")
    bangs = group("CLAP") + group("KNOCK")
    tonal_ok = bool(tonal) and sum(p["match"] for p in tonal) >= len(tonal) - 1
    bangs_ok = bool(bangs) and sum(p["match"] for p in bangs) >= len(bangs) - 1
    lines.append("")
    if tonal_ok and bangs_ok:
        lines.append("VERDICT: DoA works for all sounds -> use the live direction everywhere.")
    elif tonal_ok:
        lines.append("VERDICT: DoA works for tonal sounds (voice, ringtone, doorbell) but not short bangs "
                     "(clap, knock) -> live direction for tonal sounds; teach bangs with --place.")
    else:
        lines.append("VERDICT: DoA unreliable even for voices -> quieter room? mic firmware >= 2.1.0? "
                     "Use --place for every sound.")

    # Plan B hint: does the stereo lag change sign between left and right?
    left_lags = [l for p in phase_results if p["expected"] == "left" for l in p["lags"]]
    right_lags = [l for p in phase_results if p["expected"] == "right" for l in p["lags"]]
    if left_lags and right_lags:
        lm, rm = float(np.median(left_lags)), float(np.median(right_lags))
        lines.append(f"Plan B check: median channel lag LEFT={lm:+.1f}, RIGHT={rm:+.1f} samples -> "
                     + ("channels DO carry direction (plan B possible)." if lm * rm < 0 or abs(lm - rm) >= 2
                        else "channels don't show a clear direction difference."))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-move", action="store_true", help="skip the motor test")
    ap.add_argument("--live", type=int, default=0, help="only show the live DoA for N seconds")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    from reachy_mini import ReachyMini

    say("[1/3] Connecting to Reachy Mini ...")
    with ReachyMini() as mini:
        host = robot_host(mini)
        wireless = is_wireless(mini)
        sr = mini.media.get_input_audio_samplerate()
        ch = mini.media.get_input_channels()
        info = [
            f"Robot type      : {'Wireless' if wireless else 'Lite (USB)'}",
            f"Daemon address  : {host}:8000",
            f"Mic sample rate : {sr} Hz, channels: {ch}",
        ]
        try:
            import importlib.metadata as md
            info.append(f"reachy-mini SDK : {md.version('reachy-mini')}")
        except Exception:  # noqa: BLE001
            pass
        for line in info:
            say("      " + line)

        doa = DoaReader(host).start()
        audio = ReachyAudio(mini, keep_raw_stereo=True).start()
        time.sleep(1.0)
        if not doa.ok:
            say("      [!] No DoA data from the daemon (GET /api/state/doa). "
                "Check that the mic array is detected; firmware must be >= 2.1.0.")
        else:
            say("      DoA endpoint: OK")
        say(f"      Mic level now: {rms_db(audio.ring.last(SR // 2)):.1f} dB")

        if args.live:
            live_view(audio, doa, args.live)
            audio.stop()
            doa.stop()
            return

        if not args.no_move:
            hello_motion(mini)

        try:
            phase_results, log_rows, floor_db = guided_test(audio, doa)
        except KeyboardInterrupt:
            say("\nStopped.")
            audio.stop()
            doa.stop()
            return

        audio.stop()
        doa.stop()

        # Save everything
        if audio.raw:
            stereo = np.concatenate([c for _, c in audio.raw], axis=0)
            write_wav(os.path.join(OUT, "step1_recording.wav"), stereo, sr if sr > 0 else SR)
        with open(os.path.join(OUT, "step1_doa_log.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "phase", "level_db", "doa_deg", "speech"])
            w.writerows(log_rows)

        report = ["SOUND POINTER - STEP 1 REPORT", time.strftime("%Y-%m-%d %H:%M"), ""] + info
        report.append(f"Background noise: {floor_db:.1f} dB" if floor_db is not None else "Background: ?")
        report.append("")
        for p in phase_results:
            report.append(
                f"- {p['phase'][:60]:60s} events={p['n_events']:2d}  got={p['got_word']:5s} "
                f"exp={p['expected']:5s} {'OK ' if p['match'] else 'MISS'} "
                f"ev_med={p['event_median_deg'] if p['event_median_deg'] is None else round(p['event_median_deg'])} "
                f"speech_med={p['speech_median_deg'] if p['speech_median_deg'] is None else round(p['speech_median_deg'])} "
                f"spread={p['angle_spread_deg'] if p['angle_spread_deg'] is None else round(p['angle_spread_deg'])} "
                f"speech%={round(100 * p['speech_fraction'])} lags={p['lags']}"
            )
        report.append("")
        report += verdict(phase_results)
        text = "\n".join(report)
        with open(os.path.join(OUT, "step1_report.txt"), "w") as f:
            f.write(text + "\n")
        say("\n" + text)
        say(f"\nSaved: {OUT}/step1_report.txt, step1_doa_log.csv, step1_recording.wav")


if __name__ == "__main__":
    sys.exit(main())
