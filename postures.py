"""How Reachy reacts to each sound: antenna "body language" + a small head gesture.

Each posture is a list of keyframes: (right_antenna_deg, left_antenna_deg, seconds).
The sequence plays after Reachy has turned toward the sound. Edit freely.

Try one without making the sound:
    python ears.py fake doorbell left

Note: check which way "+" moves the antennas on your robot with the fake
command, then flip the signs here if the shapes look wrong.
"""

# Keep angles within about +-60 deg.
POSTURES = {
    # Doorbell: both antennas up, "ding-dong" double bounce
    "doorbell": [(50, 50, 0.25), (20, 20, 0.15), (50, 50, 0.15), (20, 20, 0.15), (50, 50, 0.2)],
    # Knock: quick sharp taps of one antenna, like knuckles
    "knock": [(45, 0, 0.12), (0, 0, 0.12), (45, 0, 0.12), (0, 0, 0.12), (45, 0, 0.12)],
    # Kettle / boiling: slow rise, "steam" wobble
    "kettle": [(30, -30, 0.4), (-30, 30, 0.4), (30, -30, 0.4), (55, 55, 0.4)],
    # Phone / ringtone: fast vibrate
    "phone": [(30, 30, 0.08), (40, 40, 0.08)] * 5,
    # Alarm / smoke detector: big urgent flapping
    "alarm": [(60, -60, 0.15), (-60, 60, 0.15)] * 4,
    # Someone calling the user's name: friendly, both forward
    "name": [(35, 35, 0.4), (25, 25, 0.3)],
    # Washing machine done: slow happy sway
    "washer": [(40, 10, 0.5), (10, 40, 0.5), (40, 10, 0.5)],
}

# Used for a taught sound that has no entry above
DEFAULT = [(40, 40, 0.3), (15, 15, 0.3), (40, 40, 0.3)]

# Unknown sound: one antenna up, one down = "huh?"
UNKNOWN = [(50, -20, 0.4), (-20, 50, 0.4), (50, -20, 0.4)]

# Head gesture after turning (degrees): a quick nod (known) or tilt (unknown), then back to level.
HEAD_ROLL_UNKNOWN = 15
HEAD_PITCH_ALERT = -8  # slight "look up" for known sounds (negative = up on most units; flip if not)

# How long Reachy keeps looking toward the sound before going back (seconds)
HOLD_SEC = 2.5

# If "level" looks tilted on your robot, correct it here (degrees). The head always returns to this.
HEAD_PITCH_TRIM = 0.0   # + / - nods it down / up (check which way on your unit)
HEAD_ROLL_TRIM = 0.0    # + / - tilts it to one side / the other
