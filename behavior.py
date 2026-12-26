"""cameyes behaviour ("brain"): mood, gaze, blinks, ticks and reactions (v5: reference motion).

Brain.update(dt, metrics, inputs) is the whole behaviour. It touches no device, so the
same code runs live and under --simulate --scenario. app.py collects the metrics
(cpu_load, gpu_load, liquid_temp) and the inputs (cursor, input_idle_s, music, fullscreen).

Durations are counted in frames and converted with cfg["fps"]. Every transition lasts at
least 4 frames, except the blink close (3 frames), which the blink spec fixes.
"""

import logging
import math
import random
import time
from collections import deque

SUBSTEP = 1.0 / 120.0

# Spring channels (omega, zeta): squash and pupil scale
SQUASH_W, SQUASH_Z = 8.0, 0.5
PSCALE_W, PSCALE_Z = 6.0, 0.8

# Smooth channels: time constants in seconds
SHAPE_RISE, SHAPE_FALL = 0.6, 0.4  # lid, crescent, slant, smile
WAKE_FALL_S = 0.25                 # lids open within WAKE_OPEN_S after waking
WAKE_OPEN_S = 0.8
ALERT_AFTER_WAKE_S = 15.0          # no DROWSY or TIRED for 15 s after waking by input
HEAT_RISE, HEAT_FALL = 2.0, 4.0

# v5 saccade: a transition is a sequence of frames with the path fractions
# 0.55, 0.82, 0.95, 1.00 (linear in time between frames). Head channels use 4 frames.
SACCADE_F = 4
PITCH_MOOD_F = 6                   # pitch_mood moves over 6 frames
ACTION_F = 5                       # tick actions and their return
JUMP_F = 4
IN_F, OUT_F = 4, 5                 # reaction entry and exit (joy, mad, surprise, wink)
SACCADE_MIN = 0.08                 # cursor: the head moves only if the smoothed target is this far
CURSOR_TAU_S = 0.15
_CURVE_X = (0.0, 0.25, 0.5, 0.75, 1.0)
_CURVE_Y = (0.0, 0.55, 0.82, 0.95, 1.0)
SWELL_DELTA = 0.15                 # yaw change that swells the leading eye
SWELL_HOLD_F, SWELL_RETURN_F = 2, 4

# Load: EMA of cpu load (GPU ignored) with tau 3 s; sharpness = EMA(0.5 s) - EMA(6 s)
LOAD_TAU_S, FAST_TAU_S, SLOW_TAU_S = 3.0, 0.5, 6.0

# Mood thresholds (activity is the tau-3 s EMA, idle is input_idle_s)
SLEEP_ENTER_LOAD = 0.15
SLEEP_EXIT_LOAD = 0.25
SLEEP_EXIT_IDLE_S = 1.0
# v14: STRAIN is "the CPU works", from about 30 %. Idle load is 4-6 % (p90 of HAPPY 24 %).
STRAIN_ENTER_LOAD, STRAIN_EXIT_LOAD = 0.28, 0.20
STRAIN_MUSIC_ENTER, STRAIN_MUSIC_EXIT = 0.50, 0.40   # with music a light load does not stop the dance
STRAIN_HOLD_S = 2.0
STRAIN_EXIT_HOLD_S = 8.0           # leave only after the load stayed below the exit level this long
# v14 scale: work = 0 at the first load, 1 at the second (6 s average). The face shows the load.
WORK_LOAD = (0.25, 0.90)
WORK_RISE_S, WORK_FALL_S = 1.0, 2.5
STRAIN_LID = (0.12, 0.22)          # lid = a + b*work
STRAIN_SLANT, STRAIN_SLANT_FROM = 0.20, 0.4   # angry inner corner at work 1, starts at this work
STRAIN_PITCH = (-0.03, -0.05)      # head down = a + b*work
STRAIN_SQ = (0.04, -0.05)          # squash at work 1
STRAIN_BREATH_S = 1.7              # breathing period at work 1 (awake 3.0, overheat 1.2)
# v17: with music he breathes to the beat under load: one breath per two hits, down on one, up on
# the next. The phase is caught up by at most this part of the breathing speed, so nothing jerks.
STRAIN_BEAT_CATCH = 0.5
# Long load: after STRAIN_SETTLE_AFTER_S in STRAIN he gets used to it over STRAIN_SETTLE_RAMP_S:
# less anger and fewer pushes; the lids still show the load. Out of STRAIN the timer runs back.
STRAIN_SETTLE_AFTER_S, STRAIN_SETTLE_RAMP_S = 150.0, 20.0
STRAIN_CALM_LID_K, STRAIN_CALM_SLANT_K = 0.85, 0.3

# v15 sleepy lids (droop, slant): an arc with the outer corners down. Without the negative slant
# the eye tilt pulls the lid down at the nose, and a sleepy face reads as an angry one.
SLEEPY_LID = (0.4, -0.5)           # DROWSY, SLEEP, waking up
TIRED_LID = (0.6, -0.2)

# v13 work: under load he is busy, not possessed. Each feature has an "off" value.
WORK_ROUND = 0.8                   # the upper lid line is an arc, not a straight cut (droop units)
WORK_BLINK_K = 1.4                 # concentrating: fewer blinks; off: 1
WORK_TICK_K = 2.0                  # idle actions are this much rarer
WORK_TICKS = (("slight", 2.0), ("curious", 1.0))   # no hops, winks or smiles while working
# Scan: the eyes go along 2-3 lines, then he thinks (up and aside) or checks on the owner.
SCAN_X, SCAN_Y, SCAN_LINE_DY = 0.50, -0.05, 0.10
SCAN_FIX_S, SCAN_THINK_S = (0.55, 0.90), (1.6, 2.8)
SCAN_THINK = (0.55, 0.35)
SCAN_OWNER_P = 0.3                 # chance to look at the owner instead of thinking
SCAN_LOAD_K = (1.6, 0.8)           # length of every look at work 0 and 1: he reads faster under load
SCAN_CALM_K = 1.15                 # settled: every look lasts this much longer
# Push: a short effort - tighter lids, a fine shiver, release. Only from PUSH_FROM (about 50 % load).
PUSH_FROM, PUSH_HOLD_S = 0.4, 0.9
PUSH_EVERY_S, PUSH_LOAD_K = (6.0, 11.0), 2.0   # gap at work 1; this much longer at PUSH_FROM
PUSH_CALM_K = 3.0                  # settled: this much rarer
PUSH_IN_F, PUSH_OUT_F = 5, 8
PUSH_LID, PUSH_SQUINT, PUSH_PITCH, PUSH_SQ = 0.12, 0.06, -0.04, (0.03, -0.04)
PUSH_SHIVER_PX = 1.2
PUSH_BLINK_P = 0.6                 # chance of a blink on the release
# Phew: settled, now and then a sigh, a slow blink and a look at the owner.
PHEW_EVERY_S, PHEW_LOOK_S = (120.0, 240.0), 1.4
# Relief: the load is gone after a long strain - a sigh, a slow blink, a content smile.
RELIEF_MIN_S, RELIEF_GAP_S = 60.0, 120.0   # length of this STRAIN episode, gap between two

SURPRISE_SHARPNESS = 0.35
SURPRISE_HOLD_S = 1.2
SURPRISE_COOLDOWN_S = 20.0

# Blinks: close 3 frames (ease-in), hold and open per kind (frames), gap of a double blink
BLINK_CLOSE_F, BLINK_GAP_F = 3, 1
BLINK_KINDS = {"fast": (0, 5), "normal": (1, 5), "long": (2, 7)}   # (hold, open)
BLINK_MIX_NORMAL = (0.50, 0.35, 0.15)     # fast, normal, long
BLINK_MIX_SLOW = (0.20, 0.20, 0.60)       # TIRED, DROWSY
BLINK_MIX_LONELY = (0.25, 0.25, 0.50)
BLINK_SLOW_SCALE = 1.3
BLINK_DOUBLE_P = 0.15                     # second blink of a double is always fast
BLINK_NO_SMILE = 0.3                      # regular blinks do not start while smile is above this
WINK_SCALE, WINK_HOLD_F, WINK_LID_ADD = 1.3, 3, 0.15

# Joy (wake end, DANCE entry, greet)
JOY_HOLD_S, GREET_HOLD_S = 1.0, 1.2
JOY_PSCALE = 1.1

# DANCE (music). v8: eyes stay open and round (a half smile cut the pupil and read as a squint);
# the joy is a full "^ ^" for DANCE_HAPPY_BEATS beats, v16: every DANCE_HAPPY_GAP_S, on a bar line.
DANCE_SMILE, DANCE_LID = 0.0, 0.0
# v8b: the dance alternates two faces, open eyes and a squint (smile 0.35 from below);
# every "^ ^" switches the face, so the change hides behind it.
DANCE_SQUINT_SMILE = 0.35
DANCE_PSCALE = 1.06                # pupils a little bigger while dancing
DANCE_HAPPY_GAP_S = 30.0           # with or without a tempo (was 16 beats: every 7 s at 140 bpm)
DANCE_BAR_BEATS, DANCE_HAPPY_BEATS = 4, 2
DANCE_HAPPY_FREE_HOLD_S = 1.2      # no tempo: the "^ ^" holds this long
DANCE_WANDER_K = 2.0
DANCE_ROLL = 0.18
DANCE_NOD_PX, DANCE_NOD_SQ = 4.0, 0.04
DANCE_MIN_CONF = 0.2
DANCE_FREE_PERIOD_S = 2.4          # no tempo yet: free sway, half DANCE_ROLL, this period
DANCE_BPM_BLEND_S = 0.5            # tempo appears or goes: the beat weight moves over this time
DANCE_JOY_GAP_S = 60.0             # joy on DANCE entry only if DANCE ended this long ago
# v16 rap (dense bass, media.py): the head nods, sharp down on the hit and slowly back up. A cool
# face: heavy flat lids, no "^ ^", no joy on entry, no side sway.
RAP_LID, RAP_LID_NOD = 0.30, 0.08  # resting lid, and this much more at the bottom of the nod
RAP_SLANT, RAP_SLANT_NOD = -0.12, -0.22   # flat lids: the nod tilts the inner corners down (angry)
RAP_NOD_PITCH = -0.24              # rad at the bottom, down is negative
RAP_NOD_PX, RAP_NOD_SQ = 9.0, -0.05
RAP_DOWN, RAP_UP = 0.22, 0.62      # parts of the period: the drop before the hit, the way back
RAP_LEAD_S = 0.08                  # the frame reaches the LCD later than the sound: nod earlier
RAP_BLEND_S = 0.6                  # sway <-> nod
RAP_CATCH = 0.35                   # the sensor moved to another beat: catch up, periods per second
LID_SMILE_LO, LID_SMILE_HI = 0.1, 0.3   # the lids close as the smile rises over this range

# typing (input < 1 s ago, cursor still >= 1.5 s), gaze down, hold 1.5 s after
TYPING_IDLE_S, TYPING_STILL_S, TYPING_HOLD_S = 1.0, 1.5, 1.5
TYPING_GOAL = (0.0, -0.7)

# dizzy (mouse shake) and mad after it
SHAKE_EPS = 0.01
SHAKE_TURNS, SHAKE_WINDOW_S, SHAKE_SWING = 6, 1.2, 0.08
DIZZY_S, DIZZY_COOLDOWN_S = 2.5, 10.0
DIZZY_RADIUS, DIZZY_RPS = 0.6, 1.5
DIZZY_ROLL, DIZZY_ROLL_HZ = 0.20, 1.2
MAD_S, MAD_SLANT, MAD_LID, MAD_PITCH = 1.5, 0.55, 0.25, -0.10

# yawn (DROWSY periodic, TIRED with chance per episode)
YAWN_S, YAWN_SQ, YAWN_LID, YAWN_PITCH = 2.2, (0.94, 1.12), 0.8, 0.10
YAWN_DROWSY_EVERY_S = (40.0, 90.0)
YAWN_TIRED_CHANCE = 0.3

# WATCH (fullscreen): gaze straight ahead and a little up, fewer blinks
WATCH_GAZE = (0.0, 0.2)
WATCH_BLINK_K = 1.5

# night, local time [01:00, 05:00): TIRED gaps x0.4
NIGHT_HOURS = (1, 5)
NIGHT_TIRED_K = 0.4

# v5 ticks: one action every 5-10 s; the weights are the share of ticks
TICK_MIN_S, TICK_MAX_S = 5.0, 10.0
TICK_WEIGHTS = (("tilt", 2.0), ("slight", 1.0), ("curious", 1.0), ("fidget", 1.0),
                ("jump", 1.0), ("glance", 1.0), ("content", 1.0), ("wink", 0.6))
TICK_ACTIONS = ("tilt", "slight", "curious", "fidget", "jump")   # use the action slot
TILT_AMP, TILT_HOLD = 0.09, (1.4, 1.6)
SLIGHT_AMP, SLIGHT_HOLD = 0.05, (1.4, 1.5)
CURIOUS_ROLL, CURIOUS_YAW = 0.07, 0.08
CURIOUS_ROLL_MAX, CURIOUS_TAU_S, CURIOUS_APPROACH_S, CURIOUS_HOLD_S = 0.13, 0.6, 1.3, 1.0
FIDGET_YAW, FIDGET_HOLD = 0.06, (1.2, 0.3)
JUMP_SQ = (-0.07, -0.03)          # squash at the top of a jump: (0.93, 0.97)
JUMP_Y_PX = 3.0
CONTENT_SMILE, CONTENT_S = 1.0, 0.8   # tick "content": full "^ ^" (no lid change), hold time
CONTENT_IN_F, CONTENT_OUT_F = 5, 6

# v5 LONELY: a long idle with no load. Sadness ramps in over SAD_RISE_S.
SAD_RISE_S, SAD_FALL_S = 20.0, 0.4
SAD_SLANT, SAD_LID, SAD_GY, SAD_PSCALE, SAD_PITCH = -0.45, 0.20, -0.35, 0.08, -0.10
SAD_SEEK_EVERY_S, SAD_SEEK_HOLD_S = (20.0, 40.0), 1.5
SIGH_EVERY_S = (30.0, 60.0)
SIGH_IN_F, SIGH_HOLD_F, SIGH_OUT_F, SIGH_BACK_F = 6, 3, 10, 6
SIGH_SQ_Y = (0.05, -0.04)          # squash_y: inhale, exhale
SIGH_PITCH = (0.05, -0.05)         # head up, head down
SIGH_LID = 0.15

# v5 eye life: microsaccades, slow drift, breathing of the pupil size, lag correction
MICRO_STEP, MICRO_EVERY_S = 0.09, (1.1, 1.5)
DRIFT_AMP, DRIFT_EVERY_S, DRIFT_TAU_S = 0.2, (1.8, 2.7), 0.4
CORR_STEP, CORR_DELAY_S = 0.04, (0.6, 1.0)
PSCALE_BREATH_RANGE, PSCALE_BREATH_EVERY_S, PSCALE_BREATH_TAU_S = (1.0, 1.06), (2.0, 3.0), 0.8
PUPIL_BREATH_Y = 0.12

# v9 life. Each feature is off when its gain is 0.
# Pupil inertia: a spring follows the head rotation; the pupil is shifted by
# (follower - head), so it lags on the move, overshoots a little and settles.
PUPIL_LAG_W, PUPIL_LAG_Z = 10.0, 0.45     # follower spring (omega, zeta)
PUPIL_LAG_KX, PUPIL_LAG_KY = 2.5, 4.5     # pupil units per rad of (follower - head)
PUPIL_LAG_MAX = 0.7                       # clamp of the lag term, pupil units
# Gaze blink: a large gaze jump may start a blink together with the head move.
GAZE_BLINK_MIN = 0.6                      # jump length in gaze units
GAZE_BLINK_P = 0.5                        # chance of a blink on such a jump
GAZE_BLINK_GAP_S = 2.5                    # not this soon after the start of any blink
# Lids follow the gaze: looking down lowers the upper lid a little.
GAZE_LID_MAX = 0.12                       # lid added at full down gaze
GAZE_LID_FROM, GAZE_LID_FULL = 0.15, 0.70 # down gaze (-gy): lid starts / is full
GAZE_LID_DOWN_S, GAZE_LID_UP_S = 0.10, 0.18   # time constants: lid down / back up

# v10 eyes first: the pupils look at the gaze goal at once and cover
# what the head has not turned yet; the head follows later.
EYE_KX, EYE_KY = 1.1, 1.4          # pupil units per gaze unit of (goal - head pose); 0: off
EYE_MAX = 0.85                     # clamp of the eye term, pupil units
EYE_TAU_S = 0.095                  # the eye term chases its goal: 55 % in the first frame
EYE_LEAD_F = 2                     # frames the eyes move before the head starts; 0: off
LEAD_RESET = 0.15                  # a goal that moved this far starts the head wait again
HEAD_STEP_MIN = 0.45               # cursor: the head re-aims when the smoothed target is this far
EYES_ONLY_P = 0.5                  # look-around: chance that a look starts with the eyes only
EYES_SHORT_P = 0.65                # of those: a short glance, the head never follows
EYES_SHORT_S, EYES_LONG_S = (0.6, 0.95), (2.0, 3.5)   # length of an eyes-only look, s
HEAD_FOLLOW_F = 13                 # eyes-only look: the head follows after this many frames
GLANCE_OUT_F, GLANCE_END_F = 9, 14 # tick "glance": the eyes are out until / it ends at (frames)
GLANCE_LEAD_F = 10 ** 6            # tick "glance": the head never follows; 0: the head glances
TYPING_HEAD = 0.5                  # typing: share of the down gaze the head takes; 1: all
EYE_SAG_X, EYE_SAG_Y = 0.15, -0.30 # tired / lonely: the pupils sink aside and down
EYE_SAG_RISE_S, EYE_SAG_FALL_S = 2.5, 0.6

# v11 small life. Each feature has an "off" value.
REFOCUS_MIN = 0.4                  # jump of the look goal (gaze units) that refocuses the pupils
REFOCUS_KICK = 0.9                 # speed kick of the pupil-scale spring, about -6 %; off: 0
JELLY_K = 0.2                      # pupil units per px of (hop offset - its follower); off: 0
JELLY_MAX = 0.4                    # clamp of the jelly term, pupil units
BLINK_SKEW_P = 0.35                # chance that one eye leads in a blink; off: 0
BLINK_SKEW_S = 0.03                # the other eye is this late, s
DREAM_EVERY_S = (40.0, 90.0)       # asleep: a twitch this often
DREAM_YAW = 0.05                   # twitch size, rad; off: 0
GAZE_ROLL_F = 6                    # frames of the head tilt of a gaze move; off: 4
MICRO_2D = True                    # microsaccades in any direction; off: False
MICRO_STEP_Y, MICRO_SKIP_P = 0.05, 0.2

# v5 breathing: awake period 3 s, amp 1; asleep period 5 s, amp 1.3
BREATH_AWAKE = (3.0, 1.0)
BREATH_SLEEP = (5.0, 1.3)
BREATH_PX = 5.0

# v6 owner: the owner sits on the pump's own left = screen right (x +1, fixed in v8).
OWNER_GAZE = (1.0, 0.0)
OWNER_FIRST_S = 1.0                # greet and wake: look at the owner 1 s, then the cursor
# v8 greet and wake are one beat after another, never on top of each other:
# wake = lids open -> double blink -> look at the owner (bigger pupils) -> back -> joy + hop;
# greet = look at the owner (bigger pupils) -> back -> joy + two hops.
OWNER_PSCALE = 1.15                # "oh, it's you": pupils while looking at the owner
OWNER_BACK_F = 2                   # frames of the way back before the joy starts
WAKE_BLINK_F = 18                  # double blink: normal (3 + 1 + 5) + gap 1 + fast (3 + 0 + 5)
SAD_SEEK_DY = 0.1                  # LONELY "ищет тебя": owner x, owner y + 0.1

# v6 startle (inputs["music"]["startle_seq"]): wide eyes, double blink, look at the owner.
# The squash and pupil overrides act on the output: the spring is too slow for 4 frames.
STARTLE_IN_F, STARTLE_OUT_F = 4, 5
STARTLE_HOLD_S = 0.6
STARTLE_BLINK_F = 17               # double fast blink: (3 + 5) + gap 1 + (3 + 5) frames
STARTLE_LOOK_S = 1.2
STARTLE_SQ = (1.06, 1.10)
STARTLE_PSCALE = 0.65
STARTLE_PITCH = 0.08
STARTLE_OFF_Y_PX = 6.0
STARTLE_SLEEP_LID = 0.3            # asleep: lids open to this in STARTLE_IN_F frames
STARTLE_SLEEP_LOOK_X = 0.8         # asleep: look left, then right, STARTLE_SLEEP_LOOK_S each
STARTLE_SLEEP_LOOK_S = 1.0
STARTLE_SLEEP_CLOSE_S = 1.5        # asleep again over 1.5 s

# v6 overheat (config liquid_overheat_c, off below liquid_hot_full_c): on top of any mood
OVERHEAT_C_DEFAULT = 50.0
OVERHEAT_BREATH_S, OVERHEAT_BREATH_AMP = 1.2, 1.4
OVERHEAT_LID, OVERHEAT_DROOP, OVERHEAT_PSCALE = 0.30, 0.5, 0.9
OVERHEAT_SHAKE_EVERY_S = (15.0, 25.0)
OVERHEAT_SHAKE_YAW = 0.08

# v6 break reminder (config break_after_s, break_repeat_s, break_reset_idle_s)
BREAK_ACTIVE_IDLE_S = 120.0        # the session timer runs while input idle is below this
BREAK_STRETCH_IN_F, BREAK_STRETCH_OUT_F = 8, 6
BREAK_STRETCH_SQ = (0.92, 1.12)
BREAK_ROLL = 0.06
BREAK_LOOK_S = 3.0
BREAK_PSCALE = 1.15
WELCOME_S, WELCOME_SMILE = 1.0, 0.8


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def _number(v, default):
    """v as float when it is a real number (not bool, not a string), else default."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return float(default)
    return float(v)


def smoothstep(v, lo, hi):
    if hi <= lo:
        return 1.0 if v >= hi else 0.0
    t = clamp((v - lo) / (hi - lo))
    return t * t * (3.0 - 2.0 * t)


def _nod_curve(p):
    """v16 rap nod: depth 0..1 at the phase p of the nod period, 1 on the hit (p = 0).
    A fast drop into the hit, then a slow way back up."""
    if p < RAP_UP:
        return 1.0 - smoothstep(p, 0.0, RAP_UP)
    x = (p - (1.0 - RAP_DOWN)) / RAP_DOWN
    return x * x if x > 0.0 else 0.0


def _base_curve(x):
    """Ease-out path fraction at normalised time x in 0..1 (piecewise linear)."""
    for i in range(len(_CURVE_X) - 1):
        x0, x1 = _CURVE_X[i], _CURVE_X[i + 1]
        if x <= x1:
            return _CURVE_Y[i] + (_CURVE_Y[i + 1] - _CURVE_Y[i]) * (x - x0) / (x1 - x0)
    return 1.0


class Smooth:
    """Exponential approach to a target with separate rise/fall time constants."""

    def __init__(self, value=0.0, rise=1.0, fall=1.0):
        self.value = value
        self.rise = rise
        self.fall = fall

    def update(self, target, dt):
        tau = self.rise if target > self.value else self.fall
        if tau <= 0:
            self.value = target
            return self.value
        self.value += (target - self.value) * (1.0 - math.exp(-dt / tau))
        return self.value


class Spring:
    """Damped spring a = w^2 (target - x) - 2 z w v, semi-implicit Euler in 1/120 s substeps."""

    def __init__(self, value=0.0, omega=9.0, zeta=0.65):
        self.x = float(value)
        self.v = 0.0
        self.target = float(value)
        self.omega = omega
        self.zeta = zeta

    def step(self, dt):
        n = max(1, int(math.ceil(dt / SUBSTEP)))
        h = dt / n
        w2 = self.omega * self.omega
        c = 2.0 * self.zeta * self.omega
        for _ in range(n):
            a = w2 * (self.target - self.x) - c * self.v
            self.v += a * h
            self.x += self.v * h
        return self.x


class Saccade:
    """One channel. aim() starts a saccade of `frames` frames to a goal (ease-out, no overshoot).
    ease() moves exponentially towards a goal with time constant tau (slow approach)."""

    def __init__(self, value=0.0, fps=13.0):
        self.value = float(value)
        self.goal = float(value)
        self.fps = float(fps)
        self.start = float(value)
        self.frames = SACCADE_F
        self.elapsed = 0.0
        self.mode = None           # None (at rest), "sacc" or "exp"
        self.tau = 1.0

    @property
    def done(self):
        return self.mode is None

    def aim(self, goal, frames=SACCADE_F):
        self.start = self.value
        self.goal = float(goal)
        self.frames = int(frames)
        self.elapsed = 0.0
        self.mode = "sacc"

    def ease(self, goal, tau):
        self.goal = float(goal)
        self.tau = float(tau)
        self.mode = "exp"

    def _progress(self):
        tf = self.elapsed * self.fps
        k = int(math.floor(tf + 1e-9))
        frac = max(0.0, tf - k)
        p0 = _base_curve(k / self.frames)
        p1 = _base_curve((k + 1) / self.frames)
        return p0 + (p1 - p0) * frac

    def step(self, dt):
        if self.mode == "sacc":
            self.elapsed += dt
            if self.elapsed * self.fps >= self.frames - 1e-9:
                self.value = self.goal
                self.mode = None
            else:
                self.value = self.start + (self.goal - self.start) * self._progress()
        elif self.mode == "exp":
            self.value += (self.goal - self.value) * (1.0 - math.exp(-dt / self.tau))
        return self.value


class Script:
    """A sequence written as a generator: each yielded number is the seconds to wait."""

    def __init__(self):
        self.gen = None
        self.wait = 0.0
        self.fresh = False

    @property
    def running(self):
        return self.gen is not None

    def start(self, gen):
        self.gen = gen
        self.wait = 0.0
        self.fresh = True

    def stop(self):
        self.gen = None

    def step(self, dt):
        if self.gen is None:
            return
        if self.fresh:
            self.fresh = False
        else:
            self.wait -= dt
        while self.gen is not None and self.wait <= 0.0:
            try:
                self.wait += next(self.gen)
            except StopIteration:
                self.gen = None


def _is_night():
    return NIGHT_HOURS[0] <= time.localtime().tm_hour < NIGHT_HOURS[1]


class Brain:
    def __init__(self, cfg):
        self.cfg = cfg
        self.fps = float(cfg["fps"])
        self.t = 0.0
        self.mood = "HAPPY"
        self.activity = 0.0
        self.sharp = 0.0
        self._ema = None
        self.hi_t = 0.0
        self.lo_t = 0.0                     # time the load has stayed below STRAIN_EXIT_LOAD
        self.strain_t = 0.0                 # time in STRAIN (runs back outside it)
        self.calm = 0.0                     # settle weight 0..1, see update()
        self.lonely_after = _number(cfg.get("lonely_after_s"), 600.0)

        self.lid = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)
        self.crescent = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)
        self.droop = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)   # 1: outer lid edge sags (tired/asleep)
        self.slant = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)
        self.heat = Smooth(0.0, HEAT_RISE, HEAT_FALL)
        self.smile_base = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)   # DANCE: 0.35
        self.sad = Smooth(0.0, SAD_RISE_S, SAD_FALL_S)          # LONELY weight, 0..1
        self.breath_p = Smooth(1.0, PSCALE_BREATH_TAU_S, PSCALE_BREATH_TAU_S)
        self.drift_y = Smooth(0.0, DRIFT_TAU_S, DRIFT_TAU_S)
        self.oh_w = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)         # overheat weight 0..1
        self.lid_gaze = Smooth(0.0, GAZE_LID_DOWN_S, GAZE_LID_UP_S)   # v9: lid from a down gaze
        self.eye_sag = Smooth(0.0, EYE_SAG_RISE_S, EYE_SAG_FALL_S)   # v10: tired / lonely sag 0..1

        self.squash_x = Spring(1.0, SQUASH_W, SQUASH_Z)
        self.squash_y = Spring(1.0, SQUASH_W, SQUASH_Z)
        self.pscale = Spring(1.0, PSCALE_W, PSCALE_Z)
        self.lag_yaw = Spring(0.0, PUPIL_LAG_W, PUPIL_LAG_Z)      # v9: follower of the head yaw
        self.lag_pitch = Spring(0.0, PUPIL_LAG_W, PUPIL_LAG_Z)    # v9: follower of the head pitch
        self.lag_hop = Spring(0.0, PUPIL_LAG_W, PUPIL_LAG_Z)      # v11: follower of the hop offset, px
        self.jelly_v = 0.0             # v11: last jelly term (for checks and logs)

        fps = self.fps
        # head: gaze (yaw, pitch, off_x, off_y, roll) and the actions on top of it
        self.yaw = Saccade(0.0, fps)
        self.pitch = Saccade(0.0, fps)
        self.off_x = Saccade(0.0, fps)
        self.off_y = Saccade(0.0, fps)
        self.roll_g = Saccade(0.0, fps)
        self.roll_act = Saccade(0.0, fps)
        self.yaw_act = Saccade(0.0, fps)
        self.pitch_mood = Saccade(0.0, fps)
        self.jump = Saccade(0.0, fps)
        # eyes: pupils follow the head with a 1-frame delay; micro and correction on top
        self.pupil_x = Saccade(0.0, fps)
        self.pupil_y = Saccade(0.0, fps)
        self.micro_x = Saccade(0.0, fps)
        self.micro_y = Saccade(0.0, fps)       # v11
        self.corr_x = Saccade(0.0, fps)
        self.corr_y = Saccade(0.0, fps)
        # reactions: entry and exit as saccades
        self.joy = Saccade(0.0, fps)
        self.mad_w = Saccade(0.0, fps)
        self.surp_w = Saccade(0.0, fps)
        self.wink_w = Saccade(0.0, fps)
        self.sigh_sq = Saccade(0.0, fps)
        self.sigh_pitch = Saccade(0.0, fps)
        self.sigh_lid = Saccade(0.0, fps)
        # v6: startle (awake envelope, asleep lids), overheat shake, break ritual, welcome smile
        self.startle_w = Saccade(0.0, fps)
        self.sleep_w = Saccade(0.0, fps)
        self.shake_off = Saccade(0.0, fps)
        self.stretch = Saccade(0.0, fps)
        self.break_roll = Saccade(0.0, fps)
        self.break_pup = Saccade(0.0, fps)
        self.welcome = Saccade(0.0, fps)
        self.content_w = Saccade(0.0, fps)     # tick "content": smile weight 0..1
        self.look_pup = Saccade(0.0, fps)      # v8: greet and wake, bigger pupils on the owner
        self.dream_yaw = Saccade(0.0, fps)     # v11: twitch asleep
        self.work = Smooth(0.0, WORK_RISE_S, WORK_FALL_S)      # v14: 0..1, how hard the CPU works
        self.pitch_work = Smooth(0.0, SHAPE_RISE, SHAPE_FALL)
        self.push = Saccade(0.0, fps)          # v13: effort weight 0..1
        self._tracks = (self.look_pup, self.dream_yaw, self.push,
self.yaw, self.pitch, self.off_x, self.off_y, self.roll_g,
                        self.roll_act, self.yaw_act, self.pitch_mood, self.jump,
                        self.pupil_x, self.pupil_y, self.micro_x, self.micro_y, self.corr_x, self.corr_y,
                        self.joy, self.mad_w, self.surp_w, self.wink_w,
                        self.sigh_sq, self.sigh_pitch, self.sigh_lid,
                        self.startle_w, self.sleep_w, self.shake_off, self.stretch,
                        self.break_roll, self.break_pup, self.welcome, self.content_w)

        self.cursor_last = None
        self.cursor_moved_at = -1e9
        self.wander = (0.0, 0.0)
        self.next_wander = 0.0
        self.glance_t = None
        self.glance_side = 1.0

        self.act = Script()            # tick actions (tilt, slight, curious, fidget, jump, greet)
        self.action_kind = None
        self.action_t0 = 0.0
        self.sigh_script = Script()
        self.startle_script = Script()
        self.shake_script = Script()
        self.break_script = Script()
        self.content_script = Script()  # tick "content": entry, hold, exit of the smile
        self.dream_script = Script()    # v11: twitch asleep
        self.scan_script = Script()     # v13: work gaze, runs all the time in STRAIN
        self.scan_goal = (0.0, 0.0)
        self.scan_head = (0.0, 0.0)     # v13: the head faces the page, the eyes read
        self._head_goal = None          # v13: head goal apart from the look goal, set by _gaze
        self.push_script = Script()     # v13: one effort
        self.next_push = None           # v13: STRAIN, countdown to the next effort
        self.phew_script = Script()     # v13: "phew" (STRAIN) or "relief" (after it)
        self.phew_kind = None
        self.next_phew = None           # v13: settled, countdown to the next "phew"
        self._strain_t0 = 0.0           # v14: start of the STRAIN episode
        self._relief_t = -1e9           # v13: time of the last relief
        self.next_dream = None          # v11: asleep, countdown to the next twitch
        self.next_tick = random.uniform(TICK_MIN_S, TICK_MAX_S)
        self.owner = self._owner_goal()
        self.owner_left = 0.0           # s of "look at the owner" left (greet, wake)
        self.startle_gaze_left = 0.0    # s of owner gaze left in the awake startle
        self.break_gaze_left = 0.0      # s of owner gaze left in the break ritual
        self.sleep_look = None          # asleep startle: gaze goal, None when not looking
        self._startle_seen = 0          # last startle_seq handled
        self.oh_on = False              # overheat state (hysteresis on liquid temperature)
        self.next_shake = None          # overheat: countdown to the next shake off
        self.breath_phase = 0.0         # accumulated, so a change of period does not jump
        self.session_s = 0.0            # break: session timer (input idle below BREAK_ACTIVE_IDLE_S)
        self.break_due = False          # break: reminder waits for HAPPY, TIRED or STRAIN
        self.break_shown = False        # break: a reminder was shown since the last counted break
        self.break_next = None          # break: countdown to the next reminder
        self.break_welcome = False      # break counted: welcome back on the first input
        self.welcome_t = None           # s since the welcome smile started
        self._beat_w = 0.0              # DANCE: weight of the beat sway (0 free sway .. 1 beat)
        self.rap = False                # v16: the music is rap (dense bass)
        self._rap_w = 0.0               # v16: weight of the rap nod (0 sway .. 1 nod)
        self.rap_nod = 0.0              # v16: nod depth 0..1 of this frame, weight included
        self._nod_phase, self._nod_period = 0.0, 0.85   # v16: last nod grid from the sensor
        self._dance_left_t = None       # time DANCE last ended, None before the first DANCE
        self.dance_happy_left = DANCE_HAPPY_GAP_S    # DANCE: s to the next "^ ^"
        self.dance_happy_hold = None    # v8: a "^ ^" waiting for a blink or a joy to end (hold, s)
        self.dance_squint = False       # v8b: dance face, open (False) or squint (True)
        self.dance_roll_v = 0.0         # last DANCE roll and nod (for checks and logs)
        self.dance_nod_v = 0.0

        self.gaze_aim = None
        self.gaze_smooth = None
        self.head_aim = None           # v10: where the head was sent (gaze_aim: the look goal)
        self.wander_eyes = False       # v10: the current look-around starts with the eyes only
        self._lead_f = 0               # v10: frames the eyes lead the head, set by _gaze
        self._head_share = 1.0         # v10: share of the goal the head takes, set by _gaze
        self._lead_t = None            # v10: s since the head wants to move, None: no wish
        self._lead_key = None          # v10: the goal that started the wait
        self._lead_driven = False      # v10: the wait belongs to the cursor mode
        self.eye_x = 0.0               # v10: eye term, pupil units
        self.eye_y = 0.0
        self._sag_side = 1.0           # v10: side of the tired sag, flips every time it starts
        self._sag_on = False
        self._force_aim = False
        self._pupil_pending = None
        self._pupil_goal = (0.0, 0.0)
        self._head_busy = False
        self._settle_left = None
        self._swell = None             # (side, amp, elapsed)
        self._pitch_target = 0.0
        self._mad_on = False
        self._surp_on = False
        self._wink_on = False
        self._smile_out = 0.0

        self.next_micro = random.uniform(*MICRO_EVERY_S)
        self.micro_sign = 1.0
        self.next_drift = random.uniform(*DRIFT_EVERY_S)
        self.next_breath_p = random.uniform(*PSCALE_BREATH_EVERY_S)
        self.drift_target = 0.0
        self.breath_target = 1.0

        self._last_blink_t = -1e9   # v9: self.t at the start of the last blink of any kind
        self._gaze_blink_now = False   # v9: a gaze blink started in this update
        self._blink_skew = 0        # v11: 0 together; -1 the left eye leads, +1 the right eye leads
        self.blink_t = None
        self.blink_double = False
        self.blink_eye = None       # None: both eyes; 0 or 1: wink on that eye
        self.blink_scale = 1.0
        self.blink_dur = self._durations(1.0, *BLINK_KINDS["normal"])
        self.next_blink = self._next_blink_gap()

        self.surprise_t = None
        self.surprise_cool = 0.0
        self.wake_t = None
        self.alert_left = 0.0       # after waking from SLEEP: no DROWSY or TIRED while > 0
        self.sleep_after = 1800.0   # resolved every update: input, then config, then 1800
        self.drowsy_before = 300.0
        self.next_tired = self._tired_gap()   # counts down in HAPPY only
        self.tired_left = 0.0       # > 0 while a TIRED episode runs

        self.joy_timer = None       # seconds since joy started, None when no joy
        self.joy_hold = JOY_HOLD_S
        self.yawn_t = None          # seconds into a yawn, None when not yawning
        self.next_yawn = None       # DROWSY: countdown to the next yawn
        self.dizzy_t = None         # seconds into dizzy, None when not dizzy
        self.dizzy_cool = 0.0       # no new dizzy while > 0
        self.mad_t = None           # seconds into the mad phase after dizzy
        self.shake_x = None
        self.shake_dir = 0
        self.shake_base = 0.0
        self.shake_turns = deque()  # times of sign changes with swing >= SHAKE_SWING
        self.typing_until = -1e9    # gaze down until this time (typing + hold)
        self.typing = False
        self.beat_index = 0
        self.beat_prev = None
        self.next_seek = None       # LONELY: "ищет тебя" countdown
        self.seek_left = 0.0
        self.next_sigh = None       # LONELY: sigh countdown

    # ----- helpers -------------------------------------------------------

    def _frames_s(self, n):
        return n / self.fps

    def _owner_goal(self):
        """Config owner_gaze as a gaze goal (x, y) in [-1, 1]; OWNER_GAZE when missing or bad."""
        v = self.cfg.get("owner_gaze")
        if (isinstance(v, (list, tuple)) and len(v) == 2
                and all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in v)):
            return (clamp(float(v[0]), -1.0, 1.0), clamp(float(v[1]), -1.0, 1.0))
        return OWNER_GAZE

    def _owner_look(self):
        """True while the eyes look at the owner for a reaction (greet, wake, startle, break)."""
        return self.owner_left > 0.0 or self.startle_gaze_left > 0.0 or self.break_gaze_left > 0.0

    def _tired_gap(self):
        gap = random.uniform(*self.cfg["tired_every_s"])
        if _is_night():
            gap *= NIGHT_TIRED_K
        return gap

    def _next_blink_gap(self, mood="HAPPY"):
        gap = self.cfg["blink_interval_s"] + random.uniform(0.0, self.cfg["blink_variation_s"])
        if mood == "WATCH":
            gap *= WATCH_BLINK_K
        elif mood == "STRAIN":
            gap *= WORK_BLINK_K
        return gap

    def _durations(self, scale, hold_f, open_f):
        return tuple(n * scale / self.fps
                     for n in (BLINK_CLOSE_F, hold_f, open_f, BLINK_GAP_F))

    def start_blink(self, kind, scale=1.0, eye=None, double=False, hold_f=None):
        hold, opn = BLINK_KINDS[kind]
        if hold_f is not None:
            hold = hold_f
        self.blink_dur = self._durations(scale, hold, opn)
        self.blink_scale = scale
        self.blink_t = 0.0
        self._last_blink_t = self.t
        self.blink_double = double
        self.blink_eye = eye
        self._blink_skew = 0
        if eye is None and BLINK_SKEW_P > 0.0 and random.random() < BLINK_SKEW_P:
            self._blink_skew = random.choice((-1, 1))
        logging.debug("blink %s x%.1f%s", kind, scale, " double" if double else "")

    def _pick_blink(self, mood):
        if self.oh_on:                         # overheat: only long blinks
            return "long", 1.0
        if mood in ("TIRED", "DROWSY"):
            mix, scale = BLINK_MIX_SLOW, BLINK_SLOW_SCALE
        elif mood == "LONELY":
            mix, scale = BLINK_MIX_LONELY, 1.0
        else:
            mix, scale = BLINK_MIX_NORMAL, 1.0
        r = random.random()
        if r < mix[0]:
            return "fast", scale
        if r < mix[0] + mix[1]:
            return "normal", scale
        return "long", scale

    def _start_wink(self, eye=None):
        if eye is None:
            eye = random.randrange(2)
        self.start_blink("normal", WINK_SCALE, eye, hold_f=WINK_HOLD_F)
        logging.info("reaction: wink %s", "LR"[eye])

    def _gaze_blink_ok(self):
        """v9: True when a blink may ride on a large gaze jump."""
        if self.mood in ("SLEEP", "DANCE", "WATCH") or self.oh_on:
            return False
        if (self.blink_t is not None or self.dizzy_t is not None or self.mad_t is not None
                or self.yawn_t is not None or self.surprise_t is not None
                or self.joy_timer is not None or self.wake_t is not None
                or self.welcome_t is not None):
            return False
        if (self.startle_script.running or self.break_script.running
                or self.content_script.running):
            return False
        if self.act.running and self.action_kind in ("greet", "wake"):
            return False
        if self._smile_out > BLINK_NO_SMILE:
            return False
        return self.t - self._last_blink_t >= GAZE_BLINK_GAP_S

    def _blink_value(self, dt):
        """0 = open, 1 = shut."""
        if self.blink_t is None:
            return 0.0
        self.blink_t += dt
        close, hold, opn, gap = self.blink_dur
        t = self.blink_t
        if t < 0.0:
            return 0.0
        if t < close:
            return (t / close) ** 2
        if t < close + hold:
            return 1.0
        if t < close + hold + opn:
            x = (t - close - hold) / opn
            return (1.0 - x) ** 2
        if self.blink_double:
            self.blink_double = False
            self.blink_dur = self._durations(self.blink_scale, *BLINK_KINDS["fast"])
            self.blink_t = -gap
            return 0.0
        self.blink_t = None
        self.blink_eye = None
        return 0.0

    def _blink_at(self, t):
        """v11: blink value at time t of the running blink (no state change)."""
        close, hold, opn, gap = self.blink_dur
        if t < 0.0:
            return 0.0
        if t < close:
            return (t / close) ** 2
        if t < close + hold:
            return 1.0
        if t < close + hold + opn:
            return (1.0 - (t - close - hold) / opn) ** 2
        return 0.0

    def _start_joy(self, source, hold):
        self.joy_timer = 0.0
        self.joy_hold = hold
        self.joy.aim(1.0, IN_F)
        logging.info("reaction: joy (%s)", source)

    def _start_greet(self):
        logging.info("reaction: greet (owner %.1f s, then joy and two hops)", OWNER_FIRST_S)
        self.alert_left = ALERT_AFTER_WAKE_S
        self.glance_t = None
        self.owner_left = OWNER_FIRST_S         # owner first (1 s), then the cursor
        self.cursor_moved_at = self.t
        self._force_aim = True
        self._start_action("greet", self._gen_greet())

    def _gen_greet(self):
        """Look at the owner with bigger pupils, come back, then joy and two hops."""
        self.look_pup.aim(1.0, SACCADE_F)
        yield OWNER_FIRST_S
        self.look_pup.aim(0.0, SACCADE_F)
        yield self._frames_s(OWNER_BACK_F)
        self._start_joy("greet", GREET_HOLD_S)
        yield from self._gen_jumps(2)

    def _gen_wake(self):
        """Lids open, a double blink, look at the owner, come back, then joy and a hop."""
        yield WAKE_OPEN_S
        self.start_blink("normal", double=True)
        yield self._frames_s(WAKE_BLINK_F)
        self.owner_left = OWNER_FIRST_S
        self.look_pup.aim(1.0, SACCADE_F)
        yield OWNER_FIRST_S
        self.look_pup.aim(0.0, SACCADE_F)
        yield self._frames_s(OWNER_BACK_F)
        self._start_joy("wake", JOY_HOLD_S)
        yield from self._gen_jumps(1)

    def start_yawn(self):
        self.yawn_t = 0.0
        logging.info("reaction: yawn")

    # ----- actions and sigh (generators) ---------------------------------

    def _start_action(self, kind, gen):
        if self.act.running:
            self._cancel_action()
        self.act.start(gen)
        self.action_kind = kind
        self.action_t0 = self.t

    def _cancel_action(self):
        self.act.stop()
        self.action_kind = None
        self.roll_act.aim(0.0, ACTION_F)
        self.yaw_act.aim(0.0, ACTION_F)
        self.jump.aim(0.0, JUMP_F)
        self.look_pup.aim(0.0, SACCADE_F)

    def _gen_tilt(self, s, amp, hold1, hold2):
        tr = self._frames_s(ACTION_F)
        self.roll_act.aim(s * amp, ACTION_F)
        yield tr + hold1
        self.roll_act.aim(-s * amp, ACTION_F)
        yield tr + hold2
        self.roll_act.aim(0.0, ACTION_F)
        yield tr

    def _gen_curious(self, s):
        tr = self._frames_s(ACTION_F)
        self.roll_act.aim(s * CURIOUS_ROLL, ACTION_F)
        self.yaw_act.aim(s * CURIOUS_YAW, ACTION_F)
        yield tr
        self.roll_act.ease(s * CURIOUS_ROLL_MAX, CURIOUS_TAU_S)
        yield CURIOUS_APPROACH_S + CURIOUS_HOLD_S
        self.roll_act.aim(0.0, ACTION_F)
        self.yaw_act.aim(0.0, ACTION_F)
        yield tr

    def _gen_fidget(self, s):
        tr = self._frames_s(ACTION_F)
        self.yaw_act.aim(s * FIDGET_YAW, ACTION_F)
        yield tr + FIDGET_HOLD[0]
        self.yaw_act.aim(-s * FIDGET_YAW, ACTION_F)
        yield tr + FIDGET_HOLD[1]
        self.yaw_act.aim(0.0, ACTION_F)
        yield tr

    def _gen_content(self):
        """Content smile: 0.6 in 5 frames, hold 0.8 s, back in 6 frames. The lids do not move."""
        self.content_w.aim(CONTENT_SMILE, CONTENT_IN_F)
        yield self._frames_s(CONTENT_IN_F) + CONTENT_S
        self.content_w.aim(0.0, CONTENT_OUT_F)
        yield self._frames_s(CONTENT_OUT_F)

    def _gen_dream(self, s):
        """v11: a twitch asleep - a small quick turn, a smaller one back, then rest."""
        tr = self._frames_s(SACCADE_F)
        self.dream_yaw.aim(s * DREAM_YAW, SACCADE_F)
        yield tr + 0.15
        self.dream_yaw.aim(-0.6 * s * DREAM_YAW, SACCADE_F)
        yield tr + 0.10
        self.dream_yaw.aim(0.0, ACTION_F)
        yield self._frames_s(ACTION_F)

    def _gen_jumps(self, n):
        tr = self._frames_s(JUMP_F)
        for _ in range(n):
            self.jump.aim(1.0, JUMP_F)
            yield tr
            self.jump.aim(0.0, JUMP_F)
            yield tr

    def _start_sigh(self):
        logging.info("reaction: sigh")
        self.sigh_script.start(self._gen_sigh())

    def _stop_sigh(self):
        self.sigh_script.stop()
        self.sigh_sq.aim(0.0, SIGH_BACK_F)
        self.sigh_pitch.aim(0.0, SIGH_BACK_F)
        self.sigh_lid.aim(0.0, SIGH_BACK_F)

    # ----- v13: work under load (generators) ------------------------------

    def _gen_scan(self):
        """Endless work gaze: 2-3 lines left to right, then a thinking look or the owner."""
        while True:
            y = SCAN_Y
            for _ in range(random.randint(2, 3)):
                self.scan_head = (0.0, y)
                n = random.randint(3, 4)
                for i in range(n):
                    x = SCAN_X * (2.0 * i / (n - 1) - 1.0)
                    self.scan_goal = (x + random.uniform(-0.06, 0.06), y + random.uniform(-0.03, 0.03))
                    yield random.uniform(*SCAN_FIX_S) * self._scan_k()
                y -= SCAN_LINE_DY
            if random.random() < SCAN_OWNER_P:
                self.scan_goal = self.owner
            else:
                self.scan_goal = (random.choice((-1.0, 1.0)) * SCAN_THINK[0], SCAN_THINK[1])
            self.scan_head = self.scan_goal
            yield random.uniform(*SCAN_THINK_S) * self._scan_k()

    def _scan_k(self):
        k = SCAN_LOAD_K[0] + (SCAN_LOAD_K[1] - SCAN_LOAD_K[0]) * self.work.value
        return k * (1.0 + (SCAN_CALM_K - 1.0) * self.calm)

    def _push_gap(self):
        x = clamp((self.work.value - PUSH_FROM) / (1.0 - PUSH_FROM))
        return (random.uniform(*PUSH_EVERY_S) * (PUSH_LOAD_K + (1.0 - PUSH_LOAD_K) * x)
                * (1.0 + (PUSH_CALM_K - 1.0) * self.calm))

    def _gen_push(self):
        self.push.aim(1.0, PUSH_IN_F)
        yield self._frames_s(PUSH_IN_F) + PUSH_HOLD_S
        self.push.aim(0.0, PUSH_OUT_F)
        yield self._frames_s(2)
        if self.blink_t is None and random.random() < PUSH_BLINK_P:
            self.start_blink("normal")
            self.next_blink = self._next_blink_gap(self.mood)
        yield self._frames_s(PUSH_OUT_F - 2)

    def _gen_phew(self):
        yield from self._gen_sigh()
        self._slow_blink()
        yield self._frames_s(BLINK_CLOSE_F)
        self.owner_left = PHEW_LOOK_S
        yield PHEW_LOOK_S

    def _gen_relief(self):
        yield from self._gen_sigh()
        self._slow_blink()
        yield self._frames_s(sum(BLINK_KINDS["long"]) + BLINK_CLOSE_F) * BLINK_SLOW_SCALE + 0.2
        if not self.content_script.running and self.joy_timer is None:
            self.content_script.start(self._gen_content())

    def _slow_blink(self):
        if self.blink_t is None:
            self.start_blink("long", BLINK_SLOW_SCALE)
            self.next_blink = self._next_blink_gap(self.mood)

    def _start_phew(self, kind):
        logging.info("reaction: %s", kind)
        self.phew_kind = kind
        self.phew_script.start(self._gen_phew() if kind == "phew" else self._gen_relief())

    def _reaction_busy(self):
        """True while a reaction owns the face: no push and no phew on top of it."""
        return (self.dizzy_t is not None or self.mad_t is not None or self.yawn_t is not None
                or self.surprise_t is not None or self.joy_timer is not None
                or self.startle_script.running or self.shake_script.running
                or self.push_script.running or self.phew_script.running
                or self.break_script.running or self._owner_look())

    def _update_work(self, dt, mood):
        """STRAIN: the scan runs all the time, pushes from about 50 % load, settled: a rare "phew"."""
        load = self._ema[2]
        self.work.update(clamp((load - WORK_LOAD[0]) / (WORK_LOAD[1] - WORK_LOAD[0]))
                         if mood == "STRAIN" else 0.0, dt)
        self.pitch_work.update(STRAIN_PITCH[0] + STRAIN_PITCH[1] * self.work.value
                               if mood == "STRAIN" else 0.0, dt)
        if self.phew_script.running and mood not in (
                ("STRAIN",) if self.phew_kind == "phew" else ("HAPPY", "TIRED")):
            self.phew_script.stop()
            self._stop_sigh()
        if mood == "STRAIN":
            if not self.scan_script.running:
                self.scan_script.start(self._gen_scan())
            if self.next_push is None:
                self.next_push = self._push_gap()
                self.next_phew = random.uniform(*PHEW_EVERY_S)
            if self.work.value >= PUSH_FROM:
                self.next_push -= dt
                if self.next_push <= 0.0 and not self._reaction_busy():
                    self.next_push = self._push_gap()
                    logging.debug("reaction: push")
                    self.push_script.start(self._gen_push())
            if self.calm >= 1.0:
                self.next_phew -= dt
                if self.next_phew <= 0.0 and not self._reaction_busy():
                    self.next_phew = random.uniform(*PHEW_EVERY_S)
                    self._start_phew("phew")
        elif self.next_push is not None:
            self.next_push = self.next_phew = None
            self.scan_script.stop()
            self.push_script.stop()
            self.push.aim(0.0, PUSH_OUT_F)
        self.scan_script.step(dt)
        self.push_script.step(dt)
        self.phew_script.step(dt)

    # ----- v6: startle, overheat shake, break ritual (generators) --------

    def _gen_startle(self):
        """Awake: eyes wide, head back (4 frames), hold 0.6 s, double blink, look at the owner
        1.2 s, then back to normal in 5 frames."""
        self.startle_w.aim(1.0, STARTLE_IN_F)
        yield self._frames_s(STARTLE_IN_F) + STARTLE_HOLD_S
        self.start_blink("fast", double=True)
        yield self._frames_s(STARTLE_BLINK_F)
        self.startle_gaze_left = STARTLE_LOOK_S
        yield STARTLE_LOOK_S
        self.startle_w.aim(0.0, STARTLE_OUT_F)
        yield self._frames_s(STARTLE_OUT_F)

    def _gen_startle_sleep(self):
        """Asleep: lids open to 0.3 in 4 frames, look left and right 1 s each, asleep again in 1.5 s."""
        self.sleep_w.aim(1.0, STARTLE_IN_F)
        yield self._frames_s(STARTLE_IN_F)
        self.sleep_look = (-STARTLE_SLEEP_LOOK_X, 0.0)
        yield STARTLE_SLEEP_LOOK_S
        self.sleep_look = (STARTLE_SLEEP_LOOK_X, 0.0)
        yield STARTLE_SLEEP_LOOK_S
        self.sleep_look = None
        self.sleep_w.aim(0.0, max(STARTLE_OUT_F, int(round(STARTLE_SLEEP_CLOSE_S * self.fps))))
        yield STARTLE_SLEEP_CLOSE_S

    def _start_startle(self, db):
        logging.info("reaction: startle (+%.0f dB)", db)
        if self.mood == "SLEEP":
            self.startle_script.start(self._gen_startle_sleep())
        else:
            self.startle_script.start(self._gen_startle())

    def _stop_startle(self):
        self.startle_script.stop()
        self.startle_gaze_left = 0.0
        self.sleep_look = None
        self.startle_w.aim(0.0, STARTLE_OUT_F)
        self.sleep_w.aim(0.0, STARTLE_OUT_F)

    def _gen_shake_off(self):
        """Overheat: yaw +-0.08 back and forth twice, 4 frames a step, then back to centre."""
        for s in (1.0, -1.0, 1.0, -1.0):
            self.shake_off.aim(s * OVERHEAT_SHAKE_YAW, SACCADE_F)
            yield self._frames_s(SACCADE_F)
        self.shake_off.aim(0.0, SACCADE_F)
        yield self._frames_s(SACCADE_F)

    def _gen_break(self):
        """Break reminder, about 6 s: yawn, stretch (8 frames), roll sway twice, back (6 frames),
        look at the owner for 3 s with bigger pupils, then a slow double blink."""
        self.start_yawn()
        yield YAWN_S
        self.stretch.aim(1.0, BREAK_STRETCH_IN_F)
        yield self._frames_s(BREAK_STRETCH_IN_F)
        for s in (1.0, -1.0, 1.0, -1.0):
            self.break_roll.aim(s * BREAK_ROLL, SACCADE_F)
            yield self._frames_s(SACCADE_F)
        self.break_roll.aim(0.0, SACCADE_F)
        yield self._frames_s(SACCADE_F)
        self.stretch.aim(0.0, BREAK_STRETCH_OUT_F)
        yield self._frames_s(BREAK_STRETCH_OUT_F)
        self.break_gaze_left = BREAK_LOOK_S
        self.break_pup.aim(1.0, SACCADE_F)
        yield BREAK_LOOK_S
        self.break_pup.aim(0.0, SACCADE_F)
        yield self._frames_s(SACCADE_F)
        self.start_blink("normal", BLINK_SLOW_SCALE, double=True)

    def _break_busy(self):
        return (self.dizzy_t is not None or self.mad_t is not None or self.yawn_t is not None
                or self.surprise_t is not None or self.joy_timer is not None
                or self.wake_t is not None or self.act.running or self.startle_script.running
                or self.shake_script.running or self.break_script.running
                or self.push_script.running or self.phew_script.running)

    def _start_break(self):
        logging.info("reaction: break reminder (%d min)", int(self.session_s // 60))
        self.break_script.start(self._gen_break())
        self.break_due = False
        self.break_shown = True
        self.break_next = _number(self.cfg.get("break_repeat_s"), 600.0)

    def _stop_break(self):
        self.break_script.stop()
        self.break_gaze_left = 0.0
        self.stretch.aim(0.0, BREAK_STRETCH_OUT_F)
        self.break_roll.aim(0.0, SACCADE_F)
        self.break_pup.aim(0.0, SACCADE_F)

    def _gen_sigh(self):
        self.sigh_sq.aim(SIGH_SQ_Y[0], SIGH_IN_F)
        self.sigh_pitch.aim(SIGH_PITCH[0], SIGH_IN_F)
        yield self._frames_s(SIGH_IN_F + SIGH_HOLD_F)
        self.sigh_sq.aim(SIGH_SQ_Y[1], SIGH_OUT_F)
        self.sigh_pitch.aim(SIGH_PITCH[1], SIGH_OUT_F)
        self.sigh_lid.aim(SIGH_LID, SIGH_OUT_F)
        yield self._frames_s(SIGH_OUT_F)
        self.sigh_sq.aim(0.0, SIGH_BACK_F)
        self.sigh_pitch.aim(0.0, SIGH_BACK_F)
        self.sigh_lid.aim(0.0, SIGH_BACK_F)
        yield self._frames_s(SIGH_BACK_F)

    # ----- load and mood -------------------------------------------------

    def _update_load(self, raw, dt, music=False):
        e = self._ema
        if e is None:
            e = self._ema = [raw, raw, raw]
        else:
            for i, tau in enumerate((LOAD_TAU_S, FAST_TAU_S, SLOW_TAU_S)):
                e[i] += (raw - e[i]) * (1.0 - math.exp(-dt / tau))
        self.activity = e[0]
        self.sharp = e[1] - e[2]
        enter = STRAIN_MUSIC_ENTER if music else STRAIN_ENTER_LOAD
        leave = STRAIN_MUSIC_EXIT if music else STRAIN_EXIT_LOAD
        self.hi_t = self.hi_t + dt if self.activity > enter else 0.0
        self.lo_t = self.lo_t + dt if self.activity < leave else 0.0

    def _lonely_enabled(self):
        return self.lonely_after < self.sleep_after - self.drowsy_before

    def _next_mood(self, idle, music, fullscreen):
        act = self.activity
        cur = self.mood
        # Listening to music or watching a fullscreen window: no entry into SLEEP, DROWSY or LONELY.
        blocked = music or fullscreen

        # SLEEP: enter on long idle with low load; leave on any input or high load.
        if cur == "SLEEP":
            if not (idle < SLEEP_EXIT_IDLE_S or act > SLEEP_EXIT_LOAD):
                return "SLEEP"
            return "HAPPY"                      # woken: straight to HAPPY
        elif act < SLEEP_ENTER_LOAD and idle > self.sleep_after and not blocked:
            return "SLEEP"

        # STRAIN: the CPU works; leave only after the load stayed low for STRAIN_EXIT_HOLD_S.
        if cur == "STRAIN":
            if self.lo_t < STRAIN_EXIT_HOLD_S:
                return "STRAIN"
        elif self.hi_t > STRAIN_HOLD_S:
            return "STRAIN"

        # DROWSY: low load and idle close to sleep_after; leave on any input or high load.
        if cur == "DROWSY":
            if idle < SLEEP_EXIT_IDLE_S or act > SLEEP_EXIT_LOAD or blocked:
                return "HAPPY"
            return "DROWSY"
        if (self.alert_left <= 0.0 and act < SLEEP_ENTER_LOAD
                and idle > self.sleep_after - self.drowsy_before and not blocked):
            return "DROWSY"

        # DANCE: music playing; WATCH: fullscreen window.
        if music:
            return "DANCE"
        if fullscreen:
            return "WATCH"

        # LONELY: long idle with low load; leave on any input or load (greet on input).
        if self._lonely_enabled():
            if cur == "LONELY":
                if idle < SLEEP_EXIT_IDLE_S or act > SLEEP_EXIT_LOAD:
                    return "HAPPY"
                return "LONELY"
            if (self.alert_left <= 0.0 and act < SLEEP_EXIT_LOAD
                    and idle > self.lonely_after):
                return "LONELY"

        # TIRED: only as a timed episode, started and ended in update().
        if cur == "TIRED" and self.tired_left > 0.0:
            return "TIRED"
        return "HAPPY"

    def _on_mood_change(self, prev, new, idle, liquid):
        logging.info("mood %s -> %s | activity %.2f, input idle %.0f s, liquid %s",
                     prev, new, self.activity, idle,
                     "n/a" if liquid is None else "%.1f C" % liquid)
        if prev == "SLEEP":
            self.wake_t = 0.0
            self.alert_left = ALERT_AFTER_WAKE_S
            self.cursor_moved_at = self.t
            self.glance_t = None
            self._start_action("wake", self._gen_wake())
            logging.info("reaction: wake (lids open in %.1f s, double blink, owner %.1f s, joy)",
                         WAKE_OPEN_S, OWNER_FIRST_S)
        elif prev in ("LONELY", "DROWSY") and new == "HAPPY" and idle < SLEEP_EXIT_IDLE_S:
            self._start_greet()
        if (prev == "STRAIN" and new == "HAPPY" and self.t - self._strain_t0 >= RELIEF_MIN_S
                and self.t - self._relief_t >= RELIEF_GAP_S and not self._reaction_busy()):
            self._relief_t = self.t
            self._start_phew("relief")
        if new == "STRAIN":
            self._strain_t0 = self.t
        if prev == "SLEEP" or new == "SLEEP":
            self._stop_startle()                   # a startle never crosses the sleep boundary
        if new == "SLEEP":
            self.blink_t = None
            self.blink_eye = None
            self.glance_t = None
            self.yawn_t = None
            self.dizzy_t = None
            self.mad_t = None
            self._cancel_action()
            self._stop_break()
            self.content_script.stop()
            self.content_w.aim(0.0, CONTENT_OUT_F)
        if prev == "DANCE":
            self._dance_left_t = self.t
        if new == "DANCE":
            # joy on entry, but not again within DANCE_JOY_GAP_S of leaving DANCE (first entry: always)
            if (not self.rap and (self._dance_left_t is None
                                  or self.t - self._dance_left_t >= DANCE_JOY_GAP_S)):
                self._start_joy("music", JOY_HOLD_S)

    def _channels(self, mood):
        """Targets for lid, crescent, slant, mood pitch (the reaction parts come from tracks)."""
        work = self.work.value
        if mood == "SLEEP":
            lid, crescent = 1.0, 1.0
        elif mood == "DROWSY":
            lid, crescent = 0.6, 0.0
        elif mood == "TIRED":
            lid, crescent = 0.3, 0.0
        elif mood == "STRAIN":
            lid = (STRAIN_LID[0] + STRAIN_LID[1] * work) * (1.0 + (STRAIN_CALM_LID_K - 1.0) * self.calm)
            crescent = 0.0
        elif mood == "DANCE":
            lid, crescent = (RAP_LID if self.rap else DANCE_LID), 0.0
        else:
            lid, crescent = 0.0, 0.0
        slant = 0.0
        if mood in ("DROWSY", "SLEEP") or self.wake_t is not None:
            slant = SLEEPY_LID[1]
        elif mood == "TIRED":
            slant = TIRED_LID[1]
        elif mood == "STRAIN":
            slant = (STRAIN_SLANT * clamp((work - STRAIN_SLANT_FROM) / (1.0 - STRAIN_SLANT_FROM))
                     * (1.0 + (STRAIN_CALM_SLANT_K - 1.0) * self.calm))
        elif mood == "DANCE" and self.rap:
            slant = RAP_SLANT
        pitch = {"DROWSY": -0.12, "TIRED": -0.05}.get(mood, 0.0)
        return lid, crescent, slant, pitch

    # ----- gaze, ticks, cursor -------------------------------------------

    def _track_cursor(self, cursor):
        if cursor is None:
            return
        if cursor != self.cursor_last:
            self.cursor_moved_at = self.t
        self.cursor_last = cursor

    def _track_shake(self, x):
        """Horizontal mouse shake: sign changes of the cursor speed with swing >= 0.08."""
        prev = self.shake_x
        self.shake_x = x
        if prev is None:
            return
        dx = x - prev
        if abs(dx) < SHAKE_EPS:
            return
        d = 1 if dx > 0 else -1
        if self.shake_dir == 0:
            self.shake_dir = d
            self.shake_base = prev
            return
        if d == self.shake_dir:
            return
        swing = abs(prev - self.shake_base)       # from the previous turn to this one
        self.shake_dir = d
        self.shake_base = prev
        if swing < SHAKE_SWING:
            return
        self.shake_turns.append(self.t)
        while self.shake_turns and self.t - self.shake_turns[0] > SHAKE_WINDOW_S:
            self.shake_turns.popleft()
        if (len(self.shake_turns) >= SHAKE_TURNS and self.dizzy_t is None
                and self.dizzy_cool <= 0.0):
            self.dizzy_t = 0.0
            self.dizzy_cool = DIZZY_COOLDOWN_S
            self.mad_t = None
            self.shake_turns.clear()
            logging.info("reaction: dizzy")

    def _gaze(self, dt, cursor, mood, typing_now):
        """Gaze goal (gx, gy) and whether it follows the cursor (driven).
        v10: also sets self._lead_f (frames the eyes lead the head) and self._head_share."""
        cfg = self.cfg
        calm = mood in ("DANCE", "WATCH")              # v10: no eyes-first model here
        self._lead_f = 0 if calm else EYE_LEAD_F
        self._head_share = 1.0
        self._head_goal = None
        if mood == "WATCH":
            self.glance_t = None
            return WATCH_GAZE[0], clamp(WATCH_GAZE[1] + cfg["gaze_up"], -1.0, 1.0), False

        cursor_active = cursor is not None and self.t - self.cursor_moved_at < cfg["cursor_idle_s"]
        typing_hold = self.t < self.typing_until and not cursor_active
        driven = False
        if self.mad_t is not None and cursor is not None:
            gx, gy = cursor[0], cursor[1] * 0.5          # mad: look at the cursor
            driven = True
        elif typing_now or typing_hold:
            gx, gy = TYPING_GOAL                         # typing overrides the cursor (check 3)
            self._head_share = TYPING_HEAD               # v10: the eyes take the rest
        elif self._owner_look():
            gx, gy = self.owner                          # v6: owner on greet, wake, startle, break
        elif cursor_active:
            gx, gy = cursor[0], cursor[1] * 0.5          # monitor is above the pump: halve the vertical
            driven = True
        elif mood == "STRAIN":
            gx, gy = self.scan_goal                      # v13: busy, see _gen_scan
            self._head_goal = self.scan_head
        else:
            self.next_wander -= dt
            if self.next_wander <= 0.0:
                k = 2.0 if mood in ("TIRED", "DROWSY", "LONELY") else 1.0   # sleepy: looks around less
                if mood == "DANCE":
                    k = DANCE_WANDER_K
                self.next_wander = k * random.uniform(
                    cfg["idle_interval_s"], cfg["idle_interval_s"] + cfg["idle_variation_s"])
                if random.random() < 0.4:
                    self.wander = self.owner          # look at the owner (40 % of the time)
                else:
                    self.wander = (random.uniform(-0.8, 0.8), random.uniform(-0.35, 0.25))
                # v10: a look may start with the eyes only (half as often when sleepy)
                p = EYES_ONLY_P * (0.5 if k > 1.0 else 1.0)
                self.wander_eyes = (not calm) and p > 0.0 and random.random() < p
                if self.wander_eyes:
                    if random.random() < EYES_SHORT_P:
                        self.next_wander = random.uniform(*EYES_SHORT_S)   # the head never follows
                    else:
                        self.next_wander = random.uniform(*EYES_LONG_S)    # the head follows later
            if self.seek_left > 0.0:
                gx, gy = self.owner[0], self.owner[1] + SAD_SEEK_DY   # LONELY: "ищет тебя"
            else:
                gx = self.wander[0]
                gy = self.wander[1] + SAD_GY * self.sad.value   # LONELY: looks down on average
                if self.wander_eyes and not calm:
                    self._lead_f = HEAD_FOLLOW_F
        if (self.glance_t is not None and not (typing_now or typing_hold or self.mad_t is not None)
                and not self._owner_look()):
            self.glance_t += dt
            if self.glance_t < GLANCE_OUT_F / self.fps:
                gx = self.glance_side * 0.8              # out, v10: with the eyes only
                self._head_goal = None
                driven = False
                self._lead_f = GLANCE_LEAD_F
                self._head_share = 1.0
            elif self.glance_t >= GLANCE_END_F / self.fps:
                self.glance_t = None                     # back
        return gx, clamp(gy + cfg["gaze_up"], -1.0, 1.0), driven

    def _aim_gaze(self, g):
        gx, gy = g
        prev = self.head_aim
        if prev is not None and GAZE_BLINK_P > 0.0:
            jump = math.hypot(gx - prev[0], gy - prev[1])
            if (jump >= GAZE_BLINK_MIN and self._gaze_blink_ok()
                    and random.random() < GAZE_BLINK_P):
                if self.mood in ("TIRED", "DROWSY", "LONELY"):
                    kind, scale = self._pick_blink(self.mood)
                else:
                    kind, scale = "fast", 1.0
                self.start_blink(kind, scale)
                self.next_blink = self._next_blink_gap(self.mood)
                self._gaze_blink_now = True
                logging.debug("blink on gaze jump %.2f", jump)
        self.head_aim = (gx, gy)
        dy = gx * 0.5 - self.yaw.value
        if abs(dy) > SWELL_DELTA:
            side = 1.0 if dy > 0 else -1.0
            self._swell = (side, SWELL_DELTA * min(1.0, abs(dy) / 0.5), 0.0)
        self.yaw.aim(gx * 0.5)
        self.pitch.aim(gy * 0.4)
        self.off_x.aim(gx * 14.0)
        self.off_y.aim(-gy * 14.0)
        self.roll_g.aim(-gx * 0.08, GAZE_ROLL_F)        # v11: the tilt trails the turn
        self._pupil_pending = (gx, gy)               # pupils start one frame later
        if self.corr_x.goal != 0.0:
            self.corr_x.aim(0.0)
        if self.corr_y.goal != 0.0:
            self.corr_y.aim(0.0)
        self._settle_left = None

    def _lead_done(self, dt, want, frames, key):
        """v10 eyes first: True on the frame the head may start. The head waits `frames`
        frames after the wish to move appears. A goal that moved by more than LEAD_RESET
        starts the wait again; key None (cursor): no restart."""
        if not want:
            self._lead_t = None
            return False
        if self._lead_t is None:
            self._lead_t = 0.0
            self._lead_key = key
        elif key is not None and self._lead_key is not None and (
                abs(key[0] - self._lead_key[0]) > LEAD_RESET
                or abs(key[1] - self._lead_key[1]) > LEAD_RESET):
            self._lead_t = 0.0
            self._lead_key = key
        done = self._lead_t * self.fps >= frames - 1e-6
        self._lead_t += dt
        if done:
            self._lead_t = None
        return done

    def _drive_gaze(self, dt, gx, gy, driven, sleeping):
        pend = self._pupil_pending
        self._pupil_pending = None
        if pend is not None:
            self._pupil_goal = (clamp(pend[0] * 0.35, -1.0, 1.0), clamp(pend[1] * 0.35, -1.0, 1.0))
            self.pupil_x.aim(self._pupil_goal[0])
            self.pupil_y.aim(self._pupil_goal[1])

        # v10: gaze_aim is the look goal of this frame; head_aim is where the head was sent.
        prev_goal = self.gaze_aim
        self.gaze_aim = (gx, gy)
        # v11 refocus: a far jump of the look goal makes the pupils shrink for a moment.
        if (prev_goal is not None and REFOCUS_KICK > 0.0 and not sleeping
                and self.dizzy_t is None and self.mood not in ("DANCE", "WATCH")
                and math.hypot(gx - prev_goal[0], gy - prev_goal[1]) >= REFOCUS_MIN):
            self.pscale.v -= REFOCUS_KICK
        share = 1.0 if sleeping else self._head_share
        hx, hy = gx * share, gy * share
        if self._head_goal is not None and not sleeping:
            hx = self._head_goal[0]
            hy = clamp(self._head_goal[1] + self.cfg["gaze_up"], -1.0, 1.0)
        lead_f = 0 if sleeping else self._lead_f
        if driven != self._lead_driven:               # a wait never carries over a mode switch
            self._lead_driven = driven
            self._lead_t = None
        if driven:
            if self.gaze_smooth is None:
                self.gaze_smooth = (gx, gy)
            else:
                k = 1.0 - math.exp(-dt / CURSOR_TAU_S)
                s0, s1 = self.gaze_smooth
                self.gaze_smooth = (s0 + (gx - s0) * k, s1 + (gy - s1) * k)
            aim = self.head_aim
            if aim is None:
                self._aim_gaze((hx, hy))
            else:
                # The smoothed target gates the move; the move goes to the raw target and only
                # if that target differs from the current goal (the smoothing lags behind it).
                dev = max(abs(self.gaze_smooth[0] - aim[0]), abs(self.gaze_smooth[1] - aim[1]))
                new_goal = abs(hx - aim[0]) > 1e-9 or abs(hy - aim[1]) > 1e-9
                if self._force_aim:
                    self._lead_t = None
                    self._aim_gaze((hx, hy))
                elif self._lead_done(dt, dev > HEAD_STEP_MIN and new_goal, lead_f, None):
                    self._aim_gaze((hx, hy))
        else:
            self.gaze_smooth = None
            aim = self.head_aim
            if aim is None:
                self._aim_gaze((hx, hy))
            else:
                want = abs(hx - aim[0]) > 1e-9 or abs(hy - aim[1]) > 1e-9
                if self._lead_done(dt, want, lead_f, (hx, hy)):
                    self._aim_gaze((hx, hy))
        self._force_aim = False

        # pupil correction: 0.6-1.0 s after the head stops, the pupil moves 0.04 further
        busy = not (self.yaw.done and self.pitch.done and self.off_x.done and self.off_y.done)
        if busy:
            self._settle_left = None
        elif self._head_busy and not sleeping:
            self._settle_left = random.uniform(*CORR_DELAY_S)
        self._head_busy = busy
        if self._settle_left is not None and not sleeping:
            self._settle_left -= dt
            if self._settle_left <= 0.0:
                self._settle_left = None
                px, py = self._pupil_goal
                if px != 0.0:
                    self.corr_x.aim(self.corr_x.goal + math.copysign(CORR_STEP, px))
                if py != 0.0:
                    self.corr_y.aim(self.corr_y.goal + math.copysign(CORR_STEP, py))

        # v10 eye term: the pupils look at the goal and cover what the head has not turned yet.
        if sleeping or self.mood in ("DANCE", "WATCH"):
            ex_t = ey_t = 0.0
        else:
            ex_t = clamp(EYE_KX * (gx - self.yaw.value / 0.5), -EYE_MAX, EYE_MAX)
            ey_t = clamp(EYE_KY * (gy - self.pitch.value / 0.4), -EYE_MAX, EYE_MAX)
        k = 1.0 - math.exp(-dt / EYE_TAU_S)
        self.eye_x += (ex_t - self.eye_x) * k
        self.eye_y += (ey_t - self.eye_y) * k

    def _update_micro(self, dt, sleeping):
        if sleeping:
            if self.micro_x.goal != 0.0:
                self.micro_x.aim(0.0)
            if self.micro_y.goal != 0.0:
                self.micro_y.aim(0.0)
            self.drift_target = 0.0
            self.breath_target = 1.0
            return
        self.next_micro -= dt
        if self.next_micro <= 0.0:
            self.next_micro = random.uniform(*MICRO_EVERY_S)
            if MICRO_2D:
                if random.random() >= MICRO_SKIP_P:   # v11: any direction, sometimes a pause
                    self.micro_x.aim(random.uniform(-MICRO_STEP, MICRO_STEP))
                    self.micro_y.aim(random.uniform(-MICRO_STEP_Y, MICRO_STEP_Y))
            else:
                self.micro_x.aim(self.micro_x.goal + self.micro_sign * MICRO_STEP)
                logging.debug("micro x %+.2f", self.micro_x.goal)
                self.micro_sign = -self.micro_sign
        self.next_drift -= dt
        if self.next_drift <= 0.0:
            self.next_drift = random.uniform(*DRIFT_EVERY_S)
            self.drift_target = random.uniform(-DRIFT_AMP, DRIFT_AMP)
        self.next_breath_p -= dt
        if self.next_breath_p <= 0.0:
            self.next_breath_p = random.uniform(*PSCALE_BREATH_EVERY_S)
            self.breath_target = random.uniform(*PSCALE_BREATH_RANGE)

    def _do_tick(self, mood):
        lonely = mood == "LONELY"
        items = [("slight", 1.0)] if lonely else WORK_TICKS if mood == "STRAIN" else TICK_WEIGHTS
        r = random.random() * sum(w for _, w in items)
        kind = items[-1][0]
        for name, w in items:
            r -= w
            if r < 0.0:
                kind = name
                break
        logging.debug("reaction: idle %s", kind)
        s = random.choice((-1.0, 1.0))
        if kind == "tilt":
            self._start_action(kind, self._gen_tilt(s, TILT_AMP, *TILT_HOLD))
        elif kind == "slight":
            self._start_action(kind, self._gen_tilt(s, SLIGHT_AMP, *SLIGHT_HOLD))
        elif kind == "curious":
            self._start_action(kind, self._gen_curious(s))
        elif kind == "fidget":
            self._start_action(kind, self._gen_fidget(s))
        elif kind == "jump":
            self._start_action(kind, self._gen_jumps(2))
        elif kind == "glance":
            self.glance_t = 0.0
            self.glance_side = s
        elif kind == "content":
            self.content_script.start(self._gen_content())
        elif kind == "wink":
            if self.blink_t is None and self.yawn_t is None:
                self._start_wink()

    def _check_actions(self, mood, typing_now):
        if self.act.running:
            kind = self.action_kind
            blocked = (mood in ("DANCE", "WATCH", "SLEEP") or self.dizzy_t is not None
                       or self.mad_t is not None or self.yawn_t is not None)
            moved = kind in TICK_ACTIONS and (typing_now or self.cursor_moved_at > self.action_t0)
            lonely_block = mood == "LONELY" and kind != "slight"
            if blocked or moved or lonely_block:
                self._cancel_action()
        if self.sigh_script.running and mood != "LONELY":      # v13 phew has its own script
            self._stop_sigh()

    # ----- main step -----------------------------------------------------

    def update(self, dt, metrics, inputs):
        cfg = self.cfg
        dt = clamp(dt, 0.0, 0.25)
        self.t += dt
        raw = metrics.get("cpu_load") or 0.0                   # CPU only: GPU load does not drive mood
        idle = float(inputs.get("input_idle_s") or 0.0)
        cursor = inputs.get("cursor")
        liquid = metrics.get("liquid_temp")
        music_in = inputs.get("music")
        music = isinstance(music_in, dict) and bool(music_in.get("music"))
        fullscreen = bool(inputs.get("fullscreen"))
        if isinstance(music_in, dict):
            beat_phase = _number(music_in.get("beat_phase"), 0.0) % 1.0
            beat_conf = clamp(_number(music_in.get("beat_conf"), 0.0))
            startle_seq = int(_number(music_in.get("startle_seq"), 0.0))
            startle_db = _number(music_in.get("startle_db"), 0.0)
            bpm = _number(music_in.get("bpm"), 0.0)
            has_bpm = bpm > 0.0                                    # None or missing: no tempo
            rap = music and bool(music_in.get("rap"))
            grid_phase = music_in.get("nod_phase") if music else None   # None: no beat grid yet
            nod_phase = grid_phase if rap else None
            nod_period = _number(music_in.get("nod_period"), 0.0)
        else:
            beat_phase, beat_conf = 0.0, 0.0
            startle_seq, startle_db = 0, 0.0
            bpm, has_bpm = 0.0, False
            rap, grid_phase, nod_phase, nod_period = False, None, None, 0.0
        self.rap = rap

        self._update_load(raw, dt, music)
        self.sleep_after = _number(inputs.get("sleep_after_s"),
                                   _number(cfg.get("sleep_after_s"), 1800.0))
        self.drowsy_before = _number(inputs.get("drowsy_before_s"), cfg["drowsy_before_s"])
        prev = self.mood
        self.tired_left = max(0.0, self.tired_left - dt)
        mood = self._next_mood(idle, music, fullscreen)
        # TIRED episode timer: counts down only in HAPPY and outside the wake alert.
        if prev == "HAPPY" and mood == "HAPPY" and self.alert_left <= 0.0:
            self.next_tired -= dt
            if self.next_tired <= 0.0:
                self.tired_left = random.uniform(*cfg["tired_len_s"])
                mood = "TIRED"
                logging.info("reaction: tired episode %.0f s", self.tired_left)
                if random.random() < YAWN_TIRED_CHANCE:
                    self.start_yawn()
        if mood != "TIRED":
            if prev == "TIRED":          # episode ended or was interrupted: new timer
                self.next_tired = self._tired_gap()
            self.tired_left = 0.0
        if mood != prev:
            self._on_mood_change(prev, mood, idle, liquid)
        self.mood = mood
        sleeping = mood == "SLEEP"
        lonely = mood == "LONELY"

        # v6 startle: a new startle_seq from the sound sensor (asleep: eyes open, no wake)
        if startle_seq > self._startle_seen:
            self._startle_seen = startle_seq
            self._start_startle(startle_db)
        elif startle_seq < self._startle_seen:
            self._startle_seen = startle_seq        # the sensor restarted
        self.owner_left = max(0.0, self.owner_left - dt)
        self.startle_gaze_left = max(0.0, self.startle_gaze_left - dt)
        self.break_gaze_left = max(0.0, self.break_gaze_left - dt)

        # Cursor and shake (no shake reactions while asleep).
        if cursor is not None:
            self._track_cursor(cursor)
            if not sleeping:
                self._track_shake(cursor[0])
        else:
            self.shake_x = None

        self.alert_left = max(0.0, self.alert_left - dt)
        wake = self.wake_t is not None
        if wake:
            self.wake_t += dt
            if self.wake_t >= WAKE_OPEN_S:
                self.wake_t = None                  # v8: the joy comes later, from _gen_wake
        if self.joy_timer is not None:
            self.joy_timer += dt
            if self.joy_timer >= self.joy_hold:
                self.joy_timer = None
                self.joy.aim(0.0, OUT_F)

        # Dizzy, mad, yawn progress.
        self.dizzy_cool = max(0.0, self.dizzy_cool - dt)
        if self.dizzy_t is not None:
            self.dizzy_t += dt
            if self.dizzy_t >= DIZZY_S:
                self.dizzy_t = None
                self.mad_t = 0.0
                logging.info("reaction: mad")
        if self.mad_t is not None:
            self.mad_t += dt
            if self.mad_t >= MAD_S:
                self.mad_t = None
        mad_on = self.mad_t is not None
        if mad_on != self._mad_on:
            self._mad_on = mad_on
            self.mad_w.aim(1.0 if mad_on else 0.0, IN_F if mad_on else OUT_F)
        if self.yawn_t is not None:
            self.yawn_t += dt
            if self.yawn_t >= YAWN_S:
                self.yawn_t = None
        if mood == "DROWSY":
            if self.next_yawn is None:
                self.next_yawn = random.uniform(*YAWN_DROWSY_EVERY_S)
            self.next_yawn -= dt
            if self.next_yawn <= 0.0:
                self.next_yawn = random.uniform(*YAWN_DROWSY_EVERY_S)
                self.start_yawn()
        else:
            self.next_yawn = None

        # LONELY: sadness weight, "ищет тебя" and sighs.
        self.sad.update(1.0 if lonely else 0.0, dt)
        if lonely:
            if self.next_seek is None:
                self.next_seek = random.uniform(*SAD_SEEK_EVERY_S)
                self.next_sigh = random.uniform(*SIGH_EVERY_S)
            self.seek_left = max(0.0, self.seek_left - dt)
            self.next_seek -= dt
            if self.next_seek <= 0.0:
                self.next_seek = random.uniform(*SAD_SEEK_EVERY_S)
                self.seek_left = SAD_SEEK_HOLD_S
            self.next_sigh -= dt
            if self.next_sigh <= 0.0:
                self.next_sigh = random.uniform(*SIGH_EVERY_S)
                if not self.sigh_script.running:
                    self._start_sigh()
        else:
            self.seek_left = 0.0
            self.next_seek = None
            self.next_sigh = None

        # Typing: input < 1 s ago and cursor still >= 1.5 s; hold 1.5 s after it ends.
        still = self.t - self.cursor_moved_at
        typing_now = (not sleeping) and idle < TYPING_IDLE_S and still >= TYPING_STILL_S
        if typing_now:
            self.typing_until = self.t + TYPING_HOLD_S
            if not self.typing:
                self.typing = True
                logging.debug("typing on")
        elif self.typing and self.t >= self.typing_until:
            self.typing = False
            logging.debug("typing off")

        # v6 overheat: on/off with hysteresis on the liquid; while on, shake the head off
        # every 15-25 s (awake only). The weight oh_k fades in and out over about 1 s.
        liquid_on_c = _number(cfg.get("liquid_overheat_c"), OVERHEAT_C_DEFAULT)
        liquid_off_c = _number(cfg.get("liquid_hot_full_c"), 45.0)
        if liquid is not None:
            if not self.oh_on and liquid >= liquid_on_c:
                self.oh_on = True
                logging.info("reaction: overheat on (%.1f C)", liquid)
            elif self.oh_on and liquid < liquid_off_c:
                self.oh_on = False
                logging.info("reaction: overheat off")
        oh_k = self.oh_w.update(1.0 if self.oh_on else 0.0, dt)
        if self.oh_on and not sleeping:
            if self.next_shake is None:
                self.next_shake = random.uniform(*OVERHEAT_SHAKE_EVERY_S)
            self.next_shake -= dt
            if self.next_shake <= 0.0:
                self.next_shake = random.uniform(*OVERHEAT_SHAKE_EVERY_S)
                if self.dizzy_t is None and self.mad_t is None and not self.shake_script.running:
                    logging.info("reaction: shake off heat")
                    self.shake_script.start(self._gen_shake_off())
        else:
            self.next_shake = None
        oh_fx = 0.0 if sleeping else oh_k          # asleep only the faster breathing applies

        # v6 break reminder: the session timer runs while input idle is under 120 s; a long idle
        # (break_reset_idle_s) counts as a break and resets it. Shown in HAPPY, TIRED and (v14) STRAIN only.
        if idle < BREAK_ACTIVE_IDLE_S:
            self.session_s += dt
            if self.break_next is not None:
                self.break_next -= dt
                if self.break_next <= 0.0:
                    self.break_next = None
                    self.break_due = True
        if idle >= _number(cfg.get("break_reset_idle_s"), 300.0):
            if self.session_s > 0.0:
                self.break_welcome = True          # a break was counted: welcome back on input
            self.session_s = 0.0
            self.break_shown = False
            self.break_due = False
            self.break_next = None
        if not self.break_shown and self.session_s >= _number(cfg.get("break_after_s"), 7200.0):
            self.break_due = True
        if self.break_due and mood in ("HAPPY", "TIRED", "STRAIN") and not self._break_busy():
            self._start_break()
        if self.break_welcome and idle < SLEEP_EXIT_IDLE_S:
            self.break_welcome = False
            if self.joy_timer is None and self.wake_t is None:   # not on top of greet or wake
                self.welcome_t = 0.0
                self.welcome.aim(WELCOME_SMILE, IN_F)
                logging.info("reaction: welcome back")
        if self.welcome_t is not None:
            self.welcome_t += dt
            if self.welcome_t >= WELCOME_S:
                self.welcome_t = None
                self.welcome.aim(0.0, OUT_F)

        # Actions stop when they no longer fit the mood or when the cursor or typing interrupts.
        self._check_actions(mood, typing_now)
        self.act.step(dt)
        self.sigh_script.step(dt)
        self.startle_script.step(dt)
        self.shake_script.step(dt)
        self.break_script.step(dt)
        self.content_script.step(dt)
        self._update_work(dt, mood)
        # v11 dream twitch: asleep only, every DREAM_EVERY_S.
        if sleeping and DREAM_YAW > 0.0:
            if self.next_dream is None:
                self.next_dream = random.uniform(*DREAM_EVERY_S)
            self.next_dream -= dt
            if self.next_dream <= 0.0:
                self.next_dream = random.uniform(*DREAM_EVERY_S)
                if not self.startle_script.running and not self.dream_script.running:
                    logging.debug("reaction: dream twitch")
                    self.dream_script.start(self._gen_dream(random.choice((-1.0, 1.0))))
        elif self.next_dream is not None:
            self.next_dream = None
            self.dream_script.stop()
            self.dream_yaw.aim(0.0, SACCADE_F)
        self.dream_script.step(dt)

        # Surprise: sudden rise of load (sharpness), then a 20 s cooldown. v13: not in STRAIN,
        # he already works and a load that jumps up and down is no news.
        self.surprise_cool = max(0.0, self.surprise_cool - dt)
        if (mood not in ("SLEEP", "STRAIN") and self.surprise_t is None and self.surprise_cool <= 0.0
                and self.sharp > SURPRISE_SHARPNESS):
            self.surprise_t = 0.0
            self.surprise_cool = SURPRISE_COOLDOWN_S
            logging.info("reaction: surprise (activity %.2f, sharpness %.2f)",
                         self.activity, self.sharp)
        if self.surprise_t is not None:
            self.surprise_t += dt
            if self.surprise_t >= SURPRISE_HOLD_S:
                self.surprise_t = None
        surprised = self.surprise_t is not None
        if surprised != self._surp_on:
            self._surp_on = surprised
            self.surp_w.aim(1.0 if surprised else 0.0, IN_F if surprised else OUT_F)

        # DANCE: beat-locked sway, nod and squash. The beat index counts wraps of the phase.
        # v7: no tempo (bpm None) - free sway at half DANCE_ROLL, no nod, no squash. With a tempo the
        # beat sway takes over over DANCE_BPM_BLEND_S (weight _beat_w), so there is no jump.
        # v16: with rap the sway gives way to the nod (weight _rap_w, over RAP_BLEND_S).
        dance_roll = dance_nod_px = dance_nod_sq = 0.0
        if mood == "DANCE":
            amp = 0.5 if beat_conf < DANCE_MIN_CONF else 0.5 + 0.5 * beat_conf
            wrapped = self.beat_prev is not None and beat_phase < self.beat_prev - 0.5
            if wrapped:
                self.beat_index += 1
            self.beat_prev = beat_phase
            # v8: a full "^ ^" now and then, v16: every DANCE_HAPPY_GAP_S; with a tempo it waits for
            # a bar line. Never with rap.
            self.dance_happy_left -= dt
            happy_hold = None
            if rap:
                self.dance_happy_left = DANCE_HAPPY_GAP_S
                self.dance_happy_hold = None
                self.dance_squint = False
            elif self.dance_happy_left <= 0.0:
                if not has_bpm:
                    happy_hold = DANCE_HAPPY_FREE_HOLD_S
                elif wrapped and self.beat_index % DANCE_BAR_BEATS == 0:
                    happy_hold = DANCE_HAPPY_BEATS * 60.0 / bpm
            if happy_hold is not None:
                self.dance_happy_left = DANCE_HAPPY_GAP_S
                self.dance_happy_hold = happy_hold        # waits for a running blink or joy
            if (self.dance_happy_hold is not None and self.joy_timer is None
                    and self.blink_t is None):
                self.joy_timer = 0.0
                self.joy_hold = self.dance_happy_hold
                self.joy.aim(1.0, IN_F)
                self.dance_squint = not self.dance_squint     # the next face comes after the "^ ^"
                logging.debug("dance: happy %.1f s, then %s", self.dance_happy_hold,
                              "squint" if self.dance_squint else "open")
                self.dance_happy_hold = None
            beat_roll = DANCE_ROLL * amp * math.sin(math.pi * (self.beat_index + beat_phase))
            # v8: a smooth bounce, lowest on the beat (the old exp(-6 phase) jumped in one frame)
            pulse = 0.5 * (1.0 + math.cos(2.0 * math.pi * beat_phase))
            beat_nod_px = DANCE_NOD_PX * amp * pulse
            beat_nod_sq = DANCE_NOD_SQ * amp * pulse
            target = 1.0 if has_bpm else 0.0
            step = dt / DANCE_BPM_BLEND_S
            if target > self._beat_w:
                self._beat_w = min(target, self._beat_w + step)
            else:
                self._beat_w = max(target, self._beat_w - step)
            w = self._beat_w
            free_roll = DANCE_ROLL * 0.5 * math.sin(2.0 * math.pi * self.t / DANCE_FREE_PERIOD_S)
            dance_roll = free_roll * (1.0 - w) + beat_roll * w
            dance_nod_px = beat_nod_px * w
            dance_nod_sq = beat_nod_sq * w
        else:
            self.beat_prev = None
            self._beat_w = 0.0
            self.dance_happy_left = DANCE_HAPPY_GAP_S
            self.dance_happy_hold = None
            self.dance_squint = False
        nodding = mood == "DANCE" and nod_phase is not None and nod_period > 0.0
        if nodding:
            self._nod_period = nod_period
        # The nod runs in its own tempo (also while it fades out) and follows the sensor's grid; a
        # jump of the grid to another beat is caught up smoothly.
        self._nod_phase = (self._nod_phase + dt / self._nod_period) % 1.0
        if nodding:
            err = (nod_phase + RAP_LEAD_S / nod_period - self._nod_phase + 0.5) % 1.0 - 0.5
            step = RAP_CATCH * dt if self._rap_w > 0.0 else 1.0
            self._nod_phase = (self._nod_phase + clamp(err, -step, step)) % 1.0
        step = dt / RAP_BLEND_S
        self._rap_w = clamp(self._rap_w + (step if nodding else -step))
        self.rap_nod = _nod_curve(self._nod_phase) * self._rap_w
        sway = 1.0 - self._rap_w
        dance_roll *= sway
        dance_nod_px = dance_nod_px * sway + RAP_NOD_PX * self.rap_nod
        dance_nod_sq = dance_nod_sq * sway + RAP_NOD_SQ * self.rap_nod
        self.dance_roll_v = dance_roll
        self.dance_nod_v = dance_nod_px

        heat_target = (smoothstep(liquid, cfg["liquid_hot_start_c"], cfg["liquid_hot_full_c"])
                       if liquid is not None else 0.0)
        heat = self.heat.update(heat_target, dt)

        # Blinks and the tick timer (awake only).
        if not sleeping:
            self.next_tick -= dt
            if self.next_tick <= 0.0:
                self.next_tick = (random.uniform(TICK_MIN_S, TICK_MAX_S)
                                  * (WORK_TICK_K if mood == "STRAIN" else 1.0))
                blocked = (mood in ("DANCE", "WATCH") or self.dizzy_t is not None
                           or self.mad_t is not None or self.yawn_t is not None or self.act.running
                           or self.startle_script.running or self.break_script.running
                           or self.content_script.running
                           or self.push_script.running or self.phew_script.running)
                if not blocked:
                    self._do_tick(mood)
            self.next_blink -= dt
            if (self.next_blink <= 0.0 and self.blink_t is None
                    and self.dizzy_t is None and self.yawn_t is None):
                if self._smile_out > BLINK_NO_SMILE:
                    self.next_blink = self._next_blink_gap(mood)
                else:
                    kind, scale = self._pick_blink(mood)
                    double = random.random() < BLINK_DOUBLE_P and not self.oh_on
                    self.start_blink(kind, scale, double=double)
                    self.next_blink = self._next_blink_gap(mood)
        self._update_micro(dt, sleeping)
        blink = self._blink_value(dt)

        # Winking eye: the second lid rises in 4 frames, falls in 5.
        winking = self.blink_eye is not None and self.blink_t is not None
        if winking != self._wink_on:
            self._wink_on = winking
            self.wink_w.aim(1.0 if winking else 0.0, IN_F if winking else OUT_F)

        # Gaze goal and head drive.
        if sleeping:
            gx, gy = self.sleep_look or (0.0, -0.3)    # asleep startle: look left, then right
            driven = False
        else:
            gx, gy, driven = self._gaze(dt, cursor, mood, typing_now)
        self._drive_gaze(dt, gx, gy, driven, sleeping)
        if self._gaze_blink_now:           # v9: the gaze blink starts on the frame the head starts
            self._gaze_blink_now = False
            blink = self._blink_value(dt)

        # Settling: after STRAIN_SETTLE_AFTER_S of load he gets used to it (calm 0 -> 1 over the ramp).
        # strain_t counts the time in STRAIN and runs back outside it; calm is its smoothstep weight.
        strain_max = STRAIN_SETTLE_AFTER_S + STRAIN_SETTLE_RAMP_S
        self.strain_t = clamp(self.strain_t + (dt if mood == "STRAIN" else -dt), 0.0, strain_max)
        calm_prev = self.calm
        self.calm = smoothstep(self.strain_t, STRAIN_SETTLE_AFTER_S, strain_max)
        if mood == "STRAIN" and calm_prev < 0.5 <= self.calm:
            logging.info("reaction: settled into the load")
        # Lids, crescent, slant, mood pitch.
        lid_t, crescent_t, slant_t, pitch_t = self._channels(mood)
        if self.yawn_t is not None:
            lid_t = max(lid_t, YAWN_LID)
            pitch_t += YAWN_PITCH
        if lonely:
            lid_t = max(lid_t, SAD_LID * self.sad.value)
            slant_t += SAD_SLANT * self.sad.value
        lid_t += OVERHEAT_LID * oh_fx                                      # v6 overheat: heavy lids
        fall = WAKE_FALL_S if wake else SHAPE_FALL
        self.lid.fall = fall
        self.crescent.fall = fall
        lid_base = self.lid.update(clamp(lid_t), dt)
        # v9 lids follow the gaze: the aimed gaze goal looks down -> the upper lid comes down.
        lid_gaze_t = 0.0
        if (self.gaze_aim is not None and self.dizzy_t is None
                and mood not in ("SLEEP", "DANCE", "WATCH")):
            lid_gaze_t = GAZE_LID_MAX * smoothstep(-self.gaze_aim[1], GAZE_LID_FROM, GAZE_LID_FULL)
        lid_gaze = self.lid_gaze.update(lid_gaze_t, dt)
        lid = clamp(max(lid_base, MAD_LID * self.mad_w.value) + self.sigh_lid.value + lid_gaze
                    + RAP_LID_NOD * self.rap_nod)
        crescent = self.crescent.update(crescent_t, dt)       # v6 startle factors: after the tracks
        slant_smooth = self.slant.update(slant_t, dt)
        slant = slant_smooth + MAD_SLANT * self.mad_w.value
        droop_t = (SLEEPY_LID[0] if mood in ("DROWSY", "SLEEP") or wake
                   else TIRED_LID[0] if mood == "TIRED" else 0.0)
        droop_t = max(droop_t, OVERHEAT_DROOP * oh_fx, WORK_ROUND if mood == "STRAIN" else 0.0)
        droop = self.droop.update(droop_t, dt)
        if pitch_t != self._pitch_target:
            self._pitch_target = pitch_t
            self.pitch_mood.aim(pitch_t, PITCH_MOOD_F)
        dance_smile = DANCE_SQUINT_SMILE if self.dance_squint else DANCE_SMILE
        smile_base = self.smile_base.update(dance_smile if mood == "DANCE" else 0.0, dt)
        smile_pre = max(self.joy.value, smile_base, self.welcome.value, self.content_w.value)
        self._smile_out = smile_pre

        # Squash and pupil scale.
        if mood == "STRAIN":
            sq = (1.0 + STRAIN_SQ[0] * self.work.value, 1.0 + STRAIN_SQ[1] * self.work.value)
        else:
            sq = (1.0, 1.0)
        if self.yawn_t is not None:
            sq = YAWN_SQ
        joy_ps = JOY_PSCALE - 1.0
        ps_base = 1.0 + joy_ps * max(self.joy.value, 1.0 if mood == "WATCH" else 0.0)
        self.squash_x.target, self.squash_y.target = sq
        ps_base *= DANCE_PSCALE if mood == "DANCE" and not rap else 1.0
        ps_base *= 1.0 + (OWNER_PSCALE - 1.0) * self.look_pup.value       # v8: "oh, it's you"
        self.pscale.target = ps_base * self.breath_p.value * (1.0 + SAD_PSCALE * self.sad.value)
        self.breath_p.update(self.breath_target if not sleeping else 1.0, dt)
        self.drift_y.update(self.drift_target if not sleeping else 0.0, dt)
        for s in (self.squash_x, self.squash_y, self.pscale):
            s.step(dt)

        # Saccades and reaction tracks advance together.
        for tr in self._tracks:
            tr.step(dt)

        # v6 envelopes, read after this frame's step so that the outputs reach their goal on
        # the frame the envelope does. k: awake startle, j: asleep startle, stretch: break.
        k = self.startle_w.value
        j = self.sleep_w.value
        stretch = self.stretch.value
        lid = clamp(lid * (1.0 - k) * (1.0 - j) + STARTLE_SLEEP_LID * j)
        crescent = crescent * (1.0 - j)
        slant = (slant_smooth + RAP_SLANT_NOD * self.rap_nod) * (1.0 - k) + MAD_SLANT * self.mad_w.value
        smile = smile_pre * (1.0 - k)
        # v7: the lids close as the smile rises, so a smile never reads as a suspicious squint.
        # Not asleep (SLEEP, DROWSY) and not in the asleep startle (j > 0). Blink is not touched.
        lid_cut = 1.0
        if mood not in ("SLEEP", "DROWSY") and j <= 0.0:
            lid_cut = 1.0 - smoothstep(smile, LID_SMILE_LO, LID_SMILE_HI)
        push = self.push.value * (1.0 - k)
        lid = clamp(lid * lid_cut + PUSH_LID * push)
        smile = max(smile, PUSH_SQUINT * push)     # v13: the lower lid tightens, not a smile
        ps_k =((1.0 - (1.0 - STARTLE_PSCALE) * k) * (1.0 - (1.0 - OVERHEAT_PSCALE) * oh_fx)
                * (1.0 + (BREAK_PSCALE - 1.0) * self.break_pup.value))
        sq_dx = k * (STARTLE_SQ[0] - 1.0) + stretch * (BREAK_STRETCH_SQ[0] - 1.0)
        sq_dy = k * (STARTLE_SQ[1] - 1.0) + stretch * (BREAK_STRETCH_SQ[1] - 1.0)

        # Swell of the leading eye after a yaw jump.
        swell_l = swell_r = 1.0
        if self._swell is not None:
            side, amp, el = self._swell
            el += dt
            f = el * self.fps
            if f > SWELL_HOLD_F + SWELL_RETURN_F:
                self._swell = None
            else:
                self._swell = (side, amp, el)
                if f <= SWELL_HOLD_F:
                    w = 1.0
                else:
                    x = (f - SWELL_HOLD_F) / SWELL_RETURN_F
                    w = (1.0 - x) ** 2
                if side < 0:
                    swell_l = 1.0 + amp * w
                else:
                    swell_r = 1.0 + amp * w

        # Breathing: always; slower and deeper in SLEEP.
        base_period, amp = BREATH_SLEEP if sleeping else BREATH_AWAKE
        if not sleeping:                   # v14: he breathes faster as the load grows
            base_period += (STRAIN_BREATH_S - base_period) * self.work.value
        # overheat: period and amplitude move to 1.2 s and x1.4 (also asleep: faster breathing only);
        # the phase is accumulated so the change of period does not jump
        period = base_period + (OVERHEAT_BREATH_S - base_period) * oh_k
        amp = amp * (1.0 + (OVERHEAT_BREATH_AMP - 1.0) * oh_k)
        on_beat = mood == "STRAIN" and not self.oh_on and grid_phase is not None and nod_period > 0.0
        if on_beat:                        # v17: half a breath per hit, the hit is a turning point
            period = 2.0 * nod_period
        step = 2.0 * math.pi * dt / period
        self.breath_phase += step
        if on_beat:
            want = math.pi * (grid_phase + RAP_LEAD_S / nod_period + 0.5)
            err = (want - self.breath_phase + 0.5 * math.pi) % math.pi - 0.5 * math.pi
            self.breath_phase += clamp(err, -STRAIN_BEAT_CATCH * step, STRAIN_BEAT_CATCH * step)
        phi = self.breath_phase
        sq_add = (0.02 * amp * math.sin(phi), 0.025 * amp * math.sin(phi + math.pi))
        breath_y = BREATH_PX * amp * math.sin(phi)
        breath_pupil = PUPIL_BREATH_Y * amp * math.sin(phi - 0.45)

        # v13: a light shiver of the head (2 Hz, sine), only during a push.
        w = 2.0 * math.pi * 2.0 * self.t
        shiver = PUSH_SHIVER_PX * push
        shake_x, shake_y = shiver * math.sin(w), 0.5 * shiver * math.cos(w)

        # Actions and reactions added on top of the saccades.
        jump = self.jump.value
        surp = self.surp_w.value
        mad_w = self.mad_w.value
        sad = self.sad.value
        dizzy_roll = dizzy_pupil = None
        if self.dizzy_t is not None:
            a = 2.0 * math.pi * DIZZY_RPS * self.dizzy_t
            r = DIZZY_RADIUS
            # left pupil clockwise, right pupil counter-clockwise
            dizzy_pupil = ((r * math.cos(a), -r * math.sin(a)), (r * math.cos(a), r * math.sin(a)))
            dizzy_roll = DIZZY_ROLL * math.sin(2.0 * math.pi * DIZZY_ROLL_HZ * self.dizzy_t)
        roll = (self.roll_g.value + self.roll_act.value + dance_roll + (dizzy_roll or 0.0)
                + self.break_roll.value)
        pitch = (self.pitch.value + self.pitch_mood.value + surp * 0.10 + mad_w * MAD_PITCH
                 + RAP_NOD_PITCH * self.rap_nod
                 + sad * SAD_PITCH + push * PUSH_PITCH + self.pitch_work.value + self.sigh_pitch.value + k * STARTLE_PITCH)
        yaw = self.yaw.value + self.yaw_act.value + self.shake_off.value + self.dream_yaw.value
        off = (self.off_x.value + shake_x,
               self.off_y.value + breath_y + shake_y + dance_nod_px + JUMP_Y_PX * jump
               - STARTLE_OFF_Y_PX * k)
        squash = (self.squash_x.x + sq_add[0] + JUMP_SQ[0] * jump + 0.08 * surp + sq_dx
                  + PUSH_SQ[0] * push,
                  self.squash_y.x + sq_add[1] + dance_nod_sq + JUMP_SQ[1] * jump
                  + 0.08 * surp + self.sigh_sq.value + sq_dy + PUSH_SQ[1] * push)
        # v9 pupil inertia: the followers chase the head rotation of this frame.
        self.lag_yaw.target = yaw
        self.lag_pitch.target = pitch
        self.lag_yaw.step(dt)
        self.lag_pitch.step(dt)
        if sleeping:                       # asleep: no inertia, the followers sit on the head
            self.lag_yaw.x, self.lag_yaw.v = yaw, 0.0
            self.lag_pitch.x, self.lag_pitch.v = pitch, 0.0
        lag_x = clamp(PUPIL_LAG_KX * (self.lag_yaw.x - yaw), -PUPIL_LAG_MAX, PUPIL_LAG_MAX)
        lag_y = clamp(PUPIL_LAG_KY * (self.lag_pitch.x - pitch), -PUPIL_LAG_MAX, PUPIL_LAG_MAX)
        # v11 jelly: the pupils lag the vertical hops of the head (jump, dance nod, startle).
        hop = dance_nod_px + JUMP_Y_PX * jump - STARTLE_OFF_Y_PX * k
        self.lag_hop.target = hop
        self.lag_hop.step(dt)
        if sleeping:
            self.lag_hop.x, self.lag_hop.v = hop, 0.0
        jelly = clamp(JELLY_K * (hop - self.lag_hop.x), -JELLY_MAX, JELLY_MAX)
        self.jelly_v = jelly
        # v10 tired / lonely sag: the pupils sink down and a little aside.
        sag_t = 1.0 if mood in ("TIRED", "DROWSY") else (sad if lonely else 0.0)
        if (sag_t > 0.0) != self._sag_on:
            self._sag_on = sag_t > 0.0
            if self._sag_on:
                self._sag_side = -self._sag_side
        sag = self.eye_sag.update(sag_t, dt)
        pupil_pair = dizzy_pupil
        if pupil_pair is None:
            pupil_pair = (self.pupil_x.value + self.micro_x.value + self.corr_x.value + lag_x
                          + self.eye_x + EYE_SAG_X * sag * self._sag_side,
                          self.pupil_y.value + self.micro_y.value + self.drift_y.value + self.corr_y.value
                          + breath_pupil + lag_y + self.eye_y + EYE_SAG_Y * sag + jelly)

        # Per-eye outputs: a wink gives a pair (the winking eye's blink, the other eye's lid).
        lid_extra = self.wink_w.value * WINK_LID_ADD * lid_cut
        if self.blink_eye is None:
            blinks = (blink, blink)
            if self._blink_skew != 0 and self.blink_t is not None:
                late = self._blink_at(self.blink_t - BLINK_SKEW_S)   # v11: one eye leads
                blinks = (blink, late) if self._blink_skew < 0 else (late, blink)
            lids = (lid, lid)
        else:
            b = [0.0, 0.0]
            b[self.blink_eye] = blink
            blinks = tuple(b)
            other = 1 - self.blink_eye
            ls = [lid, lid]
            ls[other] = clamp(lid + lid_extra)
            lids = tuple(ls)

        return {
            "yaw": yaw,
            "pitch": pitch,
            "roll": roll,
            "off": off,
            "squash": squash,
            "blink": blinks,
            "lid": lids,
            "crescent": crescent,
            "droop": droop,
            "slant": slant,
            "pupil": pupil_pair,
            "pupil_scale": self.pscale.x * (1.0 - 0.25 * surp) * ps_k,
            "heat": heat,
            "smile": smile,
            "swell": (swell_l, swell_r),
            "mood": mood,
            "brightness": cfg["brightness_sleep"] if sleeping else cfg["brightness"],
        }
