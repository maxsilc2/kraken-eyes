"""cameyes - eyes painted on a head-sphere on an NZXT Kraken Z LCD.

Reads CPU load, CPU package temperature, GPU telemetry and the Kraken liquid
temperature, then drives the head through behavior.Brain: it turns towards the
cursor (or looks around when the cursor is idle), blinks, ticks, changes mood
and reddens when the liquid gets hot. NZXT CAM is not required and is kept closed.
"""

import argparse
import ctypes
import faulthandler
import json
import logging
import math
import os
import sys
import time
import uuid
from logging.handlers import RotatingFileHandler

from behavior import Brain
from eyes import EyeRenderer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(APP_DIR, "config.json")
STATE_DIR = os.path.join(os.environ.get("LOCALAPPDATA", APP_DIR), "cameyes")
HEARTBEAT_PATH = os.path.join(STATE_DIR, "heartbeat")
CRASH_LOG_PATH = os.path.join(STATE_DIR, "crash.log")
HEARTBEAT_EVERY_S = 5.0
_crash_log = None

DEFAULTS = {
    "fps": 13,
    "sleep_fps": 8,
    "brightness": 100,
    "brightness_sleep": 30,
    "orientation": None,
    "close_cam_on_start": True,
    "restore_liquid_on_exit": False,
    "background": "black",
    "liquid_hot_start_c": 42.0,
    "liquid_hot_full_c": 45.0,
    "sleep_after_s": "screen",        # "screen": Windows display timeout, or a number of seconds
    "drowsy_before_s": 300,           # DROWSY starts this long before sleep_after_s
    "tired_every_s": [180, 480],      # random gap between TIRED episodes (HAPPY only)
    "tired_len_s": [8, 20],           # random length of a TIRED episode
    "keyboard_sleep": True,           # dim the NuPhy backlight while asleep
    "lights_sleep": True,
    "lights_port": None,
    "lights_color": [3, 72, 168],
    "lights_level_sleep": 0.0,
    "lights_fade_s": 3.0,
    "gaze_up": 0.0,
    "blink_interval_s": 3.0,
    "blink_variation_s": 3.0,
    "lonely_after_s": 600,            # idle time before LONELY (no DROWSY or SLEEP needed first)
    "idle_interval_s": 2.0,
    "idle_variation_s": 3.0,
    "follow_cursor": True,
    "cursor_idle_s": 4.0,
    "owner_gaze": [1.0, 0.0],         # where the owner sits: gaze goal x (+1 = the pump's own left), y
    "liquid_overheat_c": 50.0,        # overheat (panting, heavy lids) from this liquid temperature
    "break_after_s": 7200,            # first break reminder after this much session time
    "break_repeat_s": 600,            # then again every this many seconds until a break
    "break_reset_idle_s": 300,        # this long without input counts as a break (timer resets)
    "eye_look": "circle",             # pupil shape: circle, cat, oval, dot
    "music_dance": True,              # dance to music (MusicSensor); off = no music reactions
    "log_level": "INFO",
}

RENDER_KEYS = ("yaw", "pitch", "roll", "off", "squash", "blink", "lid", "crescent",
               "slant", "droop", "pupil", "pupil_scale", "heat", "smile", "swell")

STATUS_EVERY_S = 2.0
SCENARIO_LEN_S = 80.0
SHOWCASE_LEN_S = 51.0             # --showcase: scripted run for a video (scenario_showcase_at)
FULLSCREEN_EVERY_S = 1.0
SHELL_WINDOW_CLASSES = ("Progman", "WorkerW", "Shell_TrayWnd")   # desktop and shell: never fullscreen
SCREEN_FALLBACK_S = 1800          # used when the screen timeout cannot be read or is "never"
SCREEN_REFRESH_S = 60.0           # how often the screen timeout is re-read
_screen_warned = False

GUID_VIDEO_SUBGROUP = "7516b95f-f776-4464-8c53-06167f40cc99"
GUID_VIDEO_POWERDOWN_TIMEOUT = "3c0bc021-c8a8-4e07-a973-6b14cbcb2b7e"


def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8-sig") as fh:
                cfg.update({k: v for k, v in json.load(fh).items() if k in DEFAULTS})
        except Exception:
            logging.exception("bad config, using defaults")
    return cfg


def setup_logging(level):
    log_dir = os.path.join(os.environ.get("LOCALAPPDATA", APP_DIR), "cameyes")
    os.makedirs(log_dir, exist_ok=True)
    handler = RotatingFileHandler(
        os.path.join(log_dir, "cameyes.log"), maxBytes=512 * 1024, backupCount=2, encoding="utf-8"
    )
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))
    for old in list(root.handlers):
        root.removeHandler(old)
    root.addHandler(handler)


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]


class _RECT(ctypes.Structure):
    _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                ("right", ctypes.c_long), ("bottom", ctypes.c_long)]


class _MONITORINFO(ctypes.Structure):
    _fields_ = [("cbSize", ctypes.c_ulong), ("rcMonitor", _RECT),
                ("rcWork", _RECT), ("dwFlags", ctypes.c_ulong)]


_USER32 = None


def _user32_private():
    global _USER32
    if _USER32 is None:
        _USER32 = ctypes.WinDLL("user32")
    return _USER32


def read_fullscreen():
    """True when the foreground window covers its whole monitor (2 px tolerance).
    The desktop and the shell windows (SHELL_WINDOW_CLASSES) never count. A maximized window never counts.
    False on any error."""
    try:
        user32 = _user32_private()   # own copy: argtypes here must not leak into media.py
        user32.GetForegroundWindow.restype = ctypes.c_void_p
        user32.MonitorFromWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        user32.MonitorFromWindow.restype = ctypes.c_void_p
        user32.GetWindowRect.argtypes = [ctypes.c_void_p, ctypes.POINTER(_RECT)]
        user32.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.POINTER(_MONITORINFO)]
        user32.GetClassNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int]
        user32.IsZoomed.argtypes = [ctypes.c_void_p]
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return False
        cls = ctypes.create_unicode_buffer(256)
        user32.GetClassNameW(hwnd, cls, 256)
        if cls.value in SHELL_WINDOW_CLASSES:
            return False
        if user32.IsZoomed(hwnd):      # maximized is not fullscreen (auto-hide taskbar)
            return False
        rect = _RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            return False
        mi = _MONITORINFO()
        mi.cbSize = ctypes.sizeof(_MONITORINFO)
        if not user32.GetMonitorInfoW(user32.MonitorFromWindow(hwnd, 2), ctypes.byref(mi)):
            return False
        m = mi.rcMonitor
        return (rect.left <= m.left + 2 and rect.top <= m.top + 2
                and rect.right >= m.right - 2 and rect.bottom >= m.bottom - 2)
    except Exception:
        return False


def read_cursor():
    """(nx, ny, (px, py)) with the cursor in [-1, 1] over the virtual screen, y up.
    None when the cursor cannot be read."""
    try:
        user32 = ctypes.windll.user32
        pt = _POINT()
        if not user32.GetCursorPos(ctypes.byref(pt)):
            return None
        vx, vy = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
        vw, vh = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
        if vw <= 1 or vh <= 1:
            return None
        nx = max(-1.0, min(1.0, (pt.x - vx) / (vw - 1) * 2.0 - 1.0))
        ny = max(-1.0, min(1.0, 1.0 - (pt.y - vy) / (vh - 1) * 2.0))
        return nx, ny, (pt.x, pt.y)
    except Exception:
        return None


def read_input_idle():
    """Seconds since the last keyboard or mouse input (GetLastInputInfo)."""
    try:
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(info)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        now32 = ctypes.windll.kernel32.GetTickCount64() & 0xFFFFFFFF
        return ((now32 - info.dwTime) & 0xFFFFFFFF) / 1000.0
    except Exception:
        return 0.0


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort),
                ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]


def _guid(text):
    return _GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


def _read_active_plan_video_timeout():
    """Display timeout (AC) of the active power scheme, in seconds. 0 means 'never'."""
    powrprof = ctypes.WinDLL("powrprof")
    kernel32 = ctypes.windll.kernel32
    powrprof.PowerGetActiveScheme.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(_GUID))]
    powrprof.PowerGetActiveScheme.restype = ctypes.c_ulong
    powrprof.PowerReadACValueIndex.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_GUID), ctypes.POINTER(_GUID), ctypes.POINTER(_GUID),
        ctypes.POINTER(ctypes.c_ulong)]
    powrprof.PowerReadACValueIndex.restype = ctypes.c_ulong
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    scheme = ctypes.POINTER(_GUID)()
    if powrprof.PowerGetActiveScheme(None, ctypes.byref(scheme)) != 0:
        raise OSError("PowerGetActiveScheme failed")
    try:
        value = ctypes.c_ulong(0)
        rc = powrprof.PowerReadACValueIndex(
            None, scheme, ctypes.byref(_guid(GUID_VIDEO_SUBGROUP)),
            ctypes.byref(_guid(GUID_VIDEO_POWERDOWN_TIMEOUT)), ctypes.byref(value))
        if rc != 0:
            raise OSError("PowerReadACValueIndex failed (%d)" % rc)
        return int(value.value)
    finally:
        kernel32.LocalFree(scheme)


def read_screen_timeout_s():
    """Seconds until the display turns off (Windows active power plan, AC).
    1800 on any error or when the timeout is 'never'; the warning is logged once."""
    global _screen_warned
    try:
        seconds = _read_active_plan_video_timeout()
        if seconds > 0:
            return seconds
        reason = "display timeout is 'never'"
    except Exception as exc:
        reason = str(exc)
    if not _screen_warned:
        _screen_warned = True
        logging.warning("screen timeout unavailable (%s), using %d s", reason, SCREEN_FALLBACK_S)
    return SCREEN_FALLBACK_S


def scenario_at(t):
    """Simulated (activity, liquid_c, cursor, input_idle_s, music, fullscreen) at scenario time t.
    music: a MusicSensor.state()-like dict or None. Times 0-44 are the original script;
    44-80 (typing, shake, music, fullscreen) were added in v4."""
    def circle(s):
        a = 2.0 * math.pi * s / 4.0
        return (0.6 * math.cos(a), 0.6 * math.sin(a))

    still = (0.8, 0.8)
    if t < 8.0:
        return 0.15, 36.0, circle(t), 0.0, None, False
    if t < 12.0:
        return 0.02, 36.0, circle(8.0), t - 8.0, None, False
    if t < 20.0:
        return 0.75, 36.0 + (t - 12.0), circle(8.0), t - 8.0, None, False
    if t < 20.5:
        return 0.10, 44.0, circle(8.0), t - 8.0, None, False
    if t < 21.0:
        return 0.80, 44.0, circle(8.0), t - 8.0, None, False
    if t < 28.0:
        return 0.30, 51.0, circle(8.0), t - 8.0, None, False
    if t < 38.0:
        return 0.02, 40.0, circle(8.0), 15.0 + (t - 28.0) * 2.0, None, False
    if t < 44.0:
        return 0.10, 38.0, still, 0.0, None, False
    # v4: typing, shake, calm, music, fullscreen. Activity 0.10 and liquid 38 C throughout;
    # idle keeps growing from 53 s (not specified for 60-80 s).
    if t < 50.0:
        return 0.10, 38.0, still, 0.3, None, False                       # typing
    if t < 53.0:
        return 0.10, 38.0, (0.6 * math.sin(2.0 * math.pi * 4.0 * t), 0.8), 0.0, None, False
    if t < 60.0:
        return 0.10, 38.0, still, t - 53.0, None, False
    if t < 72.0:
        music = {"music": True, "app": "scenario", "bpm": 120.0,
                 "beat_phase": (t * 2.0) % 1.0, "beat_conf": 0.8}
        return 0.10, 38.0, still, t - 53.0, music, False
    return 0.10, 38.0, still, t - 53.0, None, True                       # fullscreen


def scenario_showcase_at(t):
    """Simulated (activity, liquid_c, cursor, input_idle_s, music, fullscreen) for the showcase
    video (--showcase), at scenario time t. Segments:
    0-6 idle, looking around | 6-16 heavy load (STRAIN, eyes turn red) | 16-24 overheat breathing
    24-26 cooling | 26-34 falls asleep (DROWSY, SLEEP) | 34-38 wakes on input |
    38-41 shake (same cursor shake as scenario_at 50-53) | 41-51 dances to music, 120 bpm."""
    def circle(s):
        a = 2.0 * math.pi * s / 4.0
        return (0.6 * math.cos(a), 0.6 * math.sin(a))

    still = (0.8, 0.8)
    if t < 6.0:
        return 0.15, 36.0, circle(t), 0.0, None, False
    if t < 16.0:
        # 38 -> 45 C linearly by 13 s, then held (was 6-16 s: heat reached red only at ~19 s)
        return 0.95, min(45.0, 38.0 + (t - 6.0)), circle(t), 0.0, None, False
    if t < 24.0:
        return 0.20, 51.0, circle(t), 0.0, None, False                        # overheat on
    if t < 26.0:
        return 0.10, 51.0 - 5.5 * (t - 24.0), circle(t), 0.0, None, False     # 51 -> 40 C
    if t < 34.0:
        return 0.02, 38.0, still, 5.0 * (t - 26.0), None, False               # idle 0 -> 40 s
    if t < 38.0:
        return 0.10, 38.0, still, 0.0, None, False                            # wakes on input
    if t < 41.0:
        return 0.10, 38.0, (0.6 * math.sin(2.0 * math.pi * 4.0 * t), 0.8), 0.0, None, False
    music = {"music": True, "app": "scenario", "bpm": 120.0,
             "beat_phase": (t * 2.0) % 1.0, "beat_conf": 0.8}
    return 0.10, 38.0, still, 0.0, music, False


def _fmt_liquid(v):
    return "-" if v is None else "%.1f" % v


def write_heartbeat():
    try:
        with open(HEARTBEAT_PATH, "w", encoding="ascii") as fh:
            fh.write(str(time.time()))
    except Exception:
        pass


class App:
    def __init__(self, cfg, simulate=False, record=None, scenario=False, record_frames_dir=None,
                 showcase=False):
        self.cfg = cfg
        self.simulate = simulate
        self.record = record
        self.scenario = scenario
        self.showcase = showcase
        self.trace = []                 # --showcase with --record-frames: per-frame mood trace
        self.record_frames = []
        self.record_frames_dir = record_frames_dir
        self.recorded_count = 0
        self.renderer = EyeRenderer(theme=cfg.get("background", "black"),
                                    pupil_shape=cfg.get("eye_look", "circle"))
        self.brain = Brain(cfg)
        self.music = None
        self.fullscreen = False
        self.fullscreen_at = -1e9
        self.lcd = None
        self.sensors = None
        self.last_metrics = {}
        self.metrics_at = 0.0
        self.liquid_temp = None
        self.status_at = -1e9
        self.brightness = cfg["brightness"]
        self.sim_t = 0.0
        self.heartbeat_at = -1e9
        self.running = True
        self.screen_s = SCREEN_FALLBACK_S
        self.screen_at = -1e9
        self.kbd = None
        self.lights = None
        self.prev_mood = "HAPPY"

    def start(self):
        from sensors import Sensors

        self.sensors = Sensors()
        if not self.simulate:
            self._close_cam()
            from lcd import KrakenLCD

            self.lcd = KrakenLCD(orientation=None)
            status = self.lcd.connect()
            logging.info("LCD connected: %s", status)
            if self.cfg.get("orientation") is not None:
                self.lcd.set_orientation(self.cfg["orientation"])
            self.lcd.set_brightness(self.cfg["brightness"])

        probe = self.sensors.sample()
        if probe.get("cpu_temp") is not None:
            logging.info("CPU temperature available: %.0f C", probe["cpu_temp"])
        else:
            logging.warning("CPU temperature unavailable: %s", self.sensors.cpu_temp.error())
        logging.info(
            "GPU %s, CPU load %.0f%%",
            "ok" if self.sensors.gpu.available else "unavailable",
            100.0 * (probe.get("cpu_load") or 0.0),
        )

        if self.cfg.get("music_dance") and not self.scenario:
            from media import MusicSensor

            self.music = MusicSensor(self.cfg)
            self.music.start()
            logging.info("music sensor started (dance to music on)")

        if not self.simulate and self.cfg.get("keyboard_sleep"):
            from keyboard import KeyboardBacklight

            self.kbd = KeyboardBacklight()
            self.kbd.restore()           # a crash during sleep must not leave the keyboard dark

        if not self.simulate and self.cfg["lights_sleep"]:
            from lights import LightStrip

            self.lights = LightStrip(port=self.cfg["lights_port"],
                                     color=self.cfg["lights_color"],
                                     fade_s=self.cfg["lights_fade_s"])
            self.lights.start()
            self.lights.set_level(1.0)

    def _sleep_after_s(self, now):
        """Config number if set, else the Windows display timeout (re-read every 60 s)."""
        value = self.cfg.get("sleep_after_s")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        if now - self.screen_at >= SCREEN_REFRESH_S:
            self.screen_at = now
            self.screen_s = read_screen_timeout_s()
        return self.screen_s

    def _close_cam(self):
        if not self.cfg.get("close_cam_on_start"):
            return
        try:
            import subprocess

            subprocess.run(
                ["taskkill", "/F", "/IM", "NZXT CAM.exe", "/IM", "cam_helper.exe", "/T"],
                capture_output=True,
                creationflags=0x08000000,
            )
            logging.info("NZXT CAM closed")
        except Exception as exc:
            logging.debug("could not close CAM: %s", exc)

    def _reconnect(self):
        from lcd import KrakenLCD

        self._close_cam()
        for attempt in range(6):
            try:
                self.lcd.close()
            except Exception:
                pass
            try:
                self.lcd = KrakenLCD(orientation=self.lcd.orientation if self.lcd else None)
                self.lcd.connect()
                logging.info("LCD reconnected")
                return
            except Exception as exc:
                logging.error("reconnect failed (%d/6): %s", attempt + 1, exc)
                time.sleep(1.0)
        logging.error("giving up on reconnect, exiting")
        self.running = False

    def _read_status(self, now):
        """Liquid temperature from the Kraken, in the same thread as frame sends."""
        self.status_at = now
        try:
            st = self.lcd.read_status()
            self.liquid_temp = st["liquid_temp"]
            logging.debug("status: liquid %.1f C, pump %d rpm, fan %d rpm",
                          st["liquid_temp"], st["pump_rpm"], st["fan_rpm"])
        except Exception as exc:
            logging.debug("read_status failed: %s", exc)

    def _set_brightness(self, value):
        logging.info("brightness %s -> %s", self.brightness, value)
        self.brightness = value
        if self.lcd and not self.simulate:
            try:
                self.lcd.set_brightness(value)
            except Exception as exc:
                logging.warning("set brightness failed: %s", exc)

    def _music_state(self):
        if self.music is None:
            return {"music": False}
        return self.music.state()

    def _fullscreen_state(self, now):
        if now - self.fullscreen_at >= FULLSCREEN_EVERY_S:
            self.fullscreen_at = now
            self.fullscreen = read_fullscreen()
        return self.fullscreen

    def _metrics_and_inputs(self, now):
        if self.scenario:
            scene = scenario_showcase_at if self.showcase else scenario_at
            activity, liquid, cursor, idle, music, fullscreen = scene(self.sim_t)
            metrics = {"cpu_load": activity, "gpu_load": None, "liquid_temp": liquid}
            return metrics, {"cursor": cursor, "input_idle_s": idle,
                             "sleep_after_s": 30, "drowsy_before_s": 10,
                             "music": music or {"music": False}, "fullscreen": fullscreen}

        if now - self.metrics_at > 0.5:
            try:
                self.last_metrics = self.sensors.sample()
            except Exception as exc:
                logging.debug("sensor sample failed: %s", exc)
            self.metrics_at = now
        if self.lcd and not self.simulate and now - self.status_at >= STATUS_EVERY_S:
            self._read_status(now)
        metrics = dict(self.last_metrics, liquid_temp=self.liquid_temp)
        cur = read_cursor() if self.cfg["follow_cursor"] else None
        inputs = {"cursor": cur[:2] if cur else None, "input_idle_s": read_input_idle(),
                  "sleep_after_s": self._sleep_after_s(now),
                  "music": self._music_state(), "fullscreen": self._fullscreen_state(now)}
        return metrics, inputs

    def loop(self):
        last = time.perf_counter()
        frames = 0
        fps_at = last
        while self.running:
            now = time.perf_counter()
            dt = now - last
            last = now
            if self.record_frames_dir:
                dt = 1.0 / self.cfg["fps"]      # deterministic: one frame = 1/fps of scenario time

            if self.scenario:
                self.sim_t += min(dt, 0.25)
                length = SHOWCASE_LEN_S if self.showcase else SCENARIO_LEN_S
                if self.sim_t >= length:
                    self.running = False
                    break
            metrics, inputs = self._metrics_and_inputs(now)

            out = self.brain.update(dt, metrics, inputs)
            if out["mood"] != self.prev_mood:
                if self.kbd and out["mood"] == "SLEEP":
                    self.kbd.dim()
                elif self.kbd and self.prev_mood == "SLEEP":
                    self.kbd.restore()
                if self.lights and out["mood"] == "SLEEP":
                    self.lights.set_level(self.cfg["lights_level_sleep"])
                elif self.lights and self.prev_mood == "SLEEP":
                    self.lights.set_level(1.0)
                self.prev_mood = out["mood"]
            if out["brightness"] != self.brightness:
                self._set_brightness(out["brightness"])
            frame = self.renderer.render(**{k: out[k] for k in RENDER_KEYS})

            fps_now = self.cfg["sleep_fps"] if out["mood"] == "SLEEP" else self.cfg["fps"]
            if self.record:
                self.record_frames.append((1000.0 / fps_now, frame))
            if self.record_frames_dir:
                self.recorded_count += 1
                frame.save(os.path.join(self.record_frames_dir,
                                        "frame_%05d.png" % self.recorded_count))
                if self.showcase:
                    self.trace.append((self.recorded_count, self.sim_t, out["mood"],
                                       out["heat"], self.brain.activity))

            frames += 1
            if self.lcd and not self.simulate:
                try:
                    self.lcd.send(frame)
                except Exception as exc:
                    logging.warning("frame send failed: %s", exc)
                    self._reconnect()

            if self.lcd and not self.simulate and now - self.heartbeat_at >= HEARTBEAT_EVERY_S:
                self.heartbeat_at = now
                write_heartbeat()

            if now - fps_at >= 30.0:
                music = inputs.get("music") or {}
                music_app = (music.get("app") or "-") if music.get("music") else "-"
                if music.get("music") and "bass" in music:
                    music_app += " bass %.2f%s" % (music["bass"], " rap" if music.get("rap") else "")
                logging.info(
                    "fps %.1f | mood %s | cpu %.0f%% %s C | gpu %s %s C | liquid %s C | heat %.2f"
                    " | music %s",
                    frames / (now - fps_at),
                    out["mood"],
                    100.0 * (metrics.get("cpu_load") or 0.0),
                    metrics.get("cpu_temp"),
                    metrics.get("gpu_load"),
                    metrics.get("gpu_temp"),
                    _fmt_liquid(metrics.get("liquid_temp")),
                    out["heat"],
                    music_app,
                )
                frames = 0
                fps_at = now

            slack = 1.0 / max(1.0, fps_now) - (time.perf_counter() - now)
            if slack > 0 and not self.record_frames_dir:
                time.sleep(slack)

        if self.record_frames_dir:
            logging.info("recorded %d frames to %s", self.recorded_count, self.record_frames_dir)
        if self.showcase and self.record_frames_dir and self.trace:
            self._write_trace()

    def _write_trace(self):
        """Per-frame mood trace next to the frames folder (not inside it): DIR_trace.csv."""
        path = os.path.normpath(self.record_frames_dir) + "_trace.csv"
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("frame,t,mood,heat,activity\n")
            for no, t, mood, heat, act in self.trace:
                fh.write("%d,%.4f,%s,%.4f,%.4f\n" % (no, t, mood, heat, act))
        logging.info("mood trace written to %s", path)

    def save_recording(self):
        if not self.record or not self.record_frames:
            return
        durations = [max(20, int(round(ms))) for ms, _ in self.record_frames]
        frames = [f for _, f in self.record_frames]
        os.makedirs(os.path.dirname(os.path.abspath(self.record)), exist_ok=True)
        frames[0].save(self.record, save_all=True, append_images=frames[1:],
                       duration=durations, loop=0)
        logging.info("recorded %d frames to %s", len(frames), self.record)

    def stop(self):
        self.running = False
        if self.music:
            self.music.stop()
        if self.lights:
            self.lights.stop()
        try:
            self.save_recording()
        except Exception:
            logging.exception("could not save recording")
        if self.kbd:
            self.kbd.restore()
        if self.lcd:
            if self.cfg.get("restore_liquid_on_exit"):
                try:
                    self.lcd.dev.set_screen("lcd", "liquid")
                except Exception:
                    pass
            self.lcd.close()
        if self.sensors:
            self.sensors.close()


def single_instance():
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    handle = kernel32.CreateMutexW(None, False, "Global\\cameyes_single_instance")
    if not handle:
        return None
    if kernel32.GetLastError() == 183:
        return None
    return handle


def main():
    parser = argparse.ArgumentParser(description="eyes on a head-sphere on NZXT Kraken Z LCD")
    parser.add_argument("--simulate", action="store_true", help="render without touching the LCD")
    parser.add_argument("--scenario", action="store_true",
                        help="simulate scripted activity, liquid temperature and input "
                             "over 44 s instead of real sensors")
    parser.add_argument("--showcase", action="store_true",
                        help="like --scenario, but the scripted showcase run for a video "
                             "(%d s: load, overheat, sleep, wake, shake, dance)" % SHOWCASE_LEN_S)
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N seconds")
    parser.add_argument("--record", metavar="PATH.gif",
                        help="with --simulate: save every frame to a GIF (for checking by eye)")
    parser.add_argument("--record-frames", metavar="DIR",
                        help="with --simulate: save every rendered frame as DIR/frame_00001.png ... "
                             "(no real-time sleep; advances 1/fps of simulated time per frame)")
    args = parser.parse_args()
    if args.showcase:
        args.scenario = True
    if args.scenario:
        args.simulate = True
    if args.record and not args.simulate:
        parser.error("--record needs --simulate")
    if args.record_frames and not args.simulate:
        parser.error("--record-frames needs --simulate")
    if args.record_frames:
        os.makedirs(args.record_frames, exist_ok=True)

    cfg = load_config()
    setup_logging(cfg["log_level"])

    global _crash_log
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        _crash_log = open(CRASH_LOG_PATH, "a", encoding="utf-8")
        _crash_log.write("--- start %s pid=%d ---\n" % (time.strftime("%Y-%m-%dT%H:%M:%S"), os.getpid()))
        _crash_log.flush()
        faulthandler.enable(file=_crash_log, all_threads=True)
    except OSError as exc:
        logging.warning("crash.log not available: %s", exc)

    mutex = None
    if not args.duration and not args.simulate:
        mutex = single_instance()
        if mutex is None:
            logging.info("another instance is already running")
            return 0

    mode = "simulate+showcase" if args.showcase else (
        "simulate+scenario" if args.scenario else ("simulate" if args.simulate else "live"))
    logging.info("starting (theme=%s, mode=%s)", cfg.get("background", "black"), mode)
    app = App(cfg, simulate=args.simulate, record=args.record, scenario=args.scenario,
              record_frames_dir=args.record_frames, showcase=args.showcase)
    try:
        app.start()
        if args.duration:
            import threading

            threading.Timer(args.duration, lambda: setattr(app, "running", False)).start()
        app.loop()
    except KeyboardInterrupt:
        pass
    except Exception:
        logging.exception("fatal")
        return 1
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
