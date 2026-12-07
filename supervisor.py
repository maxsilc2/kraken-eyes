"""cameyes supervisor: runs app.py as a child process and restarts it when it
exits or hangs (heartbeat file is not updated). Standard library only."""

import ctypes
import logging
import os
import subprocess
import sys
import time
from logging.handlers import RotatingFileHandler

APP_DIR = os.path.dirname(os.path.abspath(__file__))
APP_PATH = os.path.join(APP_DIR, "app.py")
STATE_DIR = os.path.join(os.environ.get("LOCALAPPDATA", APP_DIR), "cameyes")
HEARTBEAT_PATH = os.path.join(STATE_DIR, "heartbeat")
LOG_PATH = os.path.join(STATE_DIR, "supervisor.log")

HANG_S = 60          # heartbeat older than this means the child is hung
HANG_GRACE_S = 60    # no hang check during this time after the child started
POLL_S = 2.0
RESTART_MIN_S = 3
RESTART_MAX_S = 60
SHORT_LIFE_S = 30    # a child that lived less than this doubles the next pause
CREATE_NO_WINDOW = 0x08000000
ERROR_ALREADY_EXISTS = 183

_mutex = None


def setup_logging():
    os.makedirs(STATE_DIR, exist_ok=True)
    handler = RotatingFileHandler(LOG_PATH, maxBytes=256 * 1024, backupCount=2, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for old in list(root.handlers):
        root.removeHandler(old)
    root.addHandler(handler)


def single_instance():
    global _mutex
    kernel32 = ctypes.windll.kernel32
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
    handle = kernel32.CreateMutexW(None, False, "Global\\cameyes_supervisor")
    if not handle:
        return None
    if kernel32.GetLastError() == ERROR_ALREADY_EXISTS:
        return None
    _mutex = handle
    return handle


def start_child():
    child = subprocess.Popen(
        [sys.executable, APP_PATH],
        cwd=APP_DIR,
        creationflags=CREATE_NO_WINDOW,
    )
    logging.info("child started pid=%d", child.pid)
    return child


def heartbeat_age(started):
    now = time.time()
    try:
        return now - os.path.getmtime(HEARTBEAT_PATH)
    except OSError:
        return now - started


def watch(child, started):
    """Returns when the child has exited or was killed as hung."""
    while True:
        time.sleep(POLL_S)
        code = child.poll()
        if code is not None:
            logging.warning("child exited code=0x%08X", code & 0xFFFFFFFF)
            return
        if time.time() - started >= HANG_GRACE_S:
            age = heartbeat_age(started)
            if age > HANG_S:
                logging.warning("child hung (heartbeat %d s old), killing", int(age))
                child.kill()
                child.wait()
                return


def main():
    setup_logging()
    if single_instance() is None:
        logging.info("another supervisor is already running")
        return 0
    logging.info("supervisor started pid=%d", os.getpid())

    child = None
    delay = RESTART_MIN_S
    try:
        while True:
            started = time.time()
            try:
                child = start_child()
            except Exception:
                logging.exception("could not start child")
                child = None
            if child is not None:
                watch(child, started)
            life = time.time() - started
            time.sleep(delay)
            if life < SHORT_LIFE_S:
                delay = min(RESTART_MAX_S, delay * 2)
            else:
                delay = RESTART_MIN_S
    except KeyboardInterrupt:
        pass
    finally:
        if child is not None and child.poll() is None:
            child.kill()
            child.wait()
        logging.info("supervisor stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
