"""SkyDimo SK0127 RGB strip over its CH340 serial adapter."""

import argparse
import logging
import math
import threading
import time


VID = 0x1A86
PID = 0x7523
BAUD = 115200
FRAME_INTERVAL_S = 0.05
RETRY_INTERVAL_S = 5.0


class LightStrip:
    def __init__(self, port=None, color=(3, 72, 168), leds=65, fade_s=3.0):
        self.port = port
        self.connected_port = None
        self._stop = threading.Event()
        self._thread = None
        self._lifecycle_lock = threading.Lock()
        self._fade_lock = threading.Lock()
        self._fade = (1.0, 1.0, time.monotonic())
        self._fade_s = 0.0
        self._problem = None
        self._multiple_logged = False
        self._header = None
        try:
            self._color = bytes(tuple(color))
            if len(self._color) != 3 or not 1 <= leds <= 255:
                raise ValueError("expected three RGB bytes and 1–255 LEDs")
            fade_s = float(fade_s)
            if not math.isfinite(fade_s) or fade_s < 0:
                raise ValueError("fade time must be finite and nonnegative")
            self._fade_s = fade_s
            self._leds = leds
            self._header = b"Ada\x00\x00" + bytes([leds])
        except (TypeError, ValueError, OverflowError) as exc:
            logging.warning("lights: invalid configuration: %s", exc)

    def start(self):
        with self._lifecycle_lock:
            if self._thread is not None or self._header is None:
                return
            self._stop.clear()
            worker = threading.Thread(target=self._run, name="lights", daemon=True)
            try:
                worker.start()
            except RuntimeError as exc:
                logging.warning("lights: could not start worker: %s", exc)
                return
            self._thread = worker

    def stop(self):
        with self._lifecycle_lock:
            if self._thread is not None:
                self._stop.set()
                self._thread.join()
                self._thread = None

    def set_level(self, value):
        try:
            target = float(value)
            if not math.isfinite(target):
                raise ValueError("level must be finite")
        except (TypeError, ValueError, OverflowError) as exc:
            logging.warning("lights: invalid level: %s", exc)
            return
        target = max(0.0, min(1.0, target))
        with self._fade_lock:
            if target != self._fade[1]:
                now = time.monotonic()
                self._fade = (self._level_at(now), target, now)

    def _level_at(self, now):
        start, target, started = self._fade
        if start == target or self._fade_s == 0:
            return target
        elapsed = now - started
        if elapsed >= self._fade_s:
            return target
        return start + (target - start) * elapsed / self._fade_s

    @property
    def level(self):
        with self._fade_lock:
            return self._level_at(time.monotonic())

    def _find_port(self):
        if isinstance(self.port, str):
            return self.port
        from serial.tools import list_ports

        matches = [info.device for info in list_ports.comports()
                   if info.vid == VID and info.pid == PID]
        if len(matches) > 1 and not self._multiple_logged:
            logging.warning("lights: multiple CH340 ports (%s); using %s",
                            ", ".join(matches), matches[0])
            self._multiple_logged = True
        return matches[0] if matches else None

    def _warn(self, state, message, *args):
        if self._problem != state:
            logging.warning("lights: " + message, *args)
            self._problem = state

    def _stream(self):
        try:
            port = self._find_port()
        except Exception as exc:
            self._warn("search", "port search failed: %s", exc)
            return
        if port is None:
            self._warn("missing", "CH340 port %04X:%04X not found", VID, PID)
            return
        if self._stop.is_set():
            return
        try:
            import serial

            connection = serial.Serial(port, BAUD, write_timeout=0.25)
        except Exception as exc:
            self._warn("open", "could not open %s: %s", port, exc)
            return
        try:
            while not self._stop.is_set():
                started = time.monotonic()
                level = self.level
                rgb = bytes(round(channel * level) for channel in self._color)
                frame = self._header + rgb * self._leds
                if connection.write(frame) != len(frame):
                    raise OSError("incomplete frame write")
                if self.connected_port is None:
                    self.connected_port = port
                    self._problem = None
                    logging.info("lights: connected on %s", port)
                self._stop.wait(max(0.0, FRAME_INTERVAL_S - (time.monotonic() - started)))
        except Exception as exc:
            self._warn("write", "write failed on %s: %s", port, exc)
        finally:
            self.connected_port = None
            try:
                connection.close()
            except Exception as exc:
                self._warn("close", "could not close %s: %s", port, exc)

    def _run(self):
        while not self._stop.is_set():
            self._stream()
            self._stop.wait(RETRY_INTERVAL_S)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="dim the strip and restore it")
    if not parser.parse_args().demo:
        parser.error("specify --demo")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    strip = LightStrip()
    strip.start()
    try:
        for level, seconds in ((1.0, 3), (0.1, 6), (1.0, 5)):
            strip.set_level(level)
            for _ in range(seconds):
                time.sleep(1)
                print(f"port={strip.connected_port or '-'} level={strip.level:.3f}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        strip.stop()


if __name__ == "__main__":
    main()
