"""NuPhy keyboard backlight over the VIA raw HID interface (wired Air75 V2).

KeyboardBacklight.dim() saves the current brightness to STATE_DIR/kbd_state.json and sets
it to 0. restore() writes the saved value back and removes the file. The device is opened
for each call and closed at once, because the keyboard can be unplugged at any time.

Only the brightness value is written. The VIA "save to EEPROM" command (0x09) is never
sent, so after a replug the keyboard shows its stored brightness again. _transact()
refuses to send it.

Nothing here raises: every failure is logged as a warning and the caller carries on.
"""

import json
import logging
import os

VID = 0x19F5
USAGE_PAGE_VIA = 0xFF60
PACKET = 32
TIMEOUT_MS = 1000

CMD_GET = 0x08          # VIA id_lighting_get_value
CMD_SET = 0x07          # VIA id_lighting_set_value
CMD_SAVE = 0x09         # VIA id_lighting_save: writes EEPROM. Never send.
CHANNEL = 0x03          # RGB matrix channel
VALUE_BRIGHTNESS = 0x01

STATE_DIR = os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.dirname(os.path.abspath(__file__))), "cameyes")
STATE_PATH = os.path.join(STATE_DIR, "kbd_state.json")


class KeyboardBacklight:
    def __init__(self, state_path=STATE_PATH):
        self.state_path = state_path
        self._missing_logged = False

    def _open(self):
        import hid

        for info in hid.enumerate(VID, 0):
            if info.get("usage_page") == USAGE_PAGE_VIA:
                dev = hid.device()
                dev.open_path(info["path"])
                return dev
        return None

    def _transact(self, payload):
        """One VIA packet: report id 0 + 32 bytes out, 32 bytes back.
        Returns None when the keyboard is not connected."""
        if payload[0] == CMD_SAVE:
            raise ValueError("refusing to send EEPROM save (0x09)")
        dev = self._open()
        if dev is None:
            if not self._missing_logged:
                logging.info("keyboard backlight: NuPhy VIA interface not found, not touching it")
                self._missing_logged = True
            return None
        try:
            dev.write([0] + list(payload) + [0] * (PACKET - len(payload)))
            return dev.read(PACKET, TIMEOUT_MS)
        finally:
            dev.close()

    def _get_brightness(self):
        reply = self._transact([CMD_GET, CHANNEL, VALUE_BRIGHTNESS])
        if reply is None:
            return None
        reply = list(reply)
        if len(reply) < 4 or reply[:3] != [CMD_GET, CHANNEL, VALUE_BRIGHTNESS]:
            raise RuntimeError("unexpected reply %s" % reply[:4])
        return int(reply[3])

    def _set_brightness(self, value):
        """True if the packet went out, False if the keyboard is not connected."""
        return self._transact([CMD_SET, CHANNEL, VALUE_BRIGHTNESS, int(value)]) is not None

    def _restore_value(self, saved):
        """Set the brightness so that the read-back equals `saved`.
        The firmware reads back a little lower than it was set (255 -> 253, 64 -> 62), so
        a plain write would lower the brightness a bit on every sleep. Up to 3 correction
        steps. False if the keyboard is not connected."""
        x = saved
        for _ in range(3):
            if not self._set_brightness(x):
                return False
            got = self._get_brightness()
            if got is None:
                return False
            if got == saved:
                break
            x = min(255, max(0, x + (saved - got)))
        return True

    def dim(self):
        try:
            if os.path.exists(self.state_path):      # already dimmed
                return
            current = self._get_brightness()
            if current is None or current == 0:
                return
            os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
            with open(self.state_path, "w", encoding="utf-8") as fh:
                json.dump({"brightness": current}, fh)
            self._set_brightness(0)
            logging.info("keyboard backlight dimmed (was %d)", current)
        except Exception as exc:
            logging.warning("keyboard backlight dim failed: %s", exc)

    def restore(self):
        try:
            if not os.path.exists(self.state_path):
                return
            with open(self.state_path, "r", encoding="utf-8") as fh:
                saved = int(json.load(fh)["brightness"])
            if not self._restore_value(saved):       # not connected: keep the file, retry later
                return
            os.remove(self.state_path)
            logging.info("keyboard backlight restored to %d", saved)
        except Exception as exc:
            logging.warning("keyboard backlight restore failed: %s", exc)
