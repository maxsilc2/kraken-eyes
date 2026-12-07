"""Fast NZXT Kraken Z LCD driver.

liquidctl re-discovers storage buckets for every uploaded image, which costs
~150 ms per frame. Here the bucket is prepared once and then refilled, so a
320x320 frame takes ~45 ms (about 20 fps) and the screen updates live.

The pump sends unsolicited status reports, so every control operation drains
the queue first and then waits for its own acknowledgement:
    0x37 0x01  start of data transfer
    0x37 0x02  end of data transfer
    0x39 0x01  bucket switch
Otherwise reads race with those reports and the device stops redrawing.

Also works around liquidctl issue #868: WinUsbCDC 1.7 returns an empty list
when list_usb_devices() is called without vid/pid filters.
"""

import logging
import math
import time

import liquidctl.driver
from liquidctl.driver.kraken3 import KrakenZ3
from liquidctl.error import Timeout
from PIL import Image

ACK_START = b"\x37\x01"
ACK_END = b"\x37\x02"
ACK_SWITCH = b"\x39\x01"


def _patch_find_winusb_device():
    def finder(self, vid, pid, serial):
        serial = (serial or "").strip("\x00 ")
        devices = self.bulk_device.list_usb_devices(
            deviceinterface=True, present=True, findparent=True, vid=vid, pid=pid
        )
        for device in devices:
            if (
                device.path.find("vid_{:x}&pid_{:x}".format(vid, pid)) != -1
                and device.parent
                and (not serial or device.parent.find(serial) != -1)
            ):
                self.bulk_device.init_winusb_device_with_path(device.path)
                return True
        return False

    KrakenZ3._find_winusb_device = finder


_patch_find_winusb_device()


class LcdError(RuntimeError):
    pass


class KrakenLCD:
    def __init__(self, resolution=320, orientation=None):
        self.resolution = resolution
        self.orientation = orientation
        self.dev = None
        self._ready = False
        self._header = None
        self._size = None
        self._packets = 0
        self._target = 0

    def connect(self, timeout=10.0):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            try:
                devices = list(liquidctl.driver.find_liquidctl_devices())
                if not devices:
                    raise LcdError("Kraken not found")
                dev = devices[0]
                dev.connect()
                status = dev.initialize()
                self.dev = dev
                self.resolution = dev.lcd_resolution[0]
                if self.orientation is None:
                    self.orientation = dev.orientation
                self._ready = False
                return status
            except Exception as exc:
                last = exc
                try:
                    if self.dev:
                        self.dev.disconnect()
                except Exception:
                    pass
                self.dev = None
                time.sleep(0.5)
        raise LcdError("cannot open Kraken LCD: %s" % (last,))

    def _prepare(self, img):
        if img.size != (self.resolution, self.resolution):
            img = img.resize((self.resolution, self.resolution), Image.LANCZOS)
        if self.orientation:
            img = img.rotate(self.orientation * -90)
        rgba = img.convert("RGB").convert("RGBA")
        rgba.putalpha(0)
        return rgba.tobytes()

    def _drain(self):
        try:
            self.dev.clear_enqueued_reports()
        except Exception:
            pass

    def _read_ack(self, prefix, attempts=6):
        for _ in range(attempts):
            try:
                msg = self.dev._read()
            except Timeout:
                return None
            if bytes(msg[0:2]) == prefix:
                return msg
        return None

    def _delete(self, bucket):
        self._drain()
        self.dev._write([0x32, 0x02, bucket])
        ack = self._read_ack(b"\x33\x02")
        return ack is not None and ack[14] == 1

    def _setup(self, bucket):
        pb = list(self._packets.to_bytes(2, "little"))
        start = list((bucket * self._packets & 0xFFFF).to_bytes(2, "little"))
        self._drain()
        self.dev._write([0x32, 0x01, bucket, bucket + 1, start[0], start[1], pb[0], pb[1], 0x01])
        ack = self._read_ack(b"\x33\x01")
        return ack is not None and ack[14] == 1

    def _ensure_buffers(self, size):
        self._size = size
        self._packets = math.ceil((20 + size) / 1024)
        self._header = bytes(
            [0x12, 0xFA, 0x01, 0xE8, 0xAB, 0xCD, 0xEF, 0x98, 0x76, 0x54, 0x32, 0x10, 0x02, 0, 0, 0]
        ) + size.to_bytes(4, "little")
        self._ready = True

    def send(self, img):
        payload = self._prepare(img)
        if not (self._ready and self._size == len(payload)):
            self._ensure_buffers(len(payload))

        dev = self.dev
        self._drain()
        dev._write([0x36, 0x03])
        used = None
        for candidate in (self._target, 1 - self._target):
            if not self._delete(candidate):
                continue
            if not self._setup(candidate):
                continue
            used = candidate
            break
        if used is None:
            try:
                self.dev._delete_all_buckets()
            except Exception:
                pass
            for candidate in (0, 1):
                if self._delete(candidate) and self._setup(candidate):
                    used = candidate
                    break
        if used is None:
            self._ready = False
            raise LcdError("no free bucket")

        self._drain()
        dev._write([0x36, 0x01, used])
        self._read_ack(ACK_START)
        dev._bulk_write(self._header)
        dev._bulk_write(payload)
        dev._write([0x36, 0x02])
        self._read_ack(ACK_END)
        self._drain()
        dev._write([0x38, 0x01, 0x04, used])
        if self._read_ack(ACK_SWITCH) is None:
            self._ready = False
            raise LcdError("switch bucket failed")

        self._target = 1 - used

    def set_brightness(self, value):
        self.dev.set_screen("lcd", "brightness", int(value))

    def set_orientation(self, degrees):
        self.dev.set_screen("lcd", "orientation", int(degrees))
        self.orientation = int(degrees) // 90

    def read_status(self):
        """Liquid temperature and fan/pump speeds from the Kraken status report (0x74 0x01)."""
        self._drain()
        self.dev._write([0x74, 0x01])
        msgs = []
        for _ in range(6):
            try:
                m = bytes(self.dev._read())
            except Timeout:
                break
            msgs.append(m)
            if m[0:2] == b"\x75\x01":
                break
        msg = next((m for m in msgs if m[0:2] == b"\x75\x01"), None)
        if msg is None:
            # [UNVERIFIED] no 75 01 prefix seen: take the first report that is not an ack
            msg = next((m for m in msgs if m and m[0] not in (0x33, 0x37, 0x39)), None)
            if msg is None:
                raise LcdError("no status report after 0x74 0x01")
            logging.getLogger(__name__).info(
                "status report without 75 01 prefix, first 4 bytes: %s", msg[:4].hex())
        return {
            "liquid_temp": msg[15] + msg[16] / 10.0,
            "pump_rpm": msg[18] << 8 | msg[17],
            "fan_rpm": msg[24] << 8 | msg[23],
        }

    def close(self):
        if self.dev:
            try:
                if getattr(self.dev, "bulk_device", None):
                    self.dev.bulk_device.close_winusb_device()
            except Exception:
                pass
            try:
                self.dev.disconnect()
            except Exception:
                pass
            self.dev = None
            self._ready = False
