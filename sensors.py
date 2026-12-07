"""Sensor layer: CPU load, CPU package temperature, GPU via NVML.

No NZXT CAM, no HWiNFO, no subprocesses per sample.
"""

import ctypes
import ctypes.wintypes as wt
import time

k32 = ctypes.WinDLL("kernel32", use_last_error=True)

k32.GetSystemTimes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
k32.GetSystemTimes.restype = wt.BOOL
k32.CreateFileW.restype = wt.HANDLE
k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p,
                            wt.DWORD, wt.DWORD, wt.HANDLE]
k32.DeviceIoControl.restype = wt.BOOL
k32.DeviceIoControl.argtypes = [wt.HANDLE, wt.DWORD, ctypes.c_void_p, wt.DWORD,
                                ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.CloseHandle.argtypes = [wt.HANDLE]

IOCTL_OLS_READ_MSR = 0x9C402084
MSR_PKG_THERM_STATUS = 0x1B1
MSR_TEMP_TARGET = 0x1A2
MSR_THERM_STATUS = 0x19C
INVALID_HANDLE = ctypes.c_void_p(-1).value


class _FileTime(ctypes.Structure):
    _fields_ = [("low", wt.DWORD), ("high", wt.DWORD)]

    @property
    def value(self):
        return (self.high << 32) | self.low


class CpuLoad:
    """Busy fraction of all logical CPUs from GetSystemTimes."""

    def __init__(self):
        self._prev = None

    def read(self):
        idle, kern, user = _FileTime(), _FileTime(), _FileTime()
        k32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user))
        cur = (idle.value, kern.value, user.value)
        if self._prev is None:
            self._prev = cur
            return 0.0
        d_idle = cur[0] - self._prev[0]
        d_total = (cur[1] - self._prev[1]) + (cur[2] - self._prev[2])
        self._prev = cur
        if d_total <= 0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - d_idle / d_total))


class CpuTemp:
    """CPU package temperature through the WinRing0 kernel driver."""

    def __init__(self):
        self._handle = None
        self._tjmax = 100
        self._last_err = None
        self._err_at = 0.0

    def _open(self):
        handle = k32.CreateFileW(r"\\.\WinRing0_1_2_0", 0xC0000000, 0, None, 3, 0, None)
        if handle == INVALID_HANDLE or handle is None:
            self._fail("elevation required (driver device not accessible)")
            return False
        self._handle = handle
        try:
            v = self._msr(MSR_TEMP_TARGET)
            if v:
                tj = (v >> 16) & 0xFF
                if 70 <= tj <= 125:
                    self._tjmax = tj
        except Exception:
            pass
        return True

    def _fail(self, reason):
        self._last_err = reason
        self._err_at = time.monotonic()

    def _msr(self, reg):
        if not self._handle:
            return None
        inbuf = ctypes.create_string_buffer(4)
        ctypes.memmove(inbuf, ctypes.byref(ctypes.c_uint32(reg)), 4)
        out = ctypes.create_string_buffer(8)
        ret = wt.DWORD(0)
        ok = k32.DeviceIoControl(ctypes.c_void_p(self._handle), IOCTL_OLS_READ_MSR,
                                 inbuf, 4, out, 8, ctypes.byref(ret), None)
        if not ok:
            return None
        return int.from_bytes(out.raw, "little")

    def read(self):
        if not self._handle:
            if time.monotonic() - self._err_at < 5.0:
                return None
            if not self._open():
                return None
        for reg in (MSR_PKG_THERM_STATUS, MSR_THERM_STATUS):
            v = self._msr(reg)
            if v is None:
                continue
            if not (v >> 31) & 1 or (v >> 30) & 1:
                continue
            temp = self._tjmax - ((v >> 16) & 0x7F)
            if -20 <= temp <= 125:
                return float(temp)
        return None

    @property
    def available(self):
        return bool(self._handle)

    def error(self):
        return self._last_err

    def close(self):
        if self._handle:
            k32.CloseHandle(ctypes.c_void_p(self._handle))


class GpuNvml:
    """GPU utilisation and temperature via NVML (nvidia.dll, no processes)."""

    def __init__(self):
        self._nv = None
        self._dev = None
        self._ok = False
        try:
            self._nv = ctypes.WinDLL("nvml.dll")
            if self._nv.nvmlInit_v2() != 0:
                return
            self._dev = ctypes.c_void_p()
            if self._nv.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self._dev)) != 0:
                return
            self._ok = True
        except Exception:
            self._ok = False

    @property
    def available(self):
        return self._ok

    def read(self):
        if not self._ok:
            return None
        try:
            util = (ctypes.c_uint * 3)()
            if self._nv.nvmlDeviceGetUtilizationRates(self._dev, ctypes.byref(util)) != 0:
                return None
            temp = ctypes.c_uint(0)
            ok_temp = self._nv.nvmlDeviceGetTemperature(self._dev, 0, ctypes.byref(temp)) == 0
            return {
                "load": util[0] / 100.0,
                "temp": float(temp.value) if ok_temp else None,
            }
        except Exception:
            return None

    def close(self):
        if self._ok:
            try:
                self._nv.nvmlShutdown()
            except Exception:
                pass


class Sensors:
    def __init__(self):
        self.cpu_load = CpuLoad()
        self.cpu_temp = CpuTemp()
        self.gpu = GpuNvml()
        self.cpu_load.read()

    def sample(self):
        gpu = self.gpu.read() or {}
        return {
            "cpu_load": self.cpu_load.read(),
            "cpu_temp": self.cpu_temp.read(),
            "gpu_load": gpu.get("load"),
            "gpu_temp": gpu.get("temp"),
        }

    def close(self):
        self.cpu_temp.close()
        self.gpu.close()
