"""Датчик «играет музыка» для глаз: решает по самому звуку, что идёт в колонки.

Звук      - WASAPI loopback (soundcard) с колонок по умолчанию. Микрофон не используется.
Признаки  - по скользящему окну 8 с (кадры FFT 2048, шаг 1024, 48 кГц):
            C  непрерывность (доля нетихих кадров)
            F  наполненность спектра (полосы в 35 дБ от максимума кадра)
            LH низ и верх спектра одновременно (в 30 дБ от максимума кадра)
            B  ритмичность (автокорреляция онсетов, 70-180 BPM)
            S  речевость (модуляции 3-6 Гц и короткие паузы)
Решение   - пороги признаков, гистерезис (_Hyst): вход 3 с «да», выход 4 с подряд «нет»
            или 10 с подряд B < 0.12; полный экран - всегда «не музыка».
Темп      - отдельно от решения (_tempo, окно 12 с), сглаживание медианой (_TempoHist).
GSMTC     - только подпись: app и title (Windows media session), на решение не влияет.
Испуг     - StartleDetector (v6): резкий громкий звук из колонок, счётчик startle_seq.
            На решение «музыка» не влияет; порог выше, пока играет музыка.

Проверка:  python media.py --watch   (Ctrl+C - выход)
Тест:      analyze_wav(path) - тот же конвейер на wav-файле
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import ctypes.wintypes as wt
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque

import numpy as np

try:
    # comtypes при импорте сам вызывает CoInitializeEx(STA) и падает, если поток уже MTA
    # (поток захвата ставит MTA для WASAPI). Импортируем заранее, до запуска потоков.
    import comtypes  # noqa: F401
except Exception:
    pass

log = logging.getLogger("media")

# --- конвейер ---
SR = 48000
HOP = 1024                  # шаг кадра (~21 мс)
N_FFT = 2048                # окно кадра
FPS = SR / HOP              # кадров в секунду (~46.9)
HOP_S = HOP / SR
N_BANDS = 24
F_LO, F_HI = 40.0, 16000.0
SILENT_DB = -50.0           # RMS кадра ниже - тишина
WIN_S = 8.0                 # окно признаков, с
TEMPO_WIN_S = 12.0          # окно темпа, с (признаки по-прежнему за WIN_S)
ANALYSIS_HZ = 2.0           # пересчёт признаков
PHASE_HZ = 30.0             # обновление фазы для танца
PHASE_IDLE_S = 0.5          # без музыки фаза обновляется реже (раз в столько секунд)
DEFAULT_BPM = 100.0         # фаза без найденного ритма

# --- пороги (подобраны эмпирически) ---
C_MIN = 0.85
B_MIN = 0.25
F_MIN = 0.30
LH_MIN = 0.0
S_MAX = 0.20
ON_TICKS = 6                # 3 с подряд «да» (при 2 Гц) - вход
OFF_TICKS = 8               # 4 с подряд «нет» (keep ложен) - выход
B_KEEP = 0.12              # удержание: B ниже этого считается «нет ритма»
B_LOW_OFF_TICKS = 20        # 10 с подряд B < B_KEEP - выход (B_MIN сам по себе музыку не выключает)

# --- темп (отдельно от решения «музыка») ---
BPM_ACCEPT_R = 0.12         # оценку темпа принимаем, если её автокорреляция не ниже
TEMPO_HIST = 8              # сколько последних принятых оценок сглаживаем медианой
TEMPO_OCT_TOL = 0.04        # оценка в пределах 4 % от 2x или 1/2 медианы - в октаву медианы
TEMPO_PREF_BPM = 120.0      # центр весового предпочтения темпа
TEMPO_PREF_SIGMA_OCT = 1.0  # ширина предпочтения, в октавах
BEAT_CONF_FULL_R = 0.4      # beat_conf = r темпа / 0.4, обрезано до 0..1

BPM_LO, BPM_HI = 70.0, 180.0

# рэп: плотный бас. Доля полос 40-150 Гц в энергии кадра, медиана по нетихим кадрам WIN_S.
# Замеры: рэп (Spotify, 140 BPM) 0.85; EDM 0.46, поп 0.37, прочее < 0.15.
RAP_ON, RAP_OFF = 0.65, 0.50
RAP_ON_TICKS, RAP_OFF_TICKS = 6, 12     # 3 с подряд выше RAP_ON - вход, 6 с ниже RAP_OFF - выход
RAP_SAME_OFF_TICKS = 60     # тот же трек (название не сменилось): выход через 30 с, проигрыш не сбивает
NOD_BPM_LO, NOD_BPM_HI = 55.0, 110.0    # кивков в минуту: ровно октава, 140 BPM -> 70
NOD_LAGS = (0.5, 1, 2, 4)   # темп: повторяемость ударов на стольких кивках (4 кивка - два такта)
NOD_MIN_S = 6.0             # меньше звука трека - сетку не ищем
NOD_TEMPO_TAU_S = 30.0      # память оценок темпа
NOD_PHASE_TAU_S = 15.0      # память профиля ударов внутри кивка
NOD_TEMPO_MARGIN = 0.05     # другой темп должен быть лучше на столько (оценка около 0..2)
NOD_PHASE_MARGIN = 1.15     # другая доля должна быть сильнее во столько раз
NOD_BINS = 32               # шаг профиля - 1/32 кивка
NOD_PULL = 0.3              # доля поправки фазы за тик (2 Гц)
NOD_LAG_S = 0.02            # онсет в огибающей позже удара (окно кадра 43 мс)
BONUS_2L = 0.10             # бонус за пик на удвоенном лаге (устойчивый метр)
MIN_ONSETS = 8              # B считается, только если в окне не меньше стольких пиков онсетов
ONSET_PEAK_MIN_S = 0.15     # минимальный разнос пиков онсетов, с
ONSET_MA_S = 0.5            # окно скользящего среднего для онсетов, с
PAUSE_REF = 0.01            # доля кадров окна в паузах, при которой «много пауз» насыщается
PAUSE_MIN_S, PAUSE_MAX_S = 0.1, 0.5
IDLE_S = 2.0                 # без звука столько секунд - переходим в режим проб
PROBE_GAP_S = 0.3           # в режиме проб: одно чтение раз в столько секунд
METER_GAP_S = 0.2           # в тишине: опрос пика конечной точки (без открытия потока) раз в столько секунд
# порог пика конечной точки = пик синуса с RMS на границе SILENT_DB (~0.00447, т.е. -53 дБFS пика);
# не ниже RMS-порога _frame (10^(SILENT_DB/20) ~0.00316), иначе фоновый шум будет открывать поток
METER_THRESH = math.sqrt(2.0) * 10.0 ** (SILENT_DB / 20.0)

# --- испуг от резкого звука (v6): громкость L = 20 log10(RMS) кадра, дБFS ---
STARTLE_JUMP_DB = 18.0      # L выше фона на столько и выше, чем 100 мс назад (то же число)
STARTLE_JUMP_MUSIC_DB = 24.0  # то же, когда сейчас играет музыка (удары в треке не пугают)
STARTLE_MIN_DB = -24.0      # абсолютный минимум L для события
STARTLE_WIN_S = 0.1         # окно роста, с
STARTLE_COOLDOWN_S = 8.0    # после события новых не будет столько секунд
STARTLE_BG_TAU_S = 3.0      # фон: EMA L по нетихим кадрам
STARTLE_FLOOR_DB = -90.0
STARTLE_ONSET_GRACE_S = 1.5   # первые 1.5 с звука после тишины событий не дают
STARTLE_SILENCE_GAP_S = 1.0   # тишина (нет нетихих кадров) столько секунд = новый звук
STARTLE_MUSIC_HOLD_S = 5.0    # порог музыки только если флаг истинен непрерывно столько

# --- полосы и маски (считаются один раз) ---
_EDGES = F_LO * (F_HI / F_LO) ** (np.arange(N_BANDS + 1) / N_BANDS)
_CENTERS = np.sqrt(_EDGES[:-1] * _EDGES[1:])
_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_BAND = np.zeros((N_BANDS, _FREQS.size))
for _k in range(N_BANDS):
    _m = (_FREQS >= _EDGES[_k]) & (_FREQS < _EDGES[_k + 1])
    if not _m.any():
        _m[int(np.argmin(np.abs(_FREQS - _CENTERS[_k])))] = True
    _BAND[_k] = _m
_LOW = np.where((_CENTERS >= 40) & (_CENTERS <= 150))[0]
_HIGH = np.where((_CENTERS >= 5000) & (_CENTERS <= 16000))[0]
_SPEECH = (_FREQS >= 300) & (_FREQS <= 3400)
_HANN = np.hanning(N_FFT)
_SILENT_E = np.full(N_BANDS, -120.0)
_LAG_LO = int(math.floor(60 * FPS / BPM_HI))    # 15
_LAG_HI = int(math.ceil(60 * FPS / BPM_LO))     # 41
_MAXLAG = 2 * _LAG_HI + 1
_WIN_N = int(WIN_S * FPS)
_TEMPO_N = int(TEMPO_WIN_S * FPS)
_MIN_FRAMES = int(FPS)                          # меньше 1 с не анализируем
_LAG_BPM = 60.0 * FPS / np.arange(_LAG_LO, _LAG_HI + 1)            # темп каждого лага
_LAG_W = np.exp(-0.5 * (np.log2(_LAG_BPM / TEMPO_PREF_BPM) / TEMPO_PREF_SIGMA_OCT) ** 2)


def _frame(win: np.ndarray):
    """Кадр: (тишина?, энергия полос в дБ (24), амплитуда речевой полосы, RMS)."""
    rms = float(np.sqrt(np.mean(win * win)))
    silent = 20.0 * math.log10(rms + 1e-12) < SILENT_DB
    X = np.fft.rfft(win * _HANN)
    P = X.real ** 2 + X.imag ** 2
    band_db = 10.0 * np.log10(_BAND @ P + 1e-12)
    amp = math.sqrt(float(P[_SPEECH].sum()))
    return bool(silent), band_db, amp, rms


def _runs(mask: np.ndarray) -> np.ndarray:
    """Длины серий True в булевом массиве."""
    m = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(m)
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def _rise(E: np.ndarray) -> np.ndarray:
    """Рост уровня полос от кадра к кадру, дБ. Возврат звука после пропуска записи (кадры _SILENT_E,
    бывает при занятом процессоре) - не удар: такой скачок в разы выше любого удара и глушит ритм."""
    d = np.maximum(np.diff(E, axis=0, prepend=E[:1]), 0.0)
    d[1:][E[:-1].max(axis=1) <= _SILENT_E[0] + 0.1] = 0.0
    return d


def _onset_peaks(onn: np.ndarray) -> np.ndarray:
    """Пики огибающей онсетов над адаптивным порогом (среднее + 2 std окна), разнос >= ONSET_PEAK_MIN_S."""
    if onn.size < 3:
        return np.array([], dtype=int)
    thr = float(onn.mean() + 2.0 * onn.std())
    idx = np.where((onn[1:-1] > thr) & (onn[1:-1] >= onn[:-2]) & (onn[1:-1] > onn[2:]))[0] + 1
    gap = ONSET_PEAK_MIN_S * FPS
    kept = []
    for i in idx[np.argsort(-onn[idx])]:          # от высоких к низким
        if all(abs(int(i) - k) >= gap for k in kept):
            kept.append(int(i))
    return np.array(sorted(kept), dtype=int)


def _tempo(sil: np.ndarray, E: np.ndarray):
    """Темп по окну TEMPO_WIN_S: (bpm | None, r). r - автокорреляция лучшего лага без веса.

    Две огибающей онсетов: по всем полосам и по полосам _LOW (40-150 Гц), для каждой
    p95-нормировка (на r не влияет) и автокорреляция лагов 70-180 BPM. Лаг выбирается по
    r, умноженному на вес _LAG_W (предпочтение около TEMPO_PREF_BPM); берётся огибающая с
    лучшим взвешенным значением. Параболическая подстройка по сырой r.
    """
    N = sil.size
    if N < _MIN_FRAMES or N <= _MAXLAG + 1 or not (~sil).any():
        return None, 0.0
    d = _rise(E)
    flux_all = d.sum(axis=1)
    flux_low = d[:, _LOW].sum(axis=1)
    k = max(1, int(round(ONSET_MA_S * FPS)))
    ker = np.ones(k) / k
    best = None                              # (взвешенное r, огибающая, индекс лага, r)
    for flux in (flux_all, flux_low):
        on = np.maximum(flux - np.convolve(flux, ker, mode="same"), 0.0)
        on = on / (np.percentile(on, 95) + 1e-9)
        x = on - on.mean()
        ac0 = float(x @ x)
        if ac0 <= 1e-12:
            continue
        r = np.array([float(x[: N - lg] @ x[lg:]) for lg in range(_MAXLAG + 1)]) / ac0
        rw = r[_LAG_LO: _LAG_HI + 1] * _LAG_W
        i = int(np.argmax(rw))
        if best is None or rw[i] > best[0]:
            best = (float(rw[i]), r, i)
    if best is None:
        return None, 0.0
    _, r, i = best
    L = _LAG_LO + i
    b0 = float(r[L])
    a, c = r[L - 1], r[L + 1]
    den = a - 2 * b0 + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    Lf = L + max(-0.5, min(0.5, off))
    bpm = 60.0 * FPS / Lf if b0 >= BPM_ACCEPT_R else None
    return bpm, b0


class _TempoHist:
    """Сглаживание темпа: медиана последних TEMPO_HIST принятых оценок, оценка в октаву медианы."""

    def __init__(self):
        self.hist = deque(maxlen=TEMPO_HIST)
        self.r = 0.0

    def feed(self, est, r: float, music: bool):
        """(bpm | None, r) на этом тике. Без музыки - сброс; пока музыка, bpm держится."""
        if not music:
            self.hist.clear()
            self.r = 0.0
            return None, 0.0
        self.r = r
        if est is not None:
            self.hist.append(self._fold(est))
        if not self.hist:
            return None, self.r
        return float(np.median(self.hist)), self.r

    def _fold(self, x: float) -> float:
        if not self.hist:
            return x
        m = float(np.median(self.hist))
        if abs(x - 2.0 * m) <= TEMPO_OCT_TOL * 2.0 * m:
            return x / 2.0
        if abs(x - 0.5 * m) <= TEMPO_OCT_TOL * 0.5 * m:
            return x * 2.0
        return x


class _Hyst:
    """Гистерезис «музыка» по признакам одного тика (из _analyze).

    Вход: сырое «да» (_raw) ON_TICKS тиков подряд.
    Удержание (пока музыка): keep = C >= C_MIN and F >= F_MIN and S < S_MAX.
    Выход: OFF_TICKS тиков подряд не keep, или B_LOW_OFF_TICKS тиков подряд B < B_KEEP.
    """

    def __init__(self):
        self.on = False
        self.raw = False      # сырое «да» на этом тике
        self.raw_n = 0        # подряд тиков сырое «да»
        self.off_n = 0        # подряд тиков не keep (пока музыка)
        self.low_n = 0        # подряд тиков B < B_KEEP (пока музыка)

    def feed(self, f: dict) -> bool:
        self.raw = _raw(f)
        self.raw_n = self.raw_n + 1 if self.raw else 0
        if not self.on:
            if self.raw_n >= ON_TICKS:
                self.on = True
                self.off_n = 0
                self.low_n = 0
            return self.on
        keep = f["C"] >= C_MIN and f["F"] >= F_MIN and f["S"] < S_MAX
        self.off_n = 0 if keep else self.off_n + 1
        self.low_n = self.low_n + 1 if f["B"] < B_KEEP else 0
        if self.off_n >= OFF_TICKS or self.low_n >= B_LOW_OFF_TICKS:
            self.on = False
        return self.on


def _bass_share(sil: np.ndarray, E: np.ndarray) -> float:
    """Доля полос _LOW (40-150 Гц) в энергии кадра, медиана по нетихим кадрам; 0 в тишине."""
    if sil.all():
        return 0.0
    P = 10.0 ** (E[~sil] / 10.0)
    return float(np.median(P[:, _LOW].sum(axis=1) / P.sum(axis=1)))


class _RapHyst:
    """Гистерезис «рэп» по доле баса, раз в тик. title - подпись трека, если известна."""

    def __init__(self):
        self.on = False
        self.n = 0            # подряд тиков за смену состояния
        self.title = ""       # последний трек, в котором был плотный бас

    def feed(self, bass: float, title: str = "") -> bool:
        flip = bass < RAP_OFF if self.on else bass >= RAP_ON
        self.n = self.n + 1 if flip else 0
        if bass >= RAP_ON:
            self.title = title
        need = RAP_ON_TICKS
        if self.on:
            need = RAP_SAME_OFF_TICKS if title and title == self.title else RAP_OFF_TICKS
        if self.n >= need:
            self.on = not self.on
            self.n = 0
        return self.on


_NOD_P = 60.0 / NOD_BPM_HI * (NOD_BPM_HI / NOD_BPM_LO) ** (np.arange(241) / 240.0)   # с, шаг 0.3 %


def _nod_env(E: np.ndarray) -> np.ndarray:
    """Огибающая ударов: онсеты всех полос + онсеты баса, каждая по своей p95."""
    d = _rise(E)
    ker = np.ones(int(round(ONSET_MA_S * FPS)))
    ker /= ker.size
    env = np.zeros(E.shape[0])
    for flux in (d.sum(axis=1), d[:, _LOW].sum(axis=1)):
        on = np.maximum(flux - np.convolve(flux, ker, mode="same"), 0.0)
        env += np.minimum(on / (np.percentile(on, 95) + 1e-9), 1.5)
    return env


def _nod_phase(now: float, anchor: float, period):
    """Фаза кивка 0..1 (0 - удар) или None, если сетки ещё нет."""
    return None if period is None else ((now - anchor + NOD_LAG_S) / period) % 1.0


class _NodClock:
    """Часы кивка: фаза 0 - удар. Темп и сильная доля копятся по треку, раз в тик.

    Темп: автокорреляция ударов на NOD_LAGS сразу. Один лаг путает рэп с синкопами (89 вместо
    66, 103 вместо 77), а на половине кивка и на целых тактах ложный темп разваливается.
    Доля: средняя сила ударов в каждой 1/32 кивка; на другую долю переходим, только если
    она заметно сильнее. Между тиками фаза идёт сама.
    """

    def __init__(self):
        self.period = None       # с; None - сетки ещё нет, кивать нечем
        self.anchor = 0.0        # время одного из ударов (по огибающей)
        self._restart("", -1e9)

    def _restart(self, title, now):
        self.title = title
        self.t0 = now
        self.score, self.score_w = np.zeros(_NOD_P.size), 0.0
        self.prof, self.prof_w = np.zeros(NOD_BINS), 0.0

    def feed(self, now: float, E: np.ndarray, title: str = ""):
        """now - время последнего кадра E, E - окно темпа. Новый трек - оценки с нуля, а пока
        его звука меньше NOD_MIN_S, голова качается в прежнем темпе."""
        if title != self.title:
            self._restart(title, now)
        n = min(E.shape[0], int((now - self.t0) * FPS))
        if n < NOD_MIN_S * FPS:
            return
        env = _nod_env(E[-n:])
        x = env - env.mean()
        ac0 = float(x @ x)
        if ac0 <= 1e-9:
            return
        top = min(n - 1, int(4 * _NOD_P[-1] * FPS) + 2)
        r = np.array([float(x[: n - lg] @ x[lg:]) for lg in range(top)]) / ac0
        lags = _NOD_P * FPS
        k = 1.0 - 1.0 / ANALYSIS_HZ / NOD_TEMPO_TAU_S
        self.score = self.score * k + sum(np.interp(m * lags, np.arange(top), r) for m in NOD_LAGS)
        self.score_w = self.score_w * k + 1.0
        old = self.period
        self._pick_period(self.score / self.score_w)
        if old is None or abs(self.period / old - 1.0) > 0.04:      # новый темп - новая сетка
            self.prof, self.prof_w = np.zeros(NOD_BINS), 0.0
        self._track_phase(now, env)

    def _pick_period(self, s):
        i = int(np.argmax(s))
        if self.period is not None and self.score_w > 2.0:
            near = np.abs(_NOD_P / self.period - 1.0) < 0.03
            if near.any():
                j = int(np.argmax(np.where(near, s, -9.0)))
                if s[i] - s[j] < NOD_TEMPO_MARGIN:
                    i = j
        off = 0.0
        if 0 < i < s.size - 1:
            den = s[i - 1] - 2.0 * s[i] + s[i + 1]
            off = max(-0.5, min(0.5, 0.5 * (s[i - 1] - s[i + 1]) / den)) if den < 0 else 0.0
        self.period = float(np.interp(i + off, np.arange(s.size), _NOD_P))

    def _track_phase(self, now, env):
        P = self.period
        self.anchor += math.floor((now - self.anchor) / P) * P             # последний удар до now
        last = env.size - 1
        ages = ((now - self.anchor) - np.arange(NOD_BINS) / NOD_BINS * P) % P * FPS
        ages = ages[:, None] + P * FPS * np.arange(int(last / (P * FPS)))[None, :]
        prof = np.interp(last - ages, np.arange(env.size), env).mean(axis=1)
        k = 1.0 - 1.0 / ANALYSIS_HZ / NOD_PHASE_TAU_S
        self.prof = self.prof * k + prof
        fresh = self.prof_w == 0.0
        self.prof_w = self.prof_w * k + 1.0
        p = self.prof / self.prof_w
        p = 0.25 * np.roll(p, 1) + 0.5 * p + 0.25 * np.roll(p, -1)
        i = int(np.argmax(p))
        near = [int(b) for b in np.arange(-3, 4) % NOD_BINS]
        j = max(near, key=lambda b: p[b])
        if fresh or (i not in near and p[i] > NOD_PHASE_MARGIN * p[j]):
            self.anchor += i / NOD_BINS * P                                 # другая доля сильнее
            self.prof = np.roll(self.prof, -i)
            return
        d = (j + NOD_BINS // 2) % NOD_BINS - NOD_BINS // 2
        self.anchor += NOD_PULL * d / NOD_BINS * P

    def phase(self, now: float):
        return _nod_phase(now, self.anchor, self.period)


def _analyze(sil: np.ndarray, E: np.ndarray, amp: np.ndarray) -> dict:
    """Признаки по окну кадров (WIN_S). sil (N,) bool, E (N,24) дБ, amp (N,). Возвращает dict."""
    N = sil.size
    res = {"C": 0.0, "F": 0.0, "LH": 0.0, "B": 0.0, "S": 0.0, "onset": np.zeros(N),
           "onsets": 0}
    if N < _MIN_FRAMES:
        return res
    nons = ~sil
    res["C"] = float(nons.mean())
    if not nons.any():
        return res

    # F и LH - по нетихим кадрам
    En = E[nons]
    pk = En.max(axis=1)
    res["F"] = float((En >= pk[:, None] - 35.0).mean(axis=1).mean())
    lo = En[:, _LOW].max(axis=1)
    hi = En[:, _HIGH].max(axis=1)
    res["LH"] = float(((lo >= pk - 30.0) & (hi >= pk - 30.0)).mean())

    # онсеты: положительный спектральный поток минус скользящее среднее
    flux = _rise(E).sum(axis=1)
    k = max(1, int(round(ONSET_MA_S * FPS)))
    ma = np.convolve(flux, np.ones(k) / k, mode="same")
    on = np.maximum(flux - ma, 0.0)
    onn = on / (np.percentile(on, 95) + 1e-9)
    res["onset"] = onn

    # B: нормированная автокорреляция онсетов, лаги 70-180 BPM - только при >= MIN_ONSETS пиков
    n_peaks = int(_onset_peaks(onn).size)
    res["onsets"] = n_peaks
    x = on - on.mean()
    ac0 = float(x @ x)
    if n_peaks >= MIN_ONSETS and ac0 > 1e-12 and N > _MAXLAG + 1:
        r = np.array([float(x[: N - lg] @ x[lg:]) for lg in range(_MAXLAG + 1)]) / ac0
        L = _LAG_LO + int(np.argmax(r[_LAG_LO: _LAG_HI + 1]))
        b0 = float(r[L])
        if b0 > 0:
            m2 = 2 * L
            bonus = BONUS_2L if (r[m2] > 0.1 and r[m2] >= r[m2 - 1] and r[m2] >= r[m2 + 1]) else 0.0
            res["B"] = min(1.0, b0 + bonus)

    # S: речевость = доля модуляций 3-6 Гц (огибающая 300-3400 Гц) * наличие коротких пауз
    if N >= 64:
        e = amp - amp.mean()
        P = np.abs(np.fft.rfft(e * np.hanning(N))) ** 2
        f = np.fft.rfftfreq(N, 1.0 / FPS)
        tot = P[(f >= 0.5) & (f <= 20.0)].sum()
        sp = P[(f >= 3.0) & (f <= 6.0)].sum()
        mr = float(sp / tot) if tot > 1e-12 else 0.0
        adb = 20.0 * np.log10(amp + 1e-9)
        med = float(np.median(adb[nons]))
        low = (adb < med - 20.0) & nons
        lens = _runs(low)
        pauses = int(lens[(lens >= math.ceil(PAUSE_MIN_S * FPS)) & (lens <= math.floor(PAUSE_MAX_S * FPS))].sum())
        res["S"] = mr * min(1.0, (pauses / N) / PAUSE_REF)
    return res


def _raw(f: dict) -> bool:
    return (f["C"] >= C_MIN and f["B"] >= B_MIN and f["F"] >= F_MIN
            and f["LH"] >= LH_MIN and f["S"] < S_MAX)


def _fail_reason(f: dict) -> str:
    if f["C"] < C_MIN:
        return "continuity"
    if f["B"] < B_MIN:
        return "rhythm"
    if f["F"] < F_MIN:
        return "fill"
    if f["LH"] < LH_MIN:
        return "lowhigh"
    return "speech"


def _read_wav_mono(path: str) -> np.ndarray:
    import wave
    with wave.open(path, "rb") as w:
        if w.getframerate() != SR:
            raise ValueError(f"{path}: нужен {SR} Гц, а не {w.getframerate()}")
        ch, sw = w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw == 2:
        x = np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    elif sw == 4:
        x = np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0
    elif sw == 1:
        x = (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    else:
        raise ValueError(f"{path}: неподдерживаемая разрядность {sw}")
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x


def analyze_wav(path: str) -> list:
    """Тот же конвейер на файле, каждые 0.5 с (тики как в MusicSensor._tick).

    Кортеж: (t, raw, C, F, LH, B, S, bpm, onsets, latched).
    raw - сырое «да» (_raw), latched - решение после _Hyst, bpm - сглаженный темп (None без музыки).
    """
    x = _read_wav_mono(path)
    n = len(x) // HOP
    xp = np.concatenate((np.zeros(HOP), x))
    frames = [_frame(xp[i * HOP: i * HOP + 2 * HOP]) for i in range(n)]
    sil = np.array([f[0] for f in frames], dtype=bool)
    E = np.array([f[1] for f in frames])
    amp = np.array([f[2] for f in frames])
    out = []
    hyst = _Hyst()
    tempo = _TempoHist()
    j = 1
    while True:
        t = 0.5 * j
        k = int(t * FPS)
        if k > n:
            break
        if k >= _MIN_FRAMES:
            a = max(0, k - _WIN_N)
            f = _analyze(sil[a:k], E[a:k], amp[a:k])
            a12 = max(0, k - _TEMPO_N)
            est, r = _tempo(sil[a12:k], E[a12:k])
            latched = hyst.feed(f)
            bpm, _ = tempo.feed(est, r, latched)
            out.append((t, int(hyst.raw), f["C"], f["F"], f["LH"], f["B"], f["S"], bpm,
                        f["onsets"], int(latched)))
        j += 1
    return out


class StartleDetector:
    """Резкий громкий звук в колонках. feed() на каждом кадре (RMS ~21 мс).

    Фон Lbg - EMA L (tau 3 с) только по НЕтихим кадрам: тихие кадры фон не трогают.
    До первого звука фона нет, событий нет. После тишины (нет нетихих кадров >= 1 с)
    первые STARTLE_ONSET_GRACE_S с звука событий не дают.
    Событие: L >= STARTLE_MIN_DB, L - фон >= порог, L - L(100 мс назад) >= порог,
    кулдаун STARTLE_COOLDOWN_S. Порог - STARTLE_JUMP_MUSIC_DB только если флаг музыки
    истинен непрерывно >= STARTLE_MUSIC_HOLD_S, иначе STARTLE_JUMP_DB.
    seq растёт на 1 при каждом событии, db - размер последнего прыжка над фоном.
    """

    def __init__(self):
        self.seq = 0
        self.db = 0.0
        self.bg = None                # фон, дБ; None до первого нетихого кадра
        self._last_t = None           # время предыдущего нетихого кадра
        self._last_loud = None        # то же (для определения паузы)
        self._onset_t = None          # начало текущего звука после тишины
        self._music_since = None      # с какого времени флаг музыки истинен
        self._hist = deque()          # (t, L), последние 0.5 с, все кадры
        self._cool_until = -1e9

    def feed(self, now: float, rms: float, silent: bool, music: bool) -> bool:
        L = 20.0 * math.log10(rms + 1e-12)
        self._hist.append((now, L))
        while self._hist and now - self._hist[0][0] > 0.5:
            self._hist.popleft()
        if music:
            if self._music_since is None:
                self._music_since = now
        else:
            self._music_since = None
        if silent:
            return False                      # тихий кадр: фон не трогаем, событий нет

        if self._last_loud is None or now - self._last_loud >= STARTLE_SILENCE_GAP_S:
            self._onset_t = now               # звук после тишины: начало отсчёта grace
        if self._last_t is None:
            dt = 0.0
        else:
            dt = min(1.0, max(0.0, now - self._last_t))
        self._last_t = now
        self._last_loud = now
        lb = max(L, STARTLE_FLOOR_DB)
        if self.bg is None:
            self.bg = lb                      # первый звук задаёт фон, событий нет
            return False
        bg = self.bg                          # фон до этого кадра: кадр не поднимает порог
        self.bg += (lb - self.bg) * (1.0 - math.exp(-dt / STARTLE_BG_TAU_S))

        prev = None                           # L ровно 100 мс назад
        for t, v in self._hist:
            if t <= now - STARTLE_WIN_S:
                prev = v
        music_long = (self._music_since is not None
                      and now - self._music_since >= STARTLE_MUSIC_HOLD_S)
        jump = STARTLE_JUMP_MUSIC_DB if music_long else STARTLE_JUMP_DB
        over = L - bg
        if (now - self._onset_t >= STARTLE_ONSET_GRACE_S and now >= self._cool_until
                and L >= STARTLE_MIN_DB and over >= jump
                and prev is not None and L - prev >= jump):
            self.seq += 1
            self.db = over
            self._cool_until = now + STARTLE_COOLDOWN_S
            log.debug("startle +%.1f dB (L %.1f, bg %.1f)", over, L, bg)
            return True
        return False

    def __repr__(self):
        return f"StartleDetector(seq={self.seq}, db={self.db:.1f}, bg={self.bg})"


def startle_wav(path: str) -> list:
    """Тот же детектор испуга на wav. Список (t, dB) событий.
    Флаг музыки как в MusicSensor: latched из analyze_wav (тот же _Hyst)."""
    x = _read_wav_mono(path)
    n = len(x) // HOP
    xp = np.concatenate((np.zeros(HOP), x))
    frames = [_frame(xp[i * HOP: i * HOP + 2 * HOP]) for i in range(n)]
    ticks = analyze_wav(path)
    music_at = [(row[0], bool(row[9])) for row in ticks]     # (t, music) по тикам
    det = StartleDetector()
    events = []
    cur = False
    j = 0
    for i, (silent, _band, _amp, rms) in enumerate(frames):
        now = (i + 1) * HOP_S
        while j < len(music_at) and music_at[j][0] <= now:
            cur = music_at[j][1]
            j += 1
        if det.feed(now, rms, silent, cur):
            events.append((round(now, 3), round(det.db, 1)))
    return events


SHELL_WINDOW_CLASSES = ("Progman", "WorkerW", "Shell_TrayWnd")   # рабочий стол и оболочка


def _is_fullscreen(u, hwnd) -> bool:
    """Окно на весь монитор (допуск 2 px). Правило то же, что в app.read_fullscreen: рабочий стол,
    оболочка и развёрнутые окна (накрывают монитор, когда панель задач скрывается) - не полный экран."""
    cls = ctypes.create_unicode_buffer(256)
    u.GetClassNameW(hwnd, cls, 256)
    if cls.value in SHELL_WINDOW_CLASSES or u.IsZoomed(hwnd):
        return False
    rect = _RECT()
    u.GetWindowRect(hwnd, ctypes.byref(rect))
    mi = _MONITORINFO()
    mi.cbSize = ctypes.sizeof(_MONITORINFO)
    u.GetMonitorInfoW(u.MonitorFromWindow(hwnd, 2), ctypes.byref(mi))  # MONITOR_DEFAULTTONEAREST
    m = mi.rcMonitor
    return (abs(rect.left - m.left) <= 2 and abs(rect.top - m.top) <= 2
            and abs(rect.right - m.right) <= 2 and abs(rect.bottom - m.bottom) <= 2)


def _foreground():
    """(exe активного окна, окно ли на весь монитор)."""
    if sys.platform != "win32":
        return None, False
    u = ctypes.windll.user32
    k = ctypes.windll.kernel32
    hwnd = u.GetForegroundWindow()
    if not hwnd:
        return None, False
    pid = wt.DWORD()
    u.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    exe = None
    h = k.OpenProcess(0x1000, False, pid.value)  # PROCESS_QUERY_LIMITED_INFORMATION
    if h:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if k.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            exe = os.path.basename(buf.value).lower()
        k.CloseHandle(h)
    return exe, _is_fullscreen(u, hwnd)


if sys.platform == "win32":
    class _RECT(ctypes.Structure):
        _fields_ = [("left", ctypes.c_long), ("top", ctypes.c_long),
                    ("right", ctypes.c_long), ("bottom", ctypes.c_long)]

    class _MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_ulong), ("rcMonitor", _RECT),
                    ("rcWork", _RECT), ("dwFlags", ctypes.c_ulong)]


def _exe_of(aumid: str) -> str:
    """Имя exe из AUMID (только подпись): 'Spotify.exe' -> 'spotify.exe'."""
    tail = aumid.split("!")[-1].replace("\\", "/").split("/")[-1].strip().lower()
    if not tail:
        return ""
    return tail if tail.endswith(".exe") else tail + ".exe"


def _com_init():
    if sys.platform == "win32":
        try:
            ctypes.windll.ole32.CoInitializeEx(None, 0)  # MTA для WASAPI
        except Exception:
            pass


def _fmt(v, nd):
    return "-" if v is None else f"{v:.{nd}f}"


_MM_TYPES = None


def _meter_types():
    """COM-интерфейсы Core Audio для пика (comtypes), определяются один раз при первом запросе."""
    global _MM_TYPES
    if _MM_TYPES is not None:
        return _MM_TYPES
    from ctypes import POINTER, c_float, c_int, c_ulong, c_void_p
    from comtypes import COMMETHOD, GUID, HRESULT, IUnknown

    class IMMDevice(IUnknown):
        _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
        _methods_ = [
            COMMETHOD([], HRESULT, "Activate",                       # слот 3
                      (["in"], POINTER(GUID), "iid"),
                      (["in"], c_ulong, "dwClsCtx"),
                      (["in"], c_void_p, "pActivationParams"),
                      (["out", "retval"], POINTER(POINTER(IUnknown)), "ppInterface")),
        ]

    class IMMDeviceEnumerator(IUnknown):
        _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
        _methods_ = [
            COMMETHOD([], HRESULT, "EnumAudioEndpoints",             # слот 3, не вызывается
                      (["in"], c_int, "dataFlow"),
                      (["in"], c_ulong, "dwStateMask"),
                      (["out"], POINTER(c_void_p), "ppDevices")),
            COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint",        # слот 4
                      (["in"], c_int, "dataFlow"),
                      (["in"], c_int, "role"),
                      (["out", "retval"], POINTER(POINTER(IMMDevice)), "ppEndpoint")),
        ]

    class IAudioMeterInformation(IUnknown):
        _iid_ = GUID("{C02216F6-8C67-4B5B-9D00-D008E73E0064}")
        _methods_ = [
            COMMETHOD([], HRESULT, "GetPeakValue",                   # слот 3
                      (["out", "retval"], POINTER(c_float), "pfPeak")),
        ]

    _MM_TYPES = (IMMDeviceEnumerator, IAudioMeterInformation)
    return _MM_TYPES


class _EndpointMeter:
    """Пик конечной точки вывода по умолчанию (eRender, eConsole) через IAudioMeterInformation.

    Поток захвата не открывает: читается только текущий пик устройства вывода.
    """
    CLSID_MMDeviceEnumerator = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
    CLSCTX_ALL = 0x17

    def __init__(self):
        from comtypes import CoCreateInstance, GUID
        IMMDeviceEnumerator, IAudioMeterInformation = _meter_types()
        self._enum = CoCreateInstance(GUID(self.CLSID_MMDeviceEnumerator),
                                      interface=IMMDeviceEnumerator, clsctx=self.CLSCTX_ALL)
        dev = self._enum.GetDefaultAudioEndpoint(0, 0)          # eRender, eConsole
        iface = dev.Activate(IAudioMeterInformation._iid_, self.CLSCTX_ALL, None)
        self._dev = dev
        self._meter = iface.QueryInterface(IAudioMeterInformation)

    def peak(self) -> float:
        return float(self._meter.GetPeakValue())


class MusicSensor:
    STALL_S = 0.25      # дольше такой паузы в захвате считаем тишиной (WASAPI молчит)
    MAX_PAD_S = 10.0

    def __init__(self, cfg=None):
        cfg = cfg or {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = []
        self._warned = set()
        self._frames = deque(maxlen=int(13 * FPS))  # (t, тишина, полосы дБ, амплитуда речи, RMS)
        self._last_loud = -1e9       # время последнего нетихого кадра
        self._prev = np.zeros(HOP)
        self._fed_t = time.monotonic()
        # подпись GSMTC
        self._best = None
        # решение
        self._music = False          # состояние гистерезиса (_Hyst)
        self._hyst = _Hyst()
        self._out = False            # то, что отдаём наружу (с учётом полного экрана)
        self._reason = "silent"
        self._feat = {"C": 0.0, "F": 0.0, "LH": 0.0, "B": 0.0, "S": 0.0}
        self._level = 0.0
        # ритм
        self._tempo_hist = _TempoHist()
        self._bpm = None
        self._conf = 0.0
        self._phase = 0.0
        self._last_hit = -1e9
        self._onsets = deque()
        self._onset_seen = -1e9
        self._startle = StartleDetector()
        # рэп: плотный бас и часы кивка
        self._rap_hyst = _RapHyst()
        self._rap = False
        self._bass = 0.0
        self._nod = _NodClock()      # трогает только поток анализа
        self._grid = (0.0, None)     # (удар, период) кивка для state()

    # --- управление ---
    def start(self):
        for name, target in (("media-gsmtc", self._gsmtc_thread), ("media-audio", self._audio_thread),
                             ("media-analysis", self._analysis_thread), ("media-phase", self._phase_thread)):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self):
        self._stop.set()

    def state(self) -> dict:
        with self._lock:
            b = self._best
            anchor, period = self._grid
            return {
                "music": self._out,
                "app": b["app"] if b else None,
                "title": b["title"] if b else "",
                "kind_reason": self._reason,
                "level": self._level,
                "bpm": self._bpm,
                "beat_phase": self._phase,
                "beat_conf": self._conf,
                "features": dict(self._feat),
                "startle_seq": self._startle.seq,
                "startle_db": self._startle.db,
                "rap": self._out and self._rap,
                "bass": self._bass,
                "nod_phase": _nod_phase(time.monotonic(), anchor, period) if self._out else None,
                "nod_period": period,
            }

    def _warn_once(self, where: str, e: Exception):
        key = (where, type(e).__name__, str(e)[:80])
        if key in self._warned:
            return
        self._warned.add(key)
        log.warning("%s: %s: %s", where, type(e).__name__, e)

    # --- кадры (общая очередь для захвата и для «тишины по таймеру») ---
    def _pad_locked(self, now: float):
        gap = now - self._fed_t
        if gap > self.STALL_S:
            n = min(int(gap / HOP_S), int(self.MAX_PAD_S * FPS))
            for i in range(n):
                self._frames.append((now - (n - 1 - i) * HOP_S, True, _SILENT_E, 0.0, 0.0))
            self._fed_t = now

    def _on_block(self, mono: np.ndarray, now: float):
        win = np.concatenate((self._prev, mono))
        silent, band_db, amp, rms = _frame(win)
        with self._lock:
            self._pad_locked(now)
            self._frames.append((now, silent, band_db, amp, rms))
            self._fed_t = now
            if not silent:
                self._last_loud = now
            if self._startle.feed(now, rms, silent, self._music):
                log.debug("startle event %d (%.1f dB)", self._startle.seq, self._startle.db)
        self._prev = mono

    # --- GSMTC: только подпись, раз в 1 с ---
    def _gsmtc_thread(self):
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception as e:
            self._warn_once("comtypes-init", e)
        try:
            asyncio.run(self._gsmtc_loop())
        except Exception as e:
            self._warn_once("gsmtc-loop", e)

    async def _gsmtc_loop(self):
        mgr = None
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                from winrt.windows.media.control import (
                    GlobalSystemMediaTransportControlsSessionManager as MGR,
                )
                if mgr is None:
                    mgr = await MGR.request_async()
                cands = []
                for s in mgr.get_sessions():
                    info = s.get_playback_info()
                    if info is None or int(info.playback_status) != 4:  # 4 = Playing
                        continue
                    props = None
                    try:
                        props = await s.try_get_media_properties_async()
                    except Exception:
                        props = None
                    aumid = s.source_app_user_model_id or ""
                    cands.append({
                        "app": _exe_of(aumid),
                        "title": (props.title if props else "") or "",
                    })
                self._set_label(cands)
            except Exception as e:
                self._warn_once("gsmtc", e)
                mgr = None
                self._set_label([])
            await asyncio.sleep(max(0.05, 1.0 - (time.monotonic() - t0)))

    def _set_label(self, cands):
        best = next((c for c in cands if c["title"]), None) or (cands[0] if cands else None)
        with self._lock:
            self._best = best

    # --- захват звука с колонок (WASAPI loopback) ---
    def _audio_thread(self):
        try:
            import soundcard as sc
        except Exception as e:
            self._warn_once("soundcard-import", e)
            return
        _com_init()
        while not self._stop.is_set():
            try:
                self._capture(sc)
            except Exception as e:
                self._warn_once("audio", e)
                time.sleep(2.0)

    def _read_block(self, rec) -> float:
        data = np.asarray(rec.record(numframes=HOP), dtype=np.float64)
        now = time.monotonic()
        mono = data.mean(axis=1) if data.ndim == 2 else data
        if mono.size != HOP:
            mono = np.resize(mono, HOP) if mono.size else np.zeros(HOP)
        self._on_block(mono, now)
        return now

    def _capture(self, sc):
        name = str(sc.default_speaker().name)
        mic = sc.get_microphone(id=name, include_loopback=True)
        try:
            meter = _EndpointMeter()
        except Exception as e:
            self._warn_once("meter", e)
            meter = None
        t_check = time.monotonic()
        while not self._stop.is_set():
            if time.monotonic() - self._last_loud <= IDLE_S:
                # звук есть: поток открыт и читается без пауз
                with mic.recorder(samplerate=SR, channels=2, blocksize=HOP) as rec:
                    while not self._stop.is_set():
                        now = self._read_block(rec)
                        if now - self._last_loud > IDLE_S:
                            break
                        if now - t_check >= 5.0:          # смена устройства вывода
                            t_check = now
                            if str(sc.default_speaker().name) != name:
                                return
            else:
                # тишина: поток закрыт. Пик конечной точки раз в METER_GAP_S, поток не открываем.
                # Если пик выше METER_THRESH - звук появился, поток откроется на следующем витке.
                # Без измерителя - прежняя проба раз в PROBE_GAP_S (WASAPI loopback в тишине
                # крутит CPU, если читать его непрерывно).
                now = time.monotonic()
                if meter is not None:
                    try:
                        loud = meter.peak() > METER_THRESH
                    except Exception as e:
                        self._warn_once("meter", e)
                        meter = None
                        loud = False
                    if loud:
                        with self._lock:
                            self._last_loud = now
                        continue
                    if meter is not None:
                        time.sleep(METER_GAP_S)
                        now = time.monotonic()
                if meter is None:
                    time.sleep(PROBE_GAP_S)
                    with mic.recorder(samplerate=SR, channels=2, blocksize=HOP) as rec:
                        now = self._read_block(rec)
                if now - t_check >= 5.0:
                    t_check = now
                    if str(sc.default_speaker().name) != name:
                        return

    # --- признаки и решение: 2 Гц ---
    def _analysis_thread(self):
        period = 1.0 / ANALYSIS_HZ
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                self._tick(t0)
            except Exception as e:
                self._warn_once("analysis", e)
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def _tick(self, now: float):
        with self._lock:
            self._pad_locked(now)
            allf = list(self._frames)[-_TEMPO_N:]
        if not allf:
            return
        frames = allf[-_WIN_N:]
        ts = np.array([f[0] for f in frames])
        sil = np.array([f[1] for f in frames], dtype=bool)
        E = np.array([f[2] for f in frames])
        amp = np.array([f[3] for f in frames])
        feat = _analyze(sil, E, amp)
        onn = feat.pop("onset")
        sil_t = np.array([f[1] for f in allf], dtype=bool)
        E_t = np.array([f[2] for f in allf])
        est, r = _tempo(sil_t, E_t)

        music = self._hyst.feed(feat)
        raw = self._hyst.raw
        bpm, r_used = self._tempo_hist.feed(est, r, music)
        bass = _bass_share(sil, E)
        recent_silent = bool(sil[-int(FPS):].all())
        with self._lock:
            title = self._best["title"] if self._best else ""
        rap = self._rap_hyst.feed(bass, title)
        if not recent_silent and (not rap or bass >= RAP_OFF):    # проигрыш без баса: темп прежний
            self._nod.feed(allf[-1][0], E_t, title)

        _, full = _foreground()
        if full:
            reason = "fullscreen"
        elif recent_silent:
            reason = "silent"
        elif music:
            reason = "music"
        elif raw:
            reason = "pending"                # сырое «да», но гистерезис ещё не набрал ON_TICKS
        else:
            reason = _fail_reason(feat)

        # пики онсетов, которых ещё не видели - для ФАПЧ фазы
        new_on = []
        if onn.size >= 3:
            idx = np.where((onn[1:-1] > 0.3) & (onn[1:-1] >= onn[:-2]) & (onn[1:-1] > onn[2:]))[0] + 1
            new_on = [float(ts[i]) for i in idx if ts[i] > self._onset_seen]

        level = min(1.0, float(frames[-1][4]))
        with self._lock:
            self._music = music
            self._out = music and not full
            self._reason = reason
            self._feat = {k: round(float(feat[k]), 4) for k in ("C", "F", "LH", "B", "S")}
            self._level = level
            self._bpm = bpm
            self._conf = min(1.0, max(0.0, r_used / BEAT_CONF_FULL_R))
            self._bass = round(bass, 2)
            if rap != self._rap:
                log.info("rap %s (bass %.2f, bpm %s)", "on" if rap else "off", bass, _fmt(bpm, 0))
            self._rap = rap
            self._grid = (self._nod.anchor, self._nod.period)
            for t in new_on:
                self._onsets.append(t)
            if new_on:
                self._onset_seen = max(new_on)

    # --- фаза для танца: 30 Гц, ФАПЧ по онсетам ---
    def _phase_thread(self):
        period = 1.0 / PHASE_HZ
        last = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            dt = now - last
            last = now
            with self._lock:
                bpm = self._bpm
                music = self._music
                due = []
                while self._onsets and self._onsets[0] <= now:
                    due.append(self._onsets.popleft())
                phase = self._phase
            rate = (bpm or DEFAULT_BPM) / 60.0
            phase = (phase + dt * rate) % 1.0
            if bpm:
                for t in due:
                    if t - self._last_hit <= 0.15:
                        continue
                    ph_t = (phase - (now - t) * rate) % 1.0   # фаза в момент онсета
                    d = (ph_t + 0.5) % 1.0 - 0.5
                    if abs(d) < 0.2:
                        self._last_hit = t
                        phase = (phase - 0.15 * d) % 1.0
            with self._lock:
                self._phase = phase
            if music:
                time.sleep(max(0.0, period - (time.monotonic() - now)))
            else:
                time.sleep(PHASE_IDLE_S)              # без музыки фаза не нужна, фаза идёт по dt


def _watch_line(sensor: MusicSensor) -> str:
    s = sensor.state()
    f = s["features"]
    return (f"music={int(s['music'])} reason={s['kind_reason']} C={f['C']:.2f} F={f['F']:.2f} "
            f"LH={f['LH']:.2f} B={f['B']:.2f} S={f['S']:.2f} bpm={_fmt(s['bpm'], 0)} "
            f"bass={s['bass']:.2f} rap={int(s['rap'])} nod={_fmt(s['nod_phase'], 2)} "
            f"app={s['app'] or '-'} title={s['title'] or '-'}")


def _meter_check() -> int:
    """--meter: пик конечной точки вывода 5 раз в секунду, 10 секунд."""
    _com_init()
    try:
        m = _EndpointMeter()
        peak = m.peak()
    except Exception as e:
        print(f"meter: ошибка {type(e).__name__}: {e}", flush=True)
        return 1
    print(f"meter: METER_THRESH={METER_THRESH:.5f}", flush=True)
    for i in range(50):
        pk = m.peak()
        print(f"t={i * 0.2:4.1f} peak={pk:.5f} above={int(pk > METER_THRESH)}", flush=True)
        time.sleep(0.2)
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="датчик «играет музыка» по звуку")
    p.add_argument("--watch", action="store_true", help="раз в секунду печатать состояние")
    p.add_argument("--meter", action="store_true",
                   help="проверка пика конечной точки: 10 с, 5 раз в секунду, затем выход")
    args = p.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(message)s")
    if args.meter:
        return _meter_check()
    if not args.watch:
        p.print_help()
        return 0
    cfg = {}
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, encoding="utf-8-sig") as f:
                cfg = json.load(f)
        except Exception as e:
            log.warning("config.json: %s", e)
    sensor = MusicSensor(cfg)
    sensor.start()
    try:
        while True:
            time.sleep(1.0)
            print(_watch_line(sensor), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        sensor.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
