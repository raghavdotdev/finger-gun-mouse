"""Gesture Mouse, version 3. Point with your index finger to aim; fold your thumb to hold the left mouse button.
No menus: a clean on-screen HUD shows status, values and keys. Setup runs in one full screen window that shows the
camera, the instructions, the aim targets and the final click test.
Troubleshooting files (diagnostics, training report, confusion matrix, aim fit and target test images) are saved
automatically in the 'troubleshooting' folder. Every finished setup is also saved as a labelled dataset session in the
'dataset' folder (with sample camera snapshots). Run with --evaluate to evaluate all saved sessions offline.
Everything is in this one file."""
import argparse, atexit, base64, copy, ctypes, datetime, glob, json, math, os, platform, sys, threading, time, urllib.request
import tkinter as tk
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

VERSION = 3
HAND_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
            "hand_landmarker/float16/latest/hand_landmarker.task")
HAND_PATH, SETTINGS_PATH, DATA_PATH = "hand_landmarker.task", "settings.json", "training_data.npz"
WINDOW, LOG_DIR, DATASET_DIR = "Gesture Mouse camera", "troubleshooting", "dataset"
DEFAULTS = {"version": VERSION, "camera": 0, "click": "thumb", "sens": 1.0, "radius": 18.0, "mincut": 0.8,
            "beta": 0.006, "press": 0.6, "press_bias": 0.0, "sustain": 0.10, "lock_px": 60.0, "offset": [0.0, 0.0],
            "aim_model": None, "click_model": None}
SENS_MIN, SENS_MAX = 0.25, 4.0
SENS_RATE, DZ_RATE, PRESS_RATE = 0.9, 40.0, 0.15      # per second while a key is held
DROP_HOLD = 0.5            # seconds the aim (and a held click) is kept when the pointing hand is briefly lost
FREEZE_AFTER_CLICK = 0.12  # seconds the cursor holds still when the click starts or ends
MIN_FRAMES = 40            # frames needed from a thumb recording before it is accepted
AIM_MIN_FRAMES = 12        # frames needed while pointing at one aim target
MAX_LOG_ROWS = 400000
TEST_TIMEOUT, TEST_TRIES = 15.0, 3

IS_WIN, IS_MAC = sys.platform == "win32", sys.platform == "darwin"
if IS_WIN:
    from ctypes import wintypes
    ctypes.windll.user32.SetProcessDPIAware()
    user32 = ctypes.windll.user32
    VX, VY = user32.GetSystemMetrics(76), user32.GetSystemMetrics(77)
    VW, VH = user32.GetSystemMetrics(78), user32.GetSystemMetrics(79)
    PW, PH = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    MOVE, LDOWN, LUP = 0x1, 0x2, 0x4
    ABSOLUTE, VIRTUALDESK = 0x8000, 0x4000
    SPI_GETMOUSE, SPI_SETMOUSE, SPI_GETWORKAREA = 0x0003, 0x0004, 0x0030

    VK = {"w": 0x57, "s": 0x53, "a": 0x41, "d": 0x44, "q": 0x51, "e": 0x45, "r": 0x52}
    VK_SHIFT, VK_CTRL, VK_ALT, VK_SPACE, VK_ESC, VK_ENTER = 0x10, 0x11, 0x12, 0x20, 0x1B, 0x0D
    VK_Y, VK_N = 0x59, 0x4E
    MOD_VKS = {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}
    OTHER_VKS = [v for v in range(1, 0x88) if v not in MOD_VKS]
    ANY_VKS = [v for v in range(8, 0x88) if v != VK_ESC] + [0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5]

    SUPER_VKS = (0x5B, 0x5C)
    NUM_KEYS = {**{0x30 + n: n for n in range(1, 10)}, **{0x60 + n: n for n in range(1, 10)}}

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                    ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


    class INPUT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT)]
        _anonymous_ = ("u",)
        _fields_ = [("type", wintypes.DWORD), ("u", _U)]


    def send(flags, dx=0, dy=0):
        inp = INPUT(type=0)
        inp.mi = MOUSEINPUT(dx, dy, 0, flags, 0, 0)
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


    def move_to(x, y):
        """Absolute move: Windows pointer acceleration does not change absolute positions."""
        x = min(max(int(x), VX), VX + VW - 1)
        y = min(max(int(y), VY), VY + VH - 1)
        send(MOVE | ABSOLUTE | VIRTUALDESK, min(65535, int((x - VX) * 65536 / VW) + 1),
             min(65535, int((y - VY) * 65536 / VH) + 1))


    def cursor_pos():
        p = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(p))
        return p.x, p.y


    def work_area():
        """Screen area without the taskbar, as (x, y, width, height)."""
        try:
            r = wintypes.RECT()
            if user32.SystemParametersInfoW(SPI_GETWORKAREA, 0, ctypes.byref(r), 0) and r.right - r.left > 200:
                return int(r.left), int(r.top), int(r.right - r.left), int(r.bottom - r.top)
        except Exception:
            pass
        return 0, 0, PW, PH


    def key_down(vk):
        return bool(user32.GetAsyncKeyState(vk) & 0x8000)
else:
    # ---------- macOS: Quartz events replace the Windows user32 calls ----------
    import Quartz as Q
    from AppKit import NSApplication, NSScreen
    _b = Q.CGDisplayBounds(Q.CGMainDisplayID())
    VX, VY, VW, VH = int(_b.origin.x), int(_b.origin.y), int(_b.size.width), int(_b.size.height)
    PW, PH = VW, VH
    MOVE, LDOWN, LUP = 0x1, 0x2, 0x4
    _HID = Q.kCGEventSourceStateHIDSystemState
    # macOS virtual key codes; modifiers and mouse buttons get pseudo codes read from flag / button state
    VK = {"w": 13, "s": 1, "a": 0, "d": 2, "q": 12, "e": 14, "r": 15}
    VK_SPACE, VK_ESC = 49, 53
    VK_SHIFT, VK_CTRL, VK_ALT, VK_CMD = 1001, 1002, 1003, 1004
    MB_LEFT, MB_RIGHT = 2001, 2002
    SUPER_VKS = (VK_CMD,)
    _FLAGS = {VK_SHIFT: Q.kCGEventFlagMaskShift, VK_CTRL: Q.kCGEventFlagMaskControl,
              VK_ALT: Q.kCGEventFlagMaskAlternate, VK_CMD: Q.kCGEventFlagMaskCommand}
    _BUTTONS = {MB_LEFT: Q.kCGMouseButtonLeft, MB_RIGHT: Q.kCGMouseButtonRight}
    _PHYS_MODS = set(range(54, 64))       # physical shift/ctrl/option/cmd/caps/fn keys
    MOD_VKS = _PHYS_MODS | set(_FLAGS)
    OTHER_VKS = [v for v in range(0, 128) if v not in _PHYS_MODS] + [MB_LEFT, MB_RIGHT]
    ANY_VKS = [v for v in range(0, 128) if v not in _PHYS_MODS and v != VK_ESC] + list(_FLAGS)
    _btn_down = [False]

    def _post(kind, x, y):
        ev = Q.CGEventCreateMouseEvent(None, kind, (x, y), Q.kCGMouseButtonLeft)
        Q.CGEventPost(Q.kCGHIDEventTap, ev)

    def cursor_pos():
        p = Q.CGEventGetLocation(Q.CGEventCreate(None))
        return int(p.x), int(p.y)

    def send(flags, dx=0, dy=0):
        x, y = cursor_pos()
        if flags & LDOWN:
            _btn_down[0] = True
            _post(Q.kCGEventLeftMouseDown, x, y)
        if flags & LUP:
            _btn_down[0] = False
            _post(Q.kCGEventLeftMouseUp, x, y)

    def move_to(x, y):
        """macOS needs 'dragged' events while the button is held, or apps see a click with no drag."""
        x = min(max(int(x), VX), VX + VW - 1)
        y = min(max(int(y), VY), VY + VH - 1)
        _post(Q.kCGEventLeftMouseDragged if _btn_down[0] else Q.kCGEventMouseMoved, x, y)

    def work_area():
        """Screen area without the menu bar and Dock, as (x, y, width, height) in top-left coordinates."""
        try:
            s = NSScreen.mainScreen()
            f, v = s.frame(), s.visibleFrame()
            top = int(f.size.height - (v.origin.y + v.size.height))
            if v.size.width > 200:
                return int(v.origin.x), top, int(v.size.width), int(v.size.height)
        except Exception:
            pass
        return 0, 0, PW, PH

    def key_down(vk):
        if vk in _FLAGS:
            return bool(Q.CGEventSourceFlagsState(_HID) & _FLAGS[vk])
        if vk in _BUTTONS:
            return bool(Q.CGEventSourceButtonState(_HID, _BUTTONS[vk]))
        return bool(Q.CGEventSourceKeyState(_HID, vk))
    VK_Y, VK_N, VK_ENTER = 16, 45, 36
    NUM_KEYS = {18: 1, 19: 2, 20: 3, 21: 4, 23: 5, 22: 6, 26: 7, 28: 8, 25: 9}

if not (IS_WIN or IS_MAC):
    raise SystemExit("Gesture Mouse runs on Windows and macOS only.")
FONT = "Segoe UI" if IS_WIN else "Helvetica Neue"
FAST_PX_S = 1.3 * PW       # hand speed (pixels per second) above which a new click will not start

COMMANDS = [("W / S", "Sensitivity\nup / down (hold)"), ("A / D", "Dead zone\nsmaller / larger (hold)"),
            ("Q / E", "Thumb press\nless / more sensitive (hold)"), ("Shift", "Start or stop\n(tap)"),
            ("R", "Recenter after 3 seconds\n(point at screen middle)"), ("Ctrl", "Recalibrate aim\n(tap)"),
            ("Space", "Train thumb fold"), ("Esc", "Cancel a setup\n(hold 2 seconds to quit)")]

HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

COMPLAINTS = {1: "The cursor is shaky", 2: "The cursor is slow or laggy", 3: "It clicks when I do not want it to",
              4: "My clicks do not register", 5: "Hard to aim in the middle of the screen",
              6: "Hard to reach the edges or the aim is off"}




class KeyPoller(threading.Thread):
    """Reads the keyboard about 200 times a second from any window, so short taps are never missed.
    Shift and Ctrl count only as a clean tap (no other key pressed meanwhile), so typing and shortcuts do not
    trigger them. The main loop collects the events with take()."""
    def __init__(self):
        super().__init__(daemon=True)
        self.lock, self.alive = threading.Lock(), True
        self.taps = {VK_SHIFT: [False, 0.0, True], VK_CTRL: [False, 0.0, True]}
        self.prev, self.any_prev, self.esc_t, self.esc_ok, self.block_quit = {}, set(), None, True, False
        self.ev = self.blank()

    @staticmethod
    def blank():
        return {"shift": False, "ctrl": False, "space": False, "r": False, "esc": False, "quit": False, "new": set()}

    def edge(self, name, vk):
        d = key_down(vk)
        e = d and not self.prev.get(name, False)
        self.prev[name] = d
        return e

    def run(self):
        while self.alive:
            self.poll(time.monotonic())
            time.sleep(0.005)

    def poll(self, now):
        cur = {v for v in ANY_VKS if key_down(v)}
        new = cur - self.any_prev
        self.any_prev = cur
        mods = key_down(VK_ALT) or any(key_down(k) for k in SUPER_VKS)
        got = {}
        for vk, name in ((VK_SHIFT, "shift"), (VK_CTRL, "ctrl")):
            was, t0, clean = self.taps[vk]
            d = key_down(vk)
            if d and not was:
                t0, clean = now, True
            if d and clean and (mods or any(key_down(v) for v in OTHER_VKS)):
                clean = False
            if was and not d and clean and now - t0 < 0.6:
                got[name] = True
            self.taps[vk] = [d, t0, clean]
        plain = not (mods or self.taps[VK_SHIFT][0] or self.taps[VK_CTRL][0])
        if self.edge("space", VK_SPACE) and plain:
            got["space"] = True
        if self.edge("r", VK["r"]) and plain:
            got["r"] = True
        esc = key_down(VK_ESC)
        if esc and self.esc_t is None:
            self.esc_t, self.esc_ok = now, not self.block_quit
            got["esc"] = True
        elif esc and self.esc_ok and now - self.esc_t >= 2.0:
            got["quit"] = True
        if not esc:
            self.esc_t = None
        with self.lock:
            for k in got:
                self.ev[k] = True
            self.ev["new"] |= new

    def take(self):
        with self.lock:
            ev, self.ev = self.ev, self.blank()
        return ev

    @staticmethod
    def holds():
        plain = not (key_down(VK_ALT) or key_down(VK_SHIFT) or key_down(VK_CTRL) or any(key_down(k) for k in SUPER_VKS))
        return {n for n in ("w", "s", "a", "d", "q", "e") if plain and key_down(VK[n])}


class AccelGuard:
    """Turns Windows pointer acceleration (Enhance pointer precision) off while running, then restores it."""
    def __init__(self):
        self.orig = None

    def disable(self):
        if not IS_WIN:
            return
        arr = (ctypes.c_int * 3)()
        if self.orig is None and user32.SystemParametersInfoW(SPI_GETMOUSE, 0, arr, 0):
            self.orig = list(arr)
            user32.SystemParametersInfoW(SPI_SETMOUSE, 0, (ctypes.c_int * 3)(arr[0], arr[1], 0), 0)

    def restore(self):
        if self.orig is not None:
            user32.SystemParametersInfoW(SPI_SETMOUSE, 0, (ctypes.c_int * 3)(*self.orig), 0)
            self.orig = None


class CursorDriver(threading.Thread):
    """Moves the cursor toward the target about 250 times a second so motion looks smooth between camera frames."""
    def __init__(self, tau=0.035):
        super().__init__(daemon=True)
        self.tau, self.target, self.pos, self.last, self.alive = tau, None, None, None, True

    def run(self):
        if IS_WIN:
            ctypes.windll.winmm.timeBeginPeriod(1)
        prev = time.perf_counter()
        while self.alive:
            time.sleep(0.004)
            now = time.perf_counter()
            dt, prev = now - prev, now
            tgt = self.target
            if tgt is None:
                self.pos = self.last = None
                continue
            if self.pos is None:
                self.pos = tuple(float(v) for v in cursor_pos())
            a = 1 - math.exp(-dt / self.tau)
            self.pos = (self.pos[0] + (tgt[0] - self.pos[0]) * a, self.pos[1] + (tgt[1] - self.pos[1]) * a)
            p = (round(self.pos[0]), round(self.pos[1]))
            if p != self.last:
                move_to(*p)
                self.last = p
        if IS_WIN:
            ctypes.windll.winmm.timeEndPeriod(1)


class FrameGrabber(threading.Thread):
    """Reads the camera in the background so processing always uses the newest frame."""
    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap, self.frame, self.seq, self.alive = cap, None, 0, True
        self.lock = threading.Lock()

    def run(self):
        while self.alive:
            ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.seq = f, self.seq + 1
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.frame, self.seq

    def stop(self):
        self.alive = False
        self.join(timeout=1.5)


# ---------- filters ----------
class OneEuro:
    """Low pass filter that is heavy when the hand is still and light when it moves fast."""
    def __init__(self, mincutoff, beta, dcutoff=1.0):
        self.mc, self.beta, self.dc = mincutoff, beta, dcutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / dt)

    def __call__(self, x, t):
        if self.t is None:
            self.x, self.dx, self.t = x, 0.0, t
            return x
        dt = max(t - self.t, 1e-3)
        ad = self._alpha(self.dc, dt)
        self.dx = ad * ((x - self.x) / dt) + (1 - ad) * self.dx
        a = self._alpha(self.mc + self.beta * abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class AimPipe:
    """Median of the last 3 hand readings (removes single frame glitches), then the aim map, then a One Euro
    filter in screen pixels. Returns (unfiltered screen point, filtered screen point)."""
    def __init__(self, mincut, beta):
        self.buf = deque(maxlen=3)
        self.fx, self.fy = OneEuro(mincut, beta), OneEuro(mincut, beta)

    def __call__(self, f, t, mapper):
        self.buf.append(np.asarray(f, dtype=float))
        m = mapper(np.median(np.array(self.buf), axis=0))
        return m, (self.fx(float(m[0]), t), self.fy(float(m[1]), t))


class Stabilizer:
    """Dead zone that never leaves the cursor short of where you point. While your hand is still the cursor stays
    put (small shakes inside the radius are ignored). A real movement beyond the radius makes the cursor follow
    your finger exactly until you stop again. Holding your aim slightly off target makes the cursor creep there,
    so you can still aim more finely than the radius."""
    def __init__(self):
        self.hold = self.slow = self.last = self.still = None
        self.moving = False

    def __call__(self, p, t, radius, speed):
        if self.hold is None:
            self.hold, self.slow, self.last = p, p, t
            return p
        dt = min(0.2, max(t - self.last, 1e-3))
        self.last = t
        a = 1 - math.exp(-dt / 0.25)
        self.slow = (self.slow[0] + (p[0] - self.slow[0]) * a, self.slow[1] + (p[1] - self.slow[1]) * a)
        if self.moving:
            if speed < max(60.0, 3.0 * radius):
                self.still = self.still if self.still is not None else t
                if t - self.still >= 0.12:
                    self.moving, self.hold, self.slow = False, p, p
            else:
                self.still = None
            return p if self.moving else self.hold
        if math.hypot(p[0] - self.hold[0], p[1] - self.hold[1]) > radius:
            self.moving, self.still = True, None
            return p
        if math.hypot(self.slow[0] - self.hold[0], self.slow[1] - self.hold[1]) > 0.3 * radius:
            b = 1 - math.exp(-dt / 0.5)
            self.hold = (self.hold[0] + (self.slow[0] - self.hold[0]) * b,
                         self.hold[1] + (self.slow[1] - self.hold[1]) * b)
        return self.hold


class AimLock:
    """Remembers where you aimed just before a click starts, so the thumb movement does not move the cursor.
    Moving further than the drag distance while holding the click releases the lock so you can drag."""
    def __init__(self, lookback=0.25):
        self.lookback, self.hist = lookback, deque(maxlen=120)
        self.lock, self.broken = None, False

    def clear(self):
        self.hist.clear()
        self.lock, self.broken = None, False

    def pos_at(self, t):
        for ts, p in reversed(self.hist):
            if ts <= t:
                return p
        return self.hist[0][1] if self.hist else None

    def apply(self, now, target, armed, drag_px):
        self.hist.append((now, target))
        if armed:
            if self.lock is None and not self.broken:
                self.lock = self.pos_at(now - self.lookback) or target
            if self.lock is not None and math.hypot(target[0] - self.lock[0], target[1] - self.lock[1]) > drag_px:
                self.lock, self.broken = None, True
        else:
            self.lock, self.broken = None, False
        return self.lock if self.lock is not None else target


# ---------- hand geometry (uses MediaPipe's 3D hand points, so pointing at the camera still works) ----------
def _n(v):
    return float(np.linalg.norm(v))


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0.0


def _cos_at(a, b, c):
    """Cosine of the joint angle at b."""
    return float(np.dot(_unit(a - b), _unit(c - b)))


def click_feats(P):
    """16 thumb and middle finger measurements, independent of hand size and position."""
    c = P[[0, 5, 9, 13, 17]].mean(axis=0)
    normal = _unit(np.cross(P[5] - P[0], P[17] - P[0]))
    idir = _unit(P[8] - P[5])
    thumb = _unit(P[4] - P[2])
    return np.array([
        _n(P[4] - P[5]), _n(P[4] - P[9]), _n(P[4] - P[10]), _n(P[4] - P[6]), _n(P[4] - c), _n(P[4]),
        _cos_at(P[2], P[3], P[4]), _cos_at(P[1], P[2], P[3]), float(np.dot(thumb, idir)),
        float(np.dot(P[4] - c, normal)), float(np.dot(P[4] - P[5], idir)),
        _n(P[12]) / (_n(P[10]) + 1e-9), _cos_at(P[9], P[10], P[11]), _cos_at(P[10], P[11], P[12]),
        _n(P[12] - c), _n(P[12] - P[9])])


def hand_info(lm, wl, aspect):
    W = np.array([[p.x, p.y, p.z] for p in wl], dtype=float)
    P = (W - W[0]) / (_n(W[9] - W[0]) + 1e-6)
    tip = np.array([lm[8].x * aspect, lm[8].y])
    mcp = np.array([lm[5].x * aspect, lm[5].y])
    d = _unit(P[8] - P[5])
    ray = tip + (tip - mcp)
    return {"lm": lm,
            "idx_cos": float(np.dot(_unit(P[6] - P[5]), _unit(P[8] - P[6]))),
            "idx_ext": _n(P[8]) / (_n(P[6]) + 1e-9),
            "ring": _n(P[16]) / (_n(P[14]) + 1e-9), "pinky": _n(P[20]) / (_n(P[18]) + 1e-9),
            "aim": np.array([tip[0], tip[1], d[0], d[1], ray[0], ray[1]]),
            "click": click_feats(P), "tip": (lm[8].x, lm[8].y)}


def gun_check(h, was):
    """Finger gun pose: index finger straight and out, ring and little fingers curled. Looser once recognised."""
    if was:
        return h["idx_cos"] > 0.45 and h["idx_ext"] > 1.08 and h["ring"] < 1.2 and h["pinky"] < 1.25
    return h["idx_cos"] > 0.7 and h["idx_ext"] > 1.15 and h["ring"] < 1.05 and h["pinky"] < 1.1


# ---------- aim map: fitted from many on-screen targets ----------
AIM_MODELS = {"tip only": ([0, 1], False), "ray": ([4, 5], False), "tip+direction": ([0, 1, 2, 3], False),
              "tip+direction curved": ([0, 1, 2, 3], True), "direction": ([2, 3], False)}


def aim_design(F, model):
    F = np.atleast_2d(np.asarray(F, dtype=float))
    Z = np.clip((F[:, model["cols"]] - np.array(model["mu"])) / np.array(model["sd"]), -8, 8)
    parts = [Z]
    if model["quad"]:
        a, b = Z[:, -2], Z[:, -1]
        parts += [(a * a)[:, None], (a * b)[:, None], (b * b)[:, None]]
    parts.append(np.ones((len(Z), 1)))
    return np.hstack(parts)


def aim_predict(model, F):
    return aim_design(F, model) @ np.array(model["B"])


def _ridge(A, T, w, lam=1e-3):
    R = lam * np.eye(A.shape[1])
    R[-1, -1] = 0.0
    Aw = A * w[:, None]
    return np.linalg.solve(A.T @ Aw + R, Aw.T @ T)


def fit_aim(F, T, w):
    """Tries several maps from finger readings to screen pixels and keeps the one that best predicts targets it
    was not fitted on (leave one target out). A simpler map wins unless a complex one is clearly better."""
    F, T, w = np.asarray(F, float), np.asarray(T, float), np.asarray(w, float)
    tried = []
    for name, (cols, quad) in AIM_MODELS.items():
        k = len(cols) + (3 if quad else 0) + 1
        if len(F) < k + 3:
            continue
        model = {"name": name, "cols": cols, "quad": quad,
                 "mu": F[:, cols].mean(axis=0).tolist(), "sd": (F[:, cols].std(axis=0) + 1e-6).tolist()}
        A = aim_design(F, model)
        model["B"] = _ridge(A, T, w).tolist()
        pred = np.zeros_like(T)
        for i in range(len(F)):
            m = np.arange(len(F)) != i
            pred[i] = A[i] @ _ridge(A[m], T[m], w[m])
        err = np.linalg.norm(pred - T, axis=1)
        score = float(np.sqrt(np.sum(w * err ** 2) / np.sum(w)))
        tried.append({"score": score, "k": k, "model": model, "pred": pred, "err": err})
    if not tried:
        return None
    best = min(tried, key=lambda r: r["score"])
    for r in sorted(tried, key=lambda r: r["k"]):
        if r["score"] <= best["score"] * 1.05:
            best = r
            break
    best["all"] = {r["model"]["name"]: r["score"] for r in tried}
    return best


def replay_aim(model, seq, mincut, beta):
    """Runs recorded finger readings through the aim pipeline. seq: list of (t, features). Returns raw, filtered."""
    pipe = AimPipe(mincut, beta)
    mapper = lambda f: aim_predict(model, f)[0]
    raw, filt = [], []
    for t, f in seq:
        m, p = pipe(f, t, mapper)
        raw.append(m)
        filt.append(p)
    return np.array(raw), np.array(filt)


def jitter_p95(model, segs, mincut, beta, skip=4):
    devs = []
    for seq in segs:
        if len(seq) < skip + 5:
            continue
        _, p = replay_aim(model, seq, mincut, beta)
        p = p[skip:]
        devs += list(np.linalg.norm(p - np.median(p, axis=0), axis=1))
    return float(np.percentile(devs, 95)) if devs else 0.0


def lag_mean(model, segs, mincut, beta):
    lags = []
    for seq in segs:
        if len(seq) < 6:
            continue
        r, p = replay_aim(model, seq, mincut, beta)
        ts = np.array([t for t, _ in seq])
        v = np.linalg.norm(np.diff(r, axis=0), axis=1) / np.maximum(np.diff(ts), 1e-3)
        fast = np.where(v > 300)[0] + 1
        lags += list(np.linalg.norm(p[fast] - r[fast], axis=1))
    return float(np.mean(lags)) if lags else 0.0


def tune_filter(model, hover, moves, wj=1.0, wl=1.0):
    """Replays your recorded hand movement through every filter setting and picks the best balance of steadiness
    (when you hold still) and responsiveness (when you move)."""
    best = None
    for mc in (0.5, 0.8, 1.2, 1.8):
        for beta in (0.004, 0.008, 0.015, 0.03):
            j, l = jitter_p95(model, hover, mc, beta), lag_mean(model, moves, mc, beta)
            cost = wj * j + wl * 0.35 * l
            if best is None or cost < best[0]:
                best = (cost, mc, beta, j, l)
    return best


# ---------- click detector: logistic regression trained on your own recordings ----------
def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_logreg(X, y, lam=1.0, iters=25):
    X, y = np.asarray(X, float), np.asarray(y, float)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    A = np.hstack([np.clip((X - mu) / sd, -6, 6), np.ones((len(X), 1))])
    pos = min(max(y.mean(), 1e-3), 1 - 1e-3)
    sw = np.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))
    R = lam * np.eye(A.shape[1])
    R[-1, -1] = 0.0
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = _sig(A @ w)
        g = A.T @ (sw * (p - y)) + R @ w
        H = (A * (sw * p * (1 - p))[:, None]).T @ A + R + 1e-6 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist()}


def click_prob(model, f):
    z = np.clip((np.asarray(f, float) - np.array(model["mu"])) / np.array(model["sd"]), -6, 6)
    w = np.array(model["w"])
    return float(_sig(z @ w[:-1] + w[-1]))


def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos)
    if not len(neg) or not len(pos):
        return 0.0
    allv = np.concatenate([neg, pos])
    ranks = np.argsort(np.argsort(allv)) + 1
    return float((ranks[len(neg):].sum() - len(pos) * (len(pos) + 1) / 2) / (len(neg) * len(pos)))


class Click:
    """Click probability from the trained model. A click starts when the probability stays above the press level
    for a short time while the hand is not moving fast, and ends when it falls below the release level."""
    def __init__(self, model):
        self.model = model
        self.buf = deque(maxlen=3)
        self.active, self.prob, self.since, self.press = False, 0.0, None, 0.6

    def reset(self):
        self.buf.clear()
        self.active, self.prob, self.since = False, 0.0, None

    def update(self, feats, now, fast, press, sustain):
        self.press = press
        self.buf.append(click_prob(self.model, feats))
        self.prob = sorted(self.buf)[len(self.buf) // 2]
        if not self.active:
            if self.prob >= press and not fast:
                self.since = self.since if self.since is not None else now
                self.active = now - self.since >= sustain
            else:
                self.since = None
        elif self.prob <= max(0.12, press - 0.35):
            self.active, self.since = False, None

    @property
    def armed(self):
        return self.active or self.prob >= 0.5 * self.press


def simulate_click(model, seq, press, sustain):
    c, flags, probs = Click(model), [], []
    for t, f in seq:
        c.update(f, t, False, press, sustain)
        flags.append(c.active)
        probs.append(c.prob)
    return flags, probs


def rising_edges(flags):
    return int(sum(1 for i, f in enumerate(flags) if f and (i == 0 or not flags[i - 1])))


def split3(recs, a=0.6, b=0.8):
    """Splits every recording by time: first 60 percent train, next 20 percent validation, last 20 percent test.
    Splitting by time (not at random) keeps neighbouring, nearly identical frames out of the test set."""
    tr, va, te = [], [], []
    for seq in recs:
        i, j = int(len(seq) * a), int(len(seq) * b)
        tr.append(seq[:i])
        va.append(seq[i:j])
        te.append(seq[j:])
    return tr, va, te


def flat(recs):
    return [f for seq in recs for _, f in seq]


def frame_metrics(cm):
    tn, fp = cm[0]
    fn, tp = cm[1]
    n = max(tn + fp + fn + tp, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"accuracy": (tn + tp) / n, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / max(prec + rec, 1e-9)}


def threshold_model(Xn, Xp, col=0):
    """Rule based baseline like the earlier versions: one hand measurement (thumb tip to index knuckle distance)
    compared with a fixed threshold, chosen on the training and validation data. Wrapped so it runs through the
    same Click logic as the trained model."""
    a, b = np.array([f[col] for f in Xn]), np.array([f[col] for f in Xp])
    allv = np.concatenate([a, b])
    mu, sd = float(allv.mean()), float(allv.std() + 1e-6)
    sign = -1.0 if np.median(b) < np.median(a) else 1.0
    best = None
    for thr in np.percentile(allv, np.linspace(2, 98, 97)):
        tpr = np.mean(sign * (b - thr) > 0)
        tnr = np.mean(sign * (a - thr) <= 0)
        if best is None or tpr + tnr > best[0]:
            best = (tpr + tnr, float(thr))
    thr = best[1]
    w = np.zeros(len(Xn[0]) + 1)
    w[col] = sign * 20.0
    w[-1] = -sign * 20.0 * (thr - mu) / sd
    m_mu = [0.0] * len(Xn[0])
    m_sd = [1.0] * len(Xn[0])
    m_mu[col], m_sd[col] = mu, sd
    return {"mu": m_mu, "sd": m_sd, "w": w.tolist(), "thr": thr}


def run_click_test(model, bte, pte, press, sustain):
    cm = [[0, 0], [0, 0]]
    probs_b, probs_p, false_clicks, dur_b, missed, presses = [], [], 0, 0.0, 0, 0
    for row, recs in enumerate((bte, pte)):
        for seq in recs:
            if len(seq) < 2:
                continue
            flags, probs = simulate_click(model, seq, press, sustain)
            cm[row][1] += int(sum(flags))
            cm[row][0] += len(flags) - int(sum(flags))
            (probs_b if row == 0 else probs_p).extend(probs)
            if row == 0:
                false_clicks += rising_edges(flags)
                dur_b += seq[-1][0] - seq[0][0]
            else:
                presses += 1
                missed += int(not any(flags))
    out = frame_metrics(cm)
    out.update({"cm": cm, "auc": auc(probs_b, probs_p), "false_clicks": false_clicks, "default_secs": dur_b,
                "false_per_min": 60.0 * false_clicks / max(dur_b, 1e-3), "probs_b": probs_b, "probs_p": probs_p,
                "frames_b": cm[0][0] + cm[0][1], "frames_p": cm[1][0] + cm[1][1]})
    return out


def evaluate_click(base, press, neg, sustain):
    """Trains the click detector on the training split, picks the regularization strength on the validation split,
    then reports final numbers on the untouched test split, next to the rule based baseline."""
    btr, bva, bte = split3(base)
    ptr, pva, pte = split3(press)
    neg = list(neg)
    k1, k2 = int(len(neg) * 0.6), int(len(neg) * 0.8)
    ntr, nva = neg[:k1], neg[k1:k2]
    Xn, Xp = flat(btr) + ntr, flat(ptr)
    vn, vp = flat(bva) + nva, flat(pva)
    tried = []
    for lam in (0.1, 1.0, 10.0):
        m = train_logreg(Xn + Xp, [0] * len(Xn) + [1] * len(Xp), lam=lam)
        pn, pp = [click_prob(m, f) for f in vn], [click_prob(m, f) for f in vp]
        ll = -np.mean([math.log(max(1 - p, 1e-6)) for p in pn] + [math.log(max(p, 1e-6)) for p in pp])
        tried.append((auc(pn, pp), -ll, lam))
    val_auc, _, lam = max(tried)
    Xn2, Xp2 = Xn + vn, Xp + vp
    m = train_logreg(Xn2 + Xp2, [0] * len(Xn2) + [1] * len(Xp2), lam=lam)
    tb = [click_prob(m, f) for f in flat(btr) + flat(bva)]
    press_h = float(np.clip(np.percentile(tb, 99.5) + 0.1, 0.45, 0.9)) if tb else 0.6
    test = run_click_test(m, bte, pte, press_h, sustain)
    bm = threshold_model(Xn2, Xp2)
    base_res = run_click_test(bm, bte, pte, 0.5, sustain)
    return {"lam": lam, "val_auc": val_auc, "tried": tried, "press": press_h, "model": test, "baseline": base_res,
            "sizes": {"train": (len(flat(btr)), len(flat(ptr)), len(ntr)), "val": (len(flat(bva)), len(flat(pva)), len(nva)),
                      "test": (len(flat(bte)), len(flat(pte)))}}


def click_eval_lines(ev):
    s, m, b = ev["sizes"], ev["model"], ev["baseline"]
    row = lambda name, r: (f"  {name:<28}{100 * r['accuracy']:6.1f}{100 * r['precision']:7.1f}{100 * r['recall']:7.1f}"
                           f"{100 * r['f1']:7.1f}{r['auc']:8.3f}{r['false_per_min']:8.1f}")
    return [f"Split by time inside each recording: 60 percent train, 20 percent validation, 20 percent test",
            f"Frames (default, pressed, extra default from aim setup): train {s['train']}, validation {s['val']}, "
            f"test {s['test']}",
            "Validation AUC by regularization strength: " + ", ".join(f"{lam}={a:.4f}" for a, _, lam in ev["tried"]) +
            f"   chosen {ev['lam']}",
            "Test set results            acc %  prec %  rec %   F1 %    AUC   false clicks per min",
            row("trained detector (16 feats)", m), row("baseline: one distance rule", b)]


# ---------- troubleshooting files ----------
def log_path(name):
    os.makedirs(LOG_DIR, exist_ok=True)
    return os.path.join(LOG_DIR, name)


def append_report(text):
    with open(log_path("training_report.txt"), "a", encoding="utf-8") as f:
        f.write(text + "\n")


def draw_click_image(path, cm, title, base_probs, press_probs, press):
    W, H = 1180, 600
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, title, (24, 38), font, 0.8, (20, 20, 20), 2)
    cv2.putText(img, "Confusion matrix (frames, test set = last 20 percent of each recording, never used for training)", (24, 78), font, 0.6, (60, 60, 60), 1)
    x0, y0, cw, ch = 190, 170, 190, 130
    cv2.putText(img, "Detector said:", (x0 + 70, y0 - 60), font, 0.6, (0, 0, 0), 1)
    for j, lab in enumerate(("No click", "Click")):
        cv2.putText(img, lab, (x0 + j * cw + 40, y0 - 22), font, 0.6, (0, 0, 0), 1)
    for i, lab in enumerate(("Default pose", "Thumb pressed")):
        cv2.putText(img, lab, (24, y0 + i * ch + 72), font, 0.6, (0, 0, 0), 1)
        total = max(sum(cm[i]), 1)
        for j in range(2):
            frac = cm[i][j] / total
            shade = int(255 - 150 * frac)
            col = (shade, 255, shade) if i == j else (shade, shade, 255)
            tl, br = (x0 + j * cw, y0 + i * ch), (x0 + (j + 1) * cw - 6, y0 + (i + 1) * ch - 6)
            cv2.rectangle(img, tl, br, col, -1)
            cv2.rectangle(img, tl, br, (90, 90, 90), 1)
            cv2.putText(img, str(cm[i][j]), (tl[0] + 22, tl[1] + 60), font, 1.1, (0, 0, 0), 2)
            cv2.putText(img, f"{frac * 100:.1f}%", (tl[0] + 22, tl[1] + 100), font, 0.7, (40, 40, 40), 2)
    cv2.putText(img, "Rows: what you were really doing. Green = correct, red = mistakes.", (24, y0 + 2 * ch + 40), font, 0.55, (60, 60, 60), 1)
    hx, hy, hw, hh, bins = 600, 190, 540, 270, 40
    cv2.putText(img, "Click probability for every test frame", (hx, 128), font, 0.6, (0, 0, 0), 1)
    cv2.rectangle(img, (hx, hy), (hx + hw, hy + hh), (200, 200, 200), 1)
    bw = hw / bins
    for k, (vals, col) in enumerate(((base_probs, (200, 120, 30)), (press_probs, (40, 140, 240)))):
        h, _ = np.histogram(np.clip(vals, 0, 1 - 1e-6), bins=bins, range=(0, 1))
        h = h / max(h.max(), 1)
        for b in range(bins):
            bh = int(h[b] * (hh - 10))
            if bh > 0:
                x = int(hx + b * bw + k * bw / 2)
                cv2.rectangle(img, (x, hy + hh - bh), (x + int(bw / 2) - 1, hy + hh), col, -1)
    for val, col, lab, ly in ((max(0.12, press - 0.35), (110, 110, 110), "release level", hy - 30),
                              (press, (0, 0, 220), "press level", hy - 10)):
        x = int(hx + val * hw)
        cv2.line(img, (x, ly + 6), (x, hy + hh), col, 2)
        cv2.putText(img, lab, (x - 50, ly), font, 0.5, col, 1)
    for v in (0.0, 0.5, 1.0):
        x = int(hx + v * hw)
        cv2.putText(img, f"{v:.1f}", (x - 12, hy + hh + 26), font, 0.5, (0, 0, 0), 1)
    cv2.putText(img, "blue bars: default pose frames    orange bars: thumb pressed frames", (hx, hy + hh + 56), font, 0.5, (60, 60, 60), 1)
    cv2.putText(img, "Good: blue piled up near 0, orange near 1, press level in the gap.", (hx, hy + hh + 80), font, 0.5, (60, 60, 60), 1)
    cv2.imwrite(path, img)


def draw_aim_image(path, T, pred, model_name, score):
    s = 1280 / PW
    W, H = 1280, int(PH * s) + 70
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(img, (0, 0), (W - 1, int(PH * s)), (180, 180, 180), 1)
    for t, p in zip(T, pred):
        a = (int(t[0] * s), int(t[1] * s))
        b = (int(np.clip(p[0], -50, PW + 50) * s), int(np.clip(p[1], -50, PH + 50) * s))
        cv2.line(img, a, b, (60, 60, 220), 1)
        cv2.circle(img, a, 7, (200, 120, 30), 2)
        cv2.circle(img, b, 4, (60, 60, 220), -1)
    cv2.putText(img, f"Aim fit: {model_name}. Typical miss when a target is predicted without its own data: {score:.0f} px. "
                     "Blue = target, red = prediction.", (10, H - 30), font, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def draw_test_image(path, results, traces, rnd):
    s = 1280 / PW
    W, H = 1280, int(PH * s) + 70
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(img, (0, 0), (W - 1, int(PH * s)), (180, 180, 180), 1)
    for tr in traces:
        pts = [(int(p[0] * s), int(p[1] * s)) for p in tr if p is not None]
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, (215, 215, 215), 1)
    for r in results:
        (x, y), rad = r["target"], r["r"]
        cv2.circle(img, (int(x * s), int(y * s)), max(3, int(rad * s)), (200, 120, 30), 2)
        for c in r["clicks"]:
            col = (40, 170, 40) if c["hit"] else (40, 40, 220)
            cv2.circle(img, (int(c["pos"][0] * s), int(c["pos"][1] * s)), 4, col, -1)
    cv2.putText(img, f"Target test round {rnd}: blue circles = targets, green = hit clicks, red = missed clicks, "
                     "grey = cursor path", (10, H - 30), font, 0.5, (0, 0, 0), 1)
    cv2.imwrite(path, img)


def fetch(url, path):
    if not os.path.exists(path):
        print("Downloading", path)
        urllib.request.urlretrieve(url, path)


def measure_fps(cap, secs=1.2):
    for _ in range(3):
        cap.read()
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < secs:
        ok, _ = cap.read()
        n += bool(ok)
    return n / max(time.perf_counter() - t0, 1e-3)


def open_camera(index):
    """Tries a few camera modes and keeps the fastest. Returns (capture, fps, mode name) or None."""
    best = None
    modes = ((("DirectShow MJPG", cv2.CAP_DSHOW, True), ("DirectShow", cv2.CAP_DSHOW, False),
              ("Media Foundation", cv2.CAP_MSMF, False)) if IS_WIN else (("AVFoundation", cv2.CAP_AVFOUNDATION, False),))
    for name, api, mjpg in modes:
        cap = cv2.VideoCapture(index, api)
        if not cap.isOpened():
            cap.release()
            continue
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = measure_fps(cap)
        print(f"Camera {index}, {name}: {fps:.0f} fps")
        if best is None or fps > best[1] + 2:
            if best:
                best[0].release()
            best = (cap, fps, name)
        else:
            cap.release()
        if best[1] >= 24:
            break
    return best


# ---------- setup steps ----------
def target_sets():
    grid = [(x, y) for y in (0.1, 0.5, 0.9) for x in (0.08, 0.5, 0.92)]
    grid = [grid[i] for i in (4, 0, 1, 2, 5, 8, 7, 6, 3)]       # centre first, then around the edge
    ring = [(0.38, 0.5), (0.62, 0.5), (0.5, 0.36), (0.5, 0.64), (0.42, 0.42), (0.58, 0.42), (0.42, 0.58), (0.58, 0.58)]
    extra_mid = [(0.45, 0.47), (0.55, 0.47), (0.45, 0.53), (0.55, 0.53), (0.5, 0.45), (0.5, 0.55)]
    edges = [p for p in grid if p != (0.5, 0.5)]
    return grid, ring, extra_mid, edges


def test_targets():
    outer = [(0.1, 0.12), (0.5, 0.12), (0.9, 0.12), (0.9, 0.5), (0.9, 0.88), (0.5, 0.88), (0.1, 0.88), (0.1, 0.5)]
    mid = [(0.5, 0.5), (0.42, 0.44), (0.58, 0.44), (0.58, 0.56), (0.42, 0.56), (0.5, 0.4), (0.5, 0.6)]
    out = []
    for i in range(len(outer)):
        out.append((outer[i], 0.045 * PH, False))
        if i < len(mid):
            out.append((mid[i], 0.03 * PH, True))
    return [((x * PW, y * PH), r, c) for (x, y), r, c in out]


def aim_steps(points, weight, intro=None):
    s = []
    if intro:
        s.append({"type": "info", "group": "Aim", "text": intro})
    for (x, y) in points:
        mid = abs(x - 0.5) < 0.15 and abs(y - 0.5) < 0.15
        s.append({"type": "aim", "group": "Aim", "pos": (x * PW, y * PH), "w": weight * (1.5 if mid else 1.0),
                  "lead": 1.0, "dur": 1.5,
                  "text": "Point your index finger at the YELLOW target, the way you will point when using it, and "
                          "hold still. Then press any key with your other hand."})
    s.append({"type": "fit_aim", "group": "Aim"})
    return s


AIM_INTRO = ("AIM SETUP. Yellow targets will appear one at a time all over the screen, with extra targets near the "
             "middle. For each one: point your finger gun at it (index finger out, thumb up), hold still, and press "
             "any key with your other hand. After a 1 second pause it measures for 1.5 seconds. Keep your whole hand "
             "visible in the camera view on this screen. Sit where you normally sit. Press any key to begin.")


def click_steps(finger, extra=False):
    grp = "Thumb" if finger == "thumb" else "Middle finger"
    press = "FOLD your thumb down" if finger == "thumb" else "SQUEEZE your middle finger fully in"
    relaxed = "thumb up and relaxed" if finger == "thumb" else "middle finger relaxed"
    lead = "EXTRA " if extra else ""
    return [{"type": "info", "group": grp, "text": f"{lead}{grp.upper()} TRAINING. You will record two poses, 10 seconds "
             f"each: the DEFAULT pose (index finger pointing, {relaxed}) and the CLICK pose ({press.lower()}). While "
             "recording, slowly move your hand and point at different parts of the screen, so the click works "
             "everywhere. Press any key to continue."},
            {"type": "rec", "id": "base", "group": grp, "lead": 3.0, "dur": 10.0,
             "text": f"Pose 1: the DEFAULT pose. Index finger pointing, {relaxed}. Do NOT click. Slowly point around "
                     "the screen for 10 seconds. Press any key to start."},
            {"type": "rec", "id": "press", "group": grp, "lead": 3.0, "dur": 10.0,
             "text": f"Pose 2: the CLICK pose. {press} like a real click and KEEP it there while you slowly point "
                     "around the screen for 10 seconds. Press any key to start."},
            {"type": "train_click", "group": grp}]


TEST_STEP = {"type": "test", "group": "Test", "lead": 3.0,
             "text": "TARGET TEST. Now the gesture mouse is live. Red targets appear one at a time, including many "
                     "small ones in the middle. Move the cursor onto each target with your finger and click it by "
                     "folding your thumb. A target is skipped after 3 missed clicks or 15 seconds. Press any key to "
                     "start."}


class App:
    def __init__(self, camera=None, log=True, preview=True, force_setup=False, condition="normal"):
        self.cfg = copy.deepcopy(DEFAULTS)
        if os.path.exists(SETTINGS_PATH):
            try:
                old = json.load(open(SETTINGS_PATH))
                if old.get("version") == VERSION:
                    self.cfg.update(old)
                else:       # settings from an older version: keep only the camera and the click finger
                    self.cfg["camera"] = old.get("camera", 0)
                    self.cfg["click"] = old.get("click", "thumb")
            except (ValueError, OSError):
                pass
        if camera is not None:
            self.cfg["camera"] = camera
        self.force_setup, self.condition = force_setup, condition
        self.preview, self.shown, self.log_on, self.logf, self.log_rows = preview, False, log, None, 0
        self.running, self.active, self.closed = True, False, False
        self.cal, self.notice, self.notice_until = None, "", 0.0
        self.sw_visible, self.last_sw, self.sw_note, self.sw_note_until = False, 0.0, "", 0.0
        self.final_text, self.final_until, self.photo, self.ppm_ok = "", 0.0, None, True
        self.click = Click(self.cfg["click_model"]) if self.cfg["click_model"] else None
        self.pipe, self.stab, self.out_target, self.last_raw_px, self.last_p = None, None, None, None, None
        self.speed, self.fps, self.det_ms, self.loop_ms = 0.0, 0.0, 0.0, 0.0
        self.in_gun, self.held, self.hand_seen, self.last_gun_t, self.last_f = False, False, False, -99.0, None
        self.btn_down, self.freeze_until, self.pending_rest = False, 0.0, None
        self.click_events, self.recent_f, self.prev_tip = [], deque(maxlen=60), None
        self.lock = AimLock()
        self.last_seq, self.dirty, self.t_start, self.last_frame = -1, False, time.monotonic(), time.monotonic()
        self.accel = AccelGuard()
        self.accel.disable()
        atexit.register(self.accel.restore)
        self.driver = CursorDriver()
        self.driver.start()
        self.keys = KeyPoller()
        self.keys.start()
        fetch(HAND_URL, HAND_PATH)
        self.hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=HAND_PATH),
            running_mode=vision.RunningMode.VIDEO, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5))
        self.cap = None
        for idx in [self.cfg["camera"]] + [i for i in range(4) if i != self.cfg["camera"]]:
            got = open_camera(idx)
            if got:
                self.cap, self.cam_fps, self.cam_mode = got
                self.cfg["camera"] = idx
                break
        if not self.cap:
            raise SystemExit("No camera found. Plug one in or close other programs using it, then run again.")
        self.grab = FrameGrabber(self.cap)
        self.grab.start()
        self.data = self.load_data()
        self.build_overlay()
        self.build_setup_window()
        self.write_run_info()

    # ---------- settings and files ----------
    def ready(self):
        return self.click is not None and self.cfg["aim_model"] is not None

    def save(self):
        try:
            json.dump(self.cfg, open(SETTINGS_PATH, "w"), indent=1, default=float)
        except OSError:
            pass
        self.dirty = False

    def load_data(self):
        try:
            d = np.load(DATA_PATH)
            data = {k: d[k] for k in d.files}
            if tuple(data.get("screen", (0, 0))) != (PW, PH):
                data.pop("aim_F", None), data.pop("aim_T", None), data.pop("aim_w", None)
            return data
        except Exception:
            return {}

    def save_data(self):
        def go():
            d = {k: v for k, v in self.data.items()}
            d["screen"] = np.array([PW, PH])
            np.savez_compressed(DATA_PATH, **d)
        self.safe(go)

    def say(self, text, secs=6.0):
        self.notice, self.notice_until = text, time.monotonic() + secs

    def setup_note(self, text, secs=8.0):
        self.sw_note, self.sw_note_until = text, time.monotonic() + secs

    def safe(self, fn, *a):
        try:
            return fn(*a)
        except Exception as e:
            try:
                with open(log_path("errors.txt"), "a", encoding="utf-8") as f:
                    f.write(f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {getattr(fn, '__name__', fn)}: {e!r}\n")
            except OSError:
                pass

    def write_run_info(self):
        def go():
            info = [f"Started: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}", f"Version: {VERSION}",
                    f"Python: {sys.version.split()[0]} ({platform.platform()})",
                    f"OpenCV: {cv2.__version__}   MediaPipe: {getattr(mp, '__version__', '?')}   NumPy: {np.__version__}",
                    f"Screen: {PW}x{PH}   Camera index: {self.cfg['camera']}   mode: {self.cam_mode}   "
                    f"measured {self.cam_fps:.1f} fps",
                    f"Settings: {json.dumps({k: v for k, v in self.cfg.items() if k not in ('aim_model', 'click_model')}, default=float)}",
                    f"Aim map: {(self.cfg['aim_model'] or {}).get('name')}"]
            open(log_path("run_info.txt"), "w", encoding="utf-8").write("\n".join(info) + "\n")
        self.safe(go)

    # ---------- on screen HUD ----------
    def build_overlay(self):
        self.root = tk.Tk()
        r = self.root
        self.ox, self.oy, self.ow, self.oh = work_area()
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        clear = "black" if IS_WIN else "systemTransparent"
        r.configure(bg=clear)
        if IS_WIN:
            r.attributes("-transparentcolor", "black")
        else:
            r.attributes("-transparent", True)
        r.geometry(f"{self.ow}x{self.oh}+{self.ox}+{self.oy}")
        self.canvas = tk.Canvas(r, bg=clear, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        r.update()
        if IS_MAC:
            # click-through, above other apps, and visible on every Space and over full-screen apps
            try:
                for nsw in NSApplication.sharedApplication().windows():
                    nsw.setIgnoresMouseEvents_(True)
                    nsw.setLevel_(Q.CGWindowLevelForKey(Q.kCGOverlayWindowLevelKey))
                    nsw.setCollectionBehavior_(1 | 256)
            except Exception:
                pass
        try:
            if not IS_WIN:
                raise RuntimeError
            hwnd = user32.GetParent(r.winfo_id()) or r.winfo_id()
            style = user32.GetWindowLongW(hwnd, -20)
            user32.SetWindowLongW(hwnd, -20, style | 0x80000 | 0x20 | 0x80 | 0x08000000)
        except Exception:
            pass
        self.last_hud, self.hud_blank = 0.0, False

    def put(self, cv, x, y, text, color, size, width, gap):
        """Draws text and returns the y position below it."""
        if not text:
            return y
        b = cv.bbox(self.txt(cv, x, y, text, color, size, width=width, shadow=None))
        return (b[3] if b else y + size * 2) + gap

    @staticmethod
    def txt(cv, x, y, text, color, size, anchor="nw", width=None, justify="left", shadow="#101010"):
        kw = {"anchor": anchor, "font": (FONT, size, "bold"), "justify": justify}
        if width:
            kw["width"] = width
        if shadow:
            cv.create_text(x + 2, y + 2, text=text, fill=shadow, **kw)
        return cv.create_text(x, y, text=text, fill=color, **kw)

    def draw_hud(self, now):
        cv, c, W, H = self.canvas, self.cfg, self.ow, self.oh
        if self.cal or now < self.final_until:
            if not self.hud_blank:
                cv.delete("all")
                self.hud_blank = True
            return
        if now - self.last_hud < 0.1:
            return
        self.last_hud, self.hud_blank = now, False
        cv.delete("all")
        t = self.txt
        if self.active:
            state, col = "ON", "#4dff7a"
        elif not self.ready():
            state, col = "OFF  (tap Shift to run setup)", "#ff9a3c"
        else:
            state, col = "OFF  (tap Shift to start)", "#ff9a3c"
        t(cv, 24, 14, state, col, 30)
        t(cv, 24, 66, f"{self.fps:.0f} fps", "#ffffff", 20)
        if self.in_gun or self.held:
            hand, hc = ("aim held" if self.held else "pointing"), "#ffffff"
        else:
            hand, hc = ("seen, not pointing" if self.hand_seen else "no hand"), "#ff7a7a"
        t(cv, 24, 100, f"Hand: {hand}", hc, 20)
        if self.click:
            label = "Thumb" if c["click"] == "thumb" else "Middle"
            prob = self.click.prob if self.in_gun else 0.0
            t(cv, 24, 134, f"{label} press {prob:.2f}", "#ff5a5a" if self.btn_down else "#ffffff", 20)
            bx, by, bw = 26, 176, 280
            cv.create_rectangle(bx - 2, by - 2, bx + bw + 2, by + 18, fill="#101010", outline="")
            cv.create_rectangle(bx, by, bx + bw, by + 16, fill="#444444", outline="")
            cv.create_rectangle(bx, by, bx + int(bw * min(max(prob, 0), 1)), by + 16,
                                fill="#ff5a5a" if self.btn_down else "#4dff7a", outline="")
            px = bx + int(bw * min(c["press"], 1.0))
            cv.create_line(px, by - 5, px, by + 21, fill="#ffffff", width=3)
            if self.btn_down:
                t(cv, bx + bw + 14, by - 8, "CLICK", "#ff5a5a", 20)
        t(cv, W - 24, 14, f"Sensitivity  {c['sens']:.2f}x", "#ffffff", 22, anchor="ne")
        t(cv, W - 24, 52, f"Dead zone  {c['radius']:.0f} px", "#ffffff", 22, anchor="ne")
        t(cv, W - 24, 90, f"Press level  {c['press']:.2f}", "#ffffff", 22, anchor="ne")
        if now < self.notice_until:
            t(cv, W / 2, 14, self.notice, "#ffd34d", 22, anchor="n", width=int(W * 0.4), justify="center")
        cw = W / len(COMMANDS)
        for i, (key, desc) in enumerate(COMMANDS):
            cx = (i + 0.5) * cw
            t(cv, cx, H - 130, key, "#9fd8ff", 26, anchor="n")
            t(cv, cx, H - 88, desc, "#ffffff", 15, anchor="n", width=int(cw - 24), justify="center")

    # ---------- full screen setup window: camera, instructions, targets and the test ----------
    def build_setup_window(self):
        self.BG = "#14213d"
        w = tk.Toplevel(self.root)
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        w.geometry(f"{PW}x{PH}+0+0")
        w.configure(bg=self.BG)
        self.sc = tk.Canvas(w, bg=self.BG, highlightthickness=0, width=PW, height=PH, cursor="crosshair")
        self.sc.pack(fill="both", expand=True)
        w.withdraw()
        self.sw = w

    def to_photo(self, frame, w, h):
        img = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if self.ppm_ok:
            try:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                return tk.PhotoImage(master=self.sw, data=b"P6 %d %d 255\n" % (w, h) + rgb.tobytes(), format="PPM")
            except tk.TclError:
                self.ppm_ok = False
        ok, buf = cv2.imencode(".png", img)
        return tk.PhotoImage(master=self.sw, data=base64.b64encode(buf.tobytes()).decode("ascii"), format="PNG")

    def cur_step(self):
        c = self.cal
        if not c or c["i"] >= len(c["steps"]):
            return None
        return c["steps"][c["i"]]

    def draw_setup(self, now, frame):
        show = self.cal is not None or now < self.final_until
        if show != self.sw_visible:
            self.sw_visible = show
            if show:
                self.sw.deiconify()
                self.sw.lift()
                try:
                    self.sw.focus_force()
                except tk.TclError:
                    pass
            else:
                self.sw.withdraw()
        if not show or now - self.last_sw < 0.03:
            return
        self.last_sw = now
        cv, t = self.sc, self.txt
        cv.delete("all")
        note = self.sw_note if now < self.sw_note_until else ""
        step = self.cur_step() if self.cal else None
        target = None
        if step and step["type"] == "aim" and self.cal["ph"] in ("wait", "count", "measure", "done"):
            target = (step["pos"], 0.03 * PH, "#ffd34d")
        if step and step["type"] == "test" and self.cal["ph"] == "measure":
            T = self.cal["test"]
            if T["k"] < len(T["targets"]):
                (pos, r, _), flash = T["targets"][T["k"]], now < T.get("flash_until", 0)
                target = (pos, r, "#4dff7a" if flash else "#ff4d4d")
        if self.cal:
            title, body, count, phase, cc = self.setup_texts(now, step)
        else:
            title, body, count, phase, cc = "Setup finished", self.final_text, "", "", "#4dff7a"
        foot = (note + "\n" if note else "") + ("Press Esc to cancel. Nothing is changed unless you finish."
                                                if self.cal else "Troubleshooting files are in the 'troubleshooting' folder.")
        if target:
            (x, y), r, col = target
            cv.create_oval(x - r, y - r, x + r, y + r, outline=col, width=4)
            cv.create_oval(x - r * 0.55, y - r * 0.55, x + r * 0.55, y + r * 0.55, outline=col, width=2)
            cv.create_line(x - r * 1.5, y, x + r * 1.5, y, fill=col, width=2)
            cv.create_line(x, y - r * 1.5, x, y + r * 1.5, fill=col, width=2)
            cv.create_oval(x - 4, y - 4, x + 4, y + 4, fill=col, outline="")
            cw_, chh = int(min(0.34 * PW, 640)), int(0.6 * PH)
            cx0 = int(0.03 * PW) if x > PW / 2 else int(PW - cw_ - 0.03 * PW)
            cy0 = int(PH - chh - 0.04 * PH) if y < PH / 2 else int(0.04 * PH)
            cv.create_rectangle(cx0, cy0, cx0 + cw_, cy0 + chh, fill="#0d1730", outline="#2f4a80", width=2)
            yy = cy0 + 16
            yy = self.put(cv, cx0 + 18, yy, title, "#ffd34d", 18, cw_ - 36, 8)
            yy = self.put(cv, cx0 + 18, yy, body, "#ffffff", 17, cw_ - 36, 6)
            if count:
                yy = self.put(cv, cx0 + 18, yy, count, cc, 34, cw_ - 36, 2)
            if phase:
                yy = self.put(cv, cx0 + 18, yy, phase, "#9fd8ff", 15, cw_ - 36, 6)
            camw = cw_ - 36
            camh = int(camw * 0.75)
            camh = max(80, min(camh, cy0 + chh - yy - 60))
            camw = int(camh / 0.75)
            if frame is not None:
                self.photo = self.to_photo(frame, camw, camh)
                cv.create_image(cx0 + 18, yy, image=self.photo, anchor="nw")
            t(cv, cx0 + 18, yy + camh + 8, foot, "#d0d0d0", 13, width=cw_ - 36, shadow=None)
        else:
            left, wtxt = int(0.04 * PW), int(0.46 * PW)
            yy = int(0.06 * PH)
            yy = self.put(cv, left, yy, title, "#ffd34d", 26, wtxt, 18)
            yy = self.put(cv, left, yy, body, "#ffffff", 24, wtxt, 18)
            if count:
                yy = self.put(cv, left, yy, count, cc, 60 if len(count) < 5 else 36, wtxt, 10)
            if phase:
                yy = self.put(cv, left, yy, phase, "#9fd8ff", 20, wtxt, 10)
            if self.cal:
                frac = self.cal["i"] / max(len(self.cal["steps"]), 1)
                cv.create_rectangle(left, yy + 10, left + wtxt, yy + 28, fill="#2a3a60", outline="")
                cv.create_rectangle(left, yy + 10, left + int(wtxt * frac), yy + 28, fill="#4dff7a", outline="")
                yy += 44
            t(cv, left, yy, foot, "#d0d0d0", 17, width=wtxt, shadow=None)
            camx = int(0.54 * PW)
            camw = int(0.42 * PW)
            camh = int(camw * 0.75)
            if camh > 0.8 * PH:
                camh = int(0.8 * PH)
                camw = int(camh / 0.75)
            if frame is not None:
                self.photo = self.to_photo(frame, camw, camh)
                cv.create_image(camx, int(0.08 * PH), image=self.photo, anchor="nw")
                t(cv, camx, int(0.08 * PH) + camh + 10, self.cam_status(now), "#9fd8ff", 18, width=camw, shadow=None)

    def cam_status(self, now):
        s = "Finger gun seen" if self.in_gun else ("Hand seen, not in finger gun pose" if self.hand_seen else "No hand seen")
        if self.fps < 20 and now - self.t_start > 5:
            s += f"   |   camera only {self.fps:.0f} fps: add light on your hand"
        return s

    def setup_texts(self, now, step):
        c = self.cal
        typ = step["type"]
        real = [id(s) for s in c["steps"] if s["type"] in ("aim", "rec", "test")]
        title = ("First-time setup. " if c["first"] else "") + f"Round {c['round']}. {step.get('group', '')}"
        if id(step) in real:
            title += f": step {real.index(id(step)) + 1} of {len(real)}"
        body, count, phase, cc = step.get("text", ""), "", "", "#ffd34d"
        if typ == "info":
            count = "Press any key"
        elif typ in ("aim", "rec", "test"):
            ph, el = c["ph"], now - c["t0"]
            if ph == "wait":
                count, phase = "Press any key when ready", "Nothing is measured until you press a key."
            elif ph == "count":
                count, phase = str(int(step["lead"] - el) + 1), "Get ready. Hold your pose."
            elif ph == "measure" and typ != "test":
                count, phase, cc = str(int(step["dur"] - el) + 1), "Hold it. Measuring.", "#4dff7a"
                if not self.in_gun:
                    phase = "I cannot see your finger gun. Keep the whole hand in view."
            elif ph == "measure":
                T = c["test"]
                body = ("Move the cursor onto the RED target and fold your thumb to click it. "
                        f"Target {min(T['k'] + 1, len(T['targets']))} of {len(T['targets'])}.")
                count, cc = f"Hits {T['hits']}   misses {T['misses']}", "#4dff7a"
                phase = "" if self.in_gun else "I cannot see your finger gun."
            else:
                count, cc = "Got it", "#4dff7a"
        elif typ == "results":
            body = c["result_text"] + "\n\nAre you satisfied with how it works?"
            count = "Y = yes, save it     N = no, fine tune"
        elif typ == "complaints":
            lines = [f"{'[X]' if k in c['complaints'] else '[  ]'}  {k}  {v}" for k, v in COMPLAINTS.items()]
            body = "What felt wrong? Press the numbers that apply (press again to untick), then Enter.\n\n" + "\n".join(lines)
            count = "Enter = fine tune and test again"
        else:
            count = "Working..."
        return title, body, count, phase, cc

    # ---------- setups ----------
    def start_cal(self, kind, first=False):
        now = time.monotonic()
        steps = []
        grid, ring, _, _ = target_sets()
        if kind in ("aim", "all"):
            steps += aim_steps(grid + ring, 1.0, AIM_INTRO)
        if kind in ("click", "all"):
            steps += click_steps(self.cfg["click"])
        steps += [dict(TEST_STEP), {"type": "results", "group": "Results"}]
        self.cal = {"steps": steps, "i": 0, "t0": now, "ph": "wait", "buf": [], "first": first, "kind": kind,
                    "round": 1, "ignore_until": now + 0.5, "backup": copy.deepcopy(self.cfg),
                    "aim_F": [], "aim_T": [], "aim_w": [], "aim_src": [], "aim_segs": [], "neg": [],
                    "recs": {"base": [], "press": []}, "tests": [], "complaints": set(), "result_text": "",
                    "results": [], "fit": None, "samples": set(),
                    "sid": datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}
        if kind == "click" and "aim_F" in self.data:       # keep the existing aim calibration points
            self.cal["aim_F"] = list(self.data["aim_F"])
            self.cal["aim_T"] = list(self.data["aim_T"])
            self.cal["aim_w"] = list(self.data["aim_w"])
            self.cal["aim_src"] = ["previous"] * len(self.cal["aim_F"])
        self.final_until, self.sw_note = 0.0, ""
        self.keys.block_quit = True
        self.release_click()
        self.reset_aim()
        self.pending_rest = None
        self.active = False

    def cancel_cal(self):
        self.cfg = self.cal["backup"]
        self.click = Click(self.cfg["click_model"]) if self.cfg["click_model"] else None
        self.cal = None
        self.keys.block_quit = False
        self.release_click()
        self.reset_aim()
        self.final_until = 0.0
        self.say("Setup cancelled. Nothing was changed.", 4)

    def advance(self, now):
        c = self.cal
        c["i"] += 1
        c["ph"], c["t0"], c["buf"] = "wait", now, []
        c["ignore_until"] = now + 0.25

    def insert_steps(self, steps):
        c = self.cal
        c["steps"][c["i"] + 1:c["i"] + 1] = steps

    def cal_tick(self, now, hand, ev):
        c = self.cal
        step = self.cur_step()
        if step is None:
            return
        keys = ev["new"] if now >= c["ignore_until"] else set()
        anykey = bool(keys)
        typ = step["type"]
        if typ == "fit_aim":
            if self.finish_aim(now):
                self.advance(now)
            return
        if typ == "train_click":
            self.finish_click()
            self.advance(now)
            return
        if typ == "info":
            if anykey:
                self.advance(now)
            return
        if typ == "results":
            if VK_Y in keys:
                self.finish_cal()
            elif VK_N in keys:
                c["complaints"] = set()
                self.insert_steps([{"type": "complaints", "group": "Fine tuning"}])
                self.advance(now)
            return
        if typ == "complaints":
            for k in keys:
                n = NUM_KEYS.get(k)
                if n in COMPLAINTS:
                    c["complaints"] ^= {n}
            if VK_ENTER in keys:
                self.tune(now)
                self.advance(now)
            return
        el = now - c["t0"]
        if c["ph"] == "wait":
            if anykey:
                c["ph"], c["t0"] = "count", now
            return
        if c["ph"] == "count":
            if el >= step["lead"]:
                c["ph"], c["t0"], c["buf"] = "measure", now, []
                if typ == "test":
                    self.start_test(now)
            return
        if c["ph"] == "measure":
            if typ == "test":
                return              # handled by test_tick
            if el < step["dur"]:
                if hand is not None and hand["gun"]:
                    c["buf"].append((now, hand["aim"], hand["click"]))
                return
            buf, c["buf"] = c["buf"], []
            if typ == "aim":
                if len(buf) < AIM_MIN_FRAMES:
                    self.setup_note("I could not see your finger gun well enough for that target. Press a key to retry.", 6)
                    c["ph"] = "wait"
                    return
                F = np.array([b[1] for b in buf])
                c["aim_F"].append(np.median(F, axis=0))
                c["aim_T"].append(np.array(step["pos"], dtype=float))
                c["aim_w"].append(step["w"])
                c["aim_src"].append("setup")
                c["aim_segs"].append([(b[0], b[1]) for b in buf])
                c["neg"] += [b[2] for b in buf]
            else:
                if len(buf) < MIN_FRAMES:
                    self.setup_note("I could not see your finger gun well enough. Read the instruction and press a key to retry.", 6)
                    c["ph"] = "wait"
                    return
                c["recs"][step["id"]].append([(b[0], b[2]) for b in buf])
            c["ph"], c["t0"] = "done", now
            return
        if c["ph"] == "done" and el >= (0.5 if typ == "aim" else 1.2):
            self.advance(now)

    def finish_aim(self, now):
        c, cfg = self.cal, self.cfg
        fit = fit_aim(c["aim_F"], c["aim_T"], c["aim_w"])
        if fit is None:
            self.setup_note("Not enough aim points. Repeating the aim targets.", 8)
            self.insert_steps(aim_steps(target_sets()[0], 1.0))
            return True
        if fit["score"] > 0.3 * PH and c["round"] == 1 and not c.get("aim_retry"):
            c["aim_retry"] = True
            c["aim_F"], c["aim_T"], c["aim_w"], c["aim_segs"], c["aim_src"] = [], [], [], [], []
            self.setup_note(f"Your pointing was not consistent (typical miss {fit['score']:.0f} px). Repeating the aim "
                            "targets. Point the same way every time and hold still.", 10)
            grid, ring, _, _ = target_sets()
            self.insert_steps(aim_steps(grid + ring, 1.0))
            return True
        model = fit["model"]
        cfg["aim_model"], cfg["offset"], cfg["sens"] = model, [0.0, 0.0], 1.0
        c["fit"] = fit
        if c["round"] == 1:
            j = jitter_p95(model, c["aim_segs"], cfg["mincut"], cfg["beta"])
            cfg["radius"] = float(np.clip(1.3 * j + 2, 5, 120))
        self.reset_aim()
        move_to(PW // 2, PH // 2)
        c["results"].append(f"Aim map: {model['name']}, typical miss {fit['score']:.0f} px, dead zone {cfg['radius']:.0f} px.")
        self.safe(self.write_aim_report, fit)
        return True

    def write_aim_report(self, fit):
        c = self.cal
        append_report(f"==== Aim fit {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (round {c['round']}) ====\n"
                      f"Points: {len(c['aim_F'])}   chosen map: {fit['model']['name']}\n"
                      "Leave one target out error by map (px): " +
                      ", ".join(f"{k}={v:.0f}" for k, v in fit["all"].items()) +
                      f"\nWorst points (px): {', '.join(f'{e:.0f}' for e in sorted(fit['err'])[-4:])}\n"
                      f"Dead zone {self.cfg['radius']:.1f} px   filter {self.cfg['mincut']} Hz / {self.cfg['beta']}\n")
        draw_aim_image(log_path("aim_fit.png"), np.array(c["aim_T"]), fit["pred"], fit["model"]["name"], fit["score"])

    def finish_click(self):
        c, cfg = self.cal, self.cfg
        base, press = c["recs"]["base"], c["recs"]["press"]
        neg = list(c["neg"])
        if not neg and "neg" in self.data:
            neg = list(self.data["neg"])
        neg = neg[-3000:]
        ev = evaluate_click(base, press, neg, cfg["sustain"])
        c["click_eval"] = ev
        # final model on everything, with the regularization picked on the validation split
        Xn, Xp = flat(base) + neg, flat(press)
        m = train_logreg(Xn + Xp, [0] * len(Xn) + [1] * len(Xp), lam=ev["lam"])
        all_base = [click_prob(m, f) for f in flat(base)]
        trained = float(np.clip(np.percentile(all_base, 99.5) + 0.1, 0.45, 0.9))
        cfg["click_model"] = m
        cfg["press"] = float(np.clip(trained + cfg["press_bias"], 0.3, 0.95))
        self.click = Click(m)
        held_auc = ev["model"]["auc"]
        word = "clear" if held_auc >= 0.995 else ("okay" if held_auc >= 0.97 else "NOT clear")
        extra = "" if held_auc >= 0.97 else " Try a bigger thumb movement next time (Space retrains)."
        c["results"].append(f"Click trained: the press is {word} (press level {cfg['press']:.2f}).{extra}")
        r = ev["model"]
        lines = [f"==== Click training {datetime.datetime.now():%Y-%m-%d %H:%M:%S} (round {c['round']}) ====",
                 f"Click finger: {cfg['click']}   recordings: {len(base)} default, {len(press)} pressed   "
                 f"extra default frames from aim setup: {len(neg)}",
                 f"Frames: default {len(flat(base))}, pressed {len(flat(press))}"] + click_eval_lines(ev) + [
                 f"Test confusion: default no-click/click = {r['cm'][0][0]}/{r['cm'][0][1]}, "
                 f"pressed no-click/click = {r['cm'][1][0]}/{r['cm'][1][1]}",
                 f"False clicks in the test part of the default pose: {r['false_clicks']} in {r['default_secs']:.0f} s",
                 f"Press level: trained {trained:.2f} + bias {cfg['press_bias']:+.2f} = {cfg['press']:.2f}   "
                 f"sustain {cfg['sustain']:.2f} s", "Image: confusion_matrix.png", ""]
        self.safe(append_report, "\n".join(lines))
        self.safe(draw_click_image, log_path("confusion_matrix.png"), r["cm"],
                  f"{cfg['click']} click detector (test set), AUC {held_auc:.3f}, accuracy {100 * r['accuracy']:.1f}%",
                  r["probs_b"], r["probs_p"], ev["press"])

    # ---------- target test ----------
    def start_test(self, now):
        self.reset_aim()
        self.release_click()
        self.click_events = []
        self.cal["test"] = {"targets": test_targets(), "k": 0, "t_shown": now, "tries": 0, "hits": 0, "misses": 0,
                            "results": [], "trace": [], "advance_at": None, "clicks": []}

    def test_tick(self, now, hand):
        T = self.cal["test"]
        if T["k"] >= len(T["targets"]):
            return
        f = hand["aim"] if (hand is not None and hand["gun"]) else None
        T["trace"].append((now, T["k"], f, self.out_target))
        events, self.click_events = self.click_events, []
        if T["advance_at"] is not None:
            if now >= T["advance_at"]:
                self.next_target(now, T)
            return
        (tx, ty), r, mid = T["targets"][T["k"]]
        for t_ev, pos in events:
            err = math.hypot(pos[0] - tx, pos[1] - ty)
            hit = err <= r + 3
            pre = [g for (tt, k, g, _) in T["trace"] if g is not None and t_ev - 0.55 <= tt <= t_ev - 0.15]
            T["clicks"].append({"t": t_ev, "pos": pos, "hit": hit, "err": err, "k": T["k"],
                                "pre_f": np.median(np.array(pre), axis=0) if len(pre) >= 3 else None})
            if hit:
                T["hits"] += 1
                T["flash_until"] = now + 0.35
                T["advance_at"] = now + 0.35
                return
            T["misses"] += 1
            T["tries"] += 1
            if T["tries"] >= TEST_TRIES:
                T["advance_at"] = now + 0.2
                return
        if now - T["t_shown"] > TEST_TIMEOUT:
            T["timeouts"] = T.get("timeouts", 0) + 1
            T["advance_at"] = now

    def next_target(self, now, T):
        k = T["k"]
        (pos, r, mid) = T["targets"][k]
        cl = [x for x in T["clicks"] if x["k"] == k]
        hit = any(x["hit"] for x in cl)
        T["results"].append({"target": pos, "r": r, "mid": mid, "clicks": cl, "hit": hit,
                             "time": (next(x["t"] for x in cl if x["hit"]) - T["t_shown"]) if hit else None})
        T["k"] += 1
        T["tries"], T["advance_at"], T["t_shown"] = 0, None, now
        if T["k"] >= len(T["targets"]):
            self.release_click()
            self.reset_aim()
            self.finish_test(now)

    def finish_test(self, now):
        c, T = self.cal, self.cal["test"]
        c["tests"].append(T)
        res = T["results"]
        hits = sum(r["hit"] for r in res)
        times = [r["time"] for r in res if r["hit"]]
        def err_of(group):
            e = [min(x["err"] for x in r["clicks"]) for r in res if r["mid"] == group and r["clicks"]]
            return float(np.mean(e)) if e else float("nan")
        jit = self.test_jitter(T)
        c["last_stats"] = {"hits": hits, "n": len(res), "misses": T["misses"], "timeouts": T.get("timeouts", 0),
                           "time": float(np.mean(times)) if times else float("nan"),
                           "err_mid": err_of(True), "err_out": err_of(False), "jitter": jit}
        s = c["last_stats"]
        c["result_text"] = (f"Test round {c['round']}: hit {hits} of {len(res)} targets.\n"
                            f"Average time to hit: {s['time']:.1f} s.   Missed clicks: {s['misses']}.   "
                            f"Skipped targets: {len(res) - hits}.\n"
                            f"Average click distance from centre: middle targets {s['err_mid']:.0f} px, "
                            f"edge targets {s['err_out']:.0f} px.\n"
                            f"Cursor shake while holding still: {jit:.0f} px (dead zone {self.cfg['radius']:.0f} px).\n"
                            + ("\n".join(c["results"]) if c["results"] else ""))
        self.safe(self.write_test_report, T, c["round"])
        c["ph"], c["t0"] = "done", now

    def test_jitter(self, T):
        segs = self.hover_segments([T])
        model = self.cfg["aim_model"]
        return jitter_p95(model, segs, self.cfg["mincut"], self.cfg["beta"]) if segs else 0.0

    @staticmethod
    def hover_segments(tests):
        segs = []
        for T in tests:
            for cl in T["clicks"]:
                seq = [(tt, g) for (tt, k, g, _) in T["trace"] if g is not None and cl["t"] - 0.8 <= tt <= cl["t"] - 0.15]
                if len(seq) >= 6:
                    segs.append(seq)
        return segs

    @staticmethod
    def move_segments(tests):
        segs = []
        for T in tests:
            cur, last_k = [], None
            for (tt, k, g, _) in T["trace"]:
                if g is None or k != last_k:
                    if len(cur) >= 6:
                        segs.append(cur)
                    cur = []
                last_k = k
                if g is not None:
                    cur.append((tt, g))
            if len(cur) >= 6:
                segs.append(cur)
        return segs

    def write_test_report(self, T, rnd):
        s = self.cal["last_stats"]
        lines = [f"==== Target test round {rnd} {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ====",
                 f"Hits {s['hits']}/{s['n']}   missed clicks {s['misses']}   timeouts {s['timeouts']}   "
                 f"mean time {s['time']:.2f} s",
                 f"Mean click error: middle {s['err_mid']:.1f} px, edges {s['err_out']:.1f} px   "
                 f"hover shake p95 {s['jitter']:.1f} px",
                 f"Settings: sens {self.cfg['sens']:.2f}  dead zone {self.cfg['radius']:.1f}  filter "
                 f"{self.cfg['mincut']} Hz / {self.cfg['beta']}  press {self.cfg['press']:.2f}  "
                 f"drag lock {self.cfg['lock_px']:.0f} px"]
        for i, r in enumerate(T["results"]):
            lines.append(f"  target {i + 1} at ({r['target'][0]:.0f},{r['target'][1]:.0f}) r={r['r']:.0f} "
                         f"{'middle' if r['mid'] else 'edge'}: {'hit' if r['hit'] else 'MISSED'}, "
                         f"{len(r['clicks'])} click(s), "
                         + (f"{r['time']:.1f} s" if r["time"] is not None else "-"))
        append_report("\n".join(lines) + "\nImage: target_test_round%d.png\n" % rnd)
        traces = []
        for k in range(len(T["results"])):
            traces.append([p for (tt, kk, g, p) in T["trace"] if kk == k])
        draw_test_image(log_path(f"target_test_round{rnd}.png"), T["results"], traces, rnd)

    def tune(self, now):
        """Fine tuning after an unsatisfying test: refit the aim with the test clicks, replay the recorded movement
        to pick filter and dead zone settings, adjust the click, and queue extra training where it is needed."""
        c, cfg = self.cal, self.cfg
        comp = c["complaints"]
        notes = []
        for T in c["tests"][-1:]:
            for cl in T["clicks"]:
                if cl["pre_f"] is not None:
                    pos, _, _ = T["targets"][cl["k"]]
                    c["aim_F"].append(cl["pre_f"])
                    c["aim_T"].append(np.array(pos, dtype=float))
                    c["aim_w"].append(1.0)
                    c["aim_src"].append("test")
        extra = []
        grid, ring, extra_mid, edges = target_sets()
        if 5 in comp:
            extra += aim_steps(extra_mid + [(0.5, 0.5)], 2.0, "EXTRA MIDDLE TARGETS. A few more targets near the "
                               "middle of the screen, same as before: point, hold still, press any key. "
                               "Press any key to begin.")[:-1]
            notes.append("added middle targets")
        if 6 in comp:
            extra += aim_steps(edges, 1.5, "EXTRA EDGE TARGETS. A few more targets near the edges of the screen, "
                               "same as before. Press any key to begin.")[:-1]
            notes.append("added edge targets")
        if extra:
            extra.append({"type": "fit_aim", "group": "Aim"})
        else:
            fit = fit_aim(c["aim_F"], c["aim_T"], c["aim_w"])
            if fit:
                cfg["aim_model"], c["fit"] = fit["model"], fit
                cfg["offset"] = [0.0, 0.0]
                notes.append(f"aim refit ({fit['model']['name']}, typical miss {fit['score']:.0f} px)")
                self.safe(self.write_aim_report, fit)
        wj = 2.5 if 1 in comp else 1.0
        wl = 2.5 if 2 in comp else 1.0
        hover = self.hover_segments(c["tests"]) + c["aim_segs"]
        moves = self.move_segments(c["tests"])
        if cfg["aim_model"] and hover:
            best = tune_filter(cfg["aim_model"], hover, moves, wj, wl)
            _, cfg["mincut"], cfg["beta"], j, l = best
            r = 1.3 * j + 2
            r *= 1.25 if 1 in comp else 1.0
            r *= 0.8 if 2 in comp else 1.0
            cfg["radius"] = float(np.clip(r, 5, 120))
            notes.append(f"filter {cfg['mincut']} Hz / {cfg['beta']}, dead zone {cfg['radius']:.0f} px")
        drags = []
        for T in c["tests"]:
            for cl in T["clicks"]:
                pts = [p for (tt, k, g, p) in T["trace"] if p is not None and cl["t"] <= tt <= cl["t"] + 0.4]
                if pts:
                    drags.append(max(math.hypot(p[0] - cl["pos"][0], p[1] - cl["pos"][1]) for p in pts))
        if drags:
            cfg["lock_px"] = float(np.clip(1.5 * np.percentile(drags, 90), 30, 0.08 * PW))
        if 3 in comp:
            cfg["press_bias"] = min(0.3, cfg["press_bias"] + 0.06)
            cfg["sustain"] = min(0.25, cfg["sustain"] + 0.04)
        if 4 in comp:
            cfg["press_bias"] = max(-0.3, cfg["press_bias"] - 0.06)
            cfg["sustain"] = max(0.06, cfg["sustain"] - 0.03)
        if 3 in comp or 4 in comp:
            extra += click_steps(cfg["click"], extra=True)
            notes.append("extra thumb recording")
        c["round"] += 1
        c["results"] = []
        c["test"] = None
        self.insert_steps(extra + [dict(TEST_STEP), {"type": "results", "group": "Results"}])
        self.setup_note("Fine tuned: " + ("; ".join(notes) if notes else "settings refreshed") + ".", 12)
        self.safe(append_report, f"==== Fine tuning {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ====\n"
                                 f"Complaints: {[COMPLAINTS[k] for k in sorted(comp)]}\nChanges: {notes}\n")
        self.reset_aim()

    def finish_cal(self):
        c, cfg = self.cal, self.cfg
        if c["aim_F"]:
            self.data["aim_F"] = np.array(c["aim_F"])
            self.data["aim_T"] = np.array(c["aim_T"])
            self.data["aim_w"] = np.array(c["aim_w"])
        if c["neg"]:
            self.data["neg"] = np.array(c["neg"][-3000:])
        self.save_data()
        self.save()
        self.safe(self.save_session)
        s = c.get("last_stats") or {}
        self.final_text = (f"Saved. Last test: hit {s.get('hits', 0)} of {s.get('n', 0)} targets.\n"
                           f"Sensitivity {cfg['sens']:.2f}x, dead zone {cfg['radius']:.0f} px, press level "
                           f"{cfg['press']:.2f}.\nGesture control is now ON. Tap Shift to stop.")
        self.final_until = time.monotonic() + 6.0
        self.cal = None
        self.keys.block_quit = False
        self.active = True
        self.reset_aim()
        self.write_run_info()

    def save_session(self):
        """Saves this setup as one labelled dataset session: every thumb frame with its label (0 default, 1 pressed),
        every aim reading with the target it was aimed at, and the target test results."""
        c = self.cal
        os.makedirs(DATASET_DIR, exist_ok=True)
        X, y, rid, ts = [], [], [], []
        k = 0
        for lab, name in ((0, "base"), (1, "press")):
            for seq in c["recs"][name]:
                for t, f in seq:
                    X.append(f), y.append(lab), rid.append(k), ts.append(t)
                k += 1
        tests = []
        for rnd, T in enumerate(c["tests"], 1):
            tests.append({"round": rnd, "results": [{"target": [float(v) for v in r["target"]], "r": float(r["r"]),
                                                      "mid": bool(r["mid"]), "hit": bool(r["hit"]),
                                                      "time": r["time"], "clicks": len(r["clicks"]),
                                                      "err": min((x["err"] for x in r["clicks"]), default=None)}
                                                     for r in T["results"]]})
        meta = {"session": c["sid"], "condition": self.condition, "kind": c["kind"], "rounds": c["round"],
                "screen": [PW, PH], "camera_fps": self.cam_fps, "camera_mode": self.cam_mode,
                "click_finger": self.cfg["click"], "sustain": self.cfg["sustain"],
                "settings": {k2: v for k2, v in self.cfg.items() if k2 not in ("aim_model", "click_model")},
                "aim_model": (self.cfg["aim_model"] or {}).get("name"), "tests": tests}
        segs = c["aim_segs"]
        np.savez_compressed(os.path.join(DATASET_DIR, f"session_{c['sid']}.npz"),
                            click_X=np.array(X, float).reshape(-1, 16), click_y=np.array(y, int),
                            click_rec=np.array(rid, int), click_t=np.array(ts, float),
                            neg_X=np.array(c["neg"][-3000:], float).reshape(-1, 16),
                            aim_F=np.array(c["aim_F"], float).reshape(-1, 6), aim_T=np.array(c["aim_T"], float).reshape(-1, 2),
                            aim_w=np.array(c["aim_w"], float), aim_src=np.array(c["aim_src"] or ["setup"] * len(c["aim_F"])),
                            seg_F=np.array([f for sg in segs for _, f in sg], float).reshape(-1, 6),
                            seg_t=np.array([t for sg in segs for t, _ in sg], float),
                            seg_id=np.array([i for i, sg in enumerate(segs) for _ in sg], int),
                            meta=np.array(json.dumps(meta, default=float)))

    def save_sample(self, now, frame):
        """Keeps a few labelled camera snapshots (with the hand points drawn) for reports."""
        c, st = self.cal, self.cur_step()
        if st is None or c["ph"] != "measure" or now - c["t0"] < 0.8 or id(st) in c["samples"] or not self.in_gun:
            return
        if st["type"] == "aim":
            n = sum(1 for x in c["steps"][:c["i"] + 1] if x["type"] == "aim")
            if n > 4:
                return
            label = f"aim_target{n}_x{int(st['pos'][0])}_y{int(st['pos'][1])}"
        elif st["type"] == "rec":
            label = "thumb_default" if st["id"] == "base" else "thumb_pressed"
        else:
            return
        c["samples"].add(id(st))
        d = os.path.join(DATASET_DIR, "samples")
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, f"{c['sid']}_r{c['round']}_{label}.jpg"), frame)

    # ---------- aiming and clicking ----------
    def mapper(self, f):
        c = self.cfg
        base = aim_predict(c["aim_model"], f)[0]
        return (PW / 2 + c["sens"] * (base[0] - PW / 2) + c["offset"][0],
                PH / 2 + c["sens"] * (base[1] - PH / 2) + c["offset"][1])

    def reset_aim(self):
        self.pipe = self.stab = self.out_target = self.last_p = self.last_raw_px = None
        self.speed = 0.0
        self.lock.clear()
        self.driver.target = None

    def aim_step(self, f, freeze, armed, now):
        c = self.cfg
        if self.pipe is None:
            self.pipe, self.stab = AimPipe(c["mincut"], c["beta"]), Stabilizer()
            self.lock.lookback = c["sustain"] + 0.15
        m, p = self.pipe(f, now, self.mapper)
        if self.last_p is not None:
            sp = math.hypot(p[0] - self.last_p[0], p[1] - self.last_p[1]) / max(now - self.last_p_t, 1e-3)
            self.speed = 0.5 * self.speed + 0.5 * sp
        self.last_p, self.last_p_t, self.last_raw_px = p, now, m
        if freeze and self.out_target is not None:
            return
        t = self.stab(p, now, c["radius"], self.speed)
        t = self.lock.apply(now, t, armed, c["lock_px"])
        t = (min(max(t[0], 0), PW - 1), min(max(t[1], 0), PH - 1))
        self.out_target = t
        self.driver.target = t

    def release_click(self):
        if self.btn_down:
            send(LUP)
            self.btn_down = False

    def control(self, now, hand):
        c = self.cfg
        gun = hand is not None and hand["gun"]
        f, self.held = None, False
        if gun:
            f, self.last_gun_t, self.last_f = hand["aim"], now, hand["aim"]
            self.recent_f.append((now, f))
        elif now - self.last_gun_t < DROP_HOLD and self.last_f is not None:
            f, self.held = self.last_f, True
        if gun:
            was = self.click.active
            self.click.update(hand["click"], now, self.speed > FAST_PX_S, c["press"], c["sustain"])
            if self.click.active != was:
                self.freeze_until = now + FREEZE_AFTER_CLICK
        elif not self.held:
            self.click.reset()
        want = self.click.active and (gun or self.held)
        if f is not None:
            self.aim_step(f, now < self.freeze_until, bool(self.click.armed and (gun or self.held)), now)
        else:
            self.reset_aim()
        if want and not self.btn_down:
            send(LDOWN)
            self.btn_down = True
            self.click_events.append((now, self.out_target or cursor_pos()))
        elif not want and self.btn_down:
            send(LUP)
            self.btn_down = False

    def recenter(self, now):
        fs = [f for t, f in self.recent_f if now - t <= 0.6]
        if len(fs) < 3 or self.cfg["aim_model"] is None:
            self.say("Could not see your finger gun. Press R and try again.", 4)
            return
        base = aim_predict(self.cfg["aim_model"], np.median(np.array(fs), axis=0))[0]
        s = self.cfg["sens"]
        self.cfg["offset"] = [float(-s * (base[0] - PW / 2)), float(-s * (base[1] - PH / 2))]
        self.reset_aim()
        move_to(PW // 2, PH // 2)
        self.dirty = True
        self.say("Screen center set.", 3)

    # ---------- keyboard commands ----------
    def handle_keys(self, now, dt):
        ev = self.keys.take()
        c = self.cfg
        if ev["esc"] and self.cal:
            self.cancel_cal()
            return ev
        if ev["quit"]:
            self.running = False
            return ev
        if self.cal:
            return ev
        if ev["shift"]:
            if not self.ready():
                self.start_cal("all" if self.click is None and c["aim_model"] is None else
                               ("click" if self.click is None else "aim"), first=True)
            else:
                self.active = not self.active
                self.release_click()
                self.reset_aim()
            return ev
        if not self.active:
            return ev
        if ev["ctrl"]:
            self.start_cal("aim")
        elif ev["space"]:
            self.start_cal("click")
        elif ev["r"]:
            self.pending_rest = now + 3
            self.say("Point at the middle of the screen and hold still: setting it in 3 seconds.", 3.5)
        hold = self.keys.holds()
        if hold:
            if "w" in hold or "s" in hold:
                c["sens"] = min(SENS_MAX, max(SENS_MIN, c["sens"] * math.exp(SENS_RATE * dt * (("w" in hold) - ("s" in hold)))))
            if "d" in hold or "a" in hold:
                c["radius"] = min(150.0, max(0.0, c["radius"] + DZ_RATE * dt * (("d" in hold) - ("a" in hold))))
            if "e" in hold or "q" in hold:
                c["press"] = min(0.98, max(0.2, c["press"] - PRESS_RATE * dt * (("e" in hold) - ("q" in hold))))
            self.dirty = True
        return ev

    # ---------- hands ----------
    def find_hand(self, res, aspect):
        hands = []
        lms = res.hand_landmarks or []
        wls = getattr(res, "hand_world_landmarks", None) or []
        for i, lm in enumerate(lms):
            if i < len(wls) and wls[i]:
                h = hand_info(lm, wls[i], aspect)
                h["gun"] = gun_check(h, self.in_gun)
                hands.append(h)
        self.hand_seen = bool(hands)
        if not hands:
            self.in_gun = False
            return None
        def dist(h):
            return 0.0 if self.prev_tip is None else math.hypot(h["tip"][0] - self.prev_tip[0], h["tip"][1] - self.prev_tip[1])
        guns = [h for h in hands if h["gun"]]
        best = min(guns or hands, key=dist)
        if best["gun"]:
            self.prev_tip = best["tip"]
        self.in_gun = best["gun"]
        return best

    # ---------- main loop ----------
    def run(self):
        t0 = tick = self.t_start = time.monotonic()
        if self.force_setup or not self.ready():
            self.start_cal("all" if (self.force_setup or (self.click is None and self.cfg["aim_model"] is None)) else
                           ("click" if self.click is None else "aim"), first=not self.ready())
        dirty_t, frame = 0.0, None
        while self.running:
            try:
                self.root.update()
            except tk.TclError:
                break
            new, seq = self.grab.latest()
            if new is None or seq == self.last_seq:
                time.sleep(0.002)
                continue
            self.last_seq = seq
            loop_start = time.perf_counter()
            frame = cv2.flip(new, 1)
            h, w = frame.shape[:2]
            now = time.monotonic()
            dt = min(0.2, max(0.0, now - self.last_frame))
            self.last_frame = now
            self.fps = 0.9 * self.fps + 0.1 / max(now - tick, 1e-3)
            tick = now
            ev = self.handle_keys(now, dt)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            td = time.perf_counter()
            res = self.hand.detect_for_video(img, int((now - t0) * 1000))
            self.det_ms = 0.9 * self.det_ms + 0.1 * (time.perf_counter() - td) * 1000
            hand = self.find_hand(res, w / h)
            if self.cal:
                self.cal_tick(now, hand, ev)
            step = self.cur_step() if self.cal else None
            testing = step is not None and step["type"] == "test" and self.cal["ph"] == "measure"
            if (self.active and not self.cal and self.ready()) or testing:
                self.control(now, hand)
                if testing:
                    self.test_tick(now, hand)
            else:
                self.release_click()
                self.driver.target = None
                if self.click:
                    self.click.reset()
            if not testing:
                self.click_events = []
            if self.pending_rest and now >= self.pending_rest:
                self.pending_rest = None
                self.recenter(now)
            if self.dirty and now - dirty_t > 1.0:
                dirty_t = now
                self.save()
            self.loop_ms = 0.9 * self.loop_ms + 0.1 * (time.perf_counter() - loop_start) * 1000
            if self.log_on:
                self.safe(self.write_log, now, hand)
            self.draw_landmarks(frame, hand, res)
            if self.cal:
                self.safe(self.save_sample, now, frame)
            self.draw_hud(now)
            self.draw_setup(now, frame)
            if self.preview and not (self.cal or now < self.final_until):
                self.draw_fps(frame, now)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if self.shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                self.shown = True
            elif self.shown:
                cv2.destroyWindow(WINDOW)
                cv2.waitKey(1)
                self.shown = False
        self.quit()

    def draw_landmarks(self, frame, hand, res):
        h, w = frame.shape[:2]
        for lm in (res.hand_landmarks or []):
            mine = hand is not None and lm is hand["lm"]
            col = (0, 255, 120) if (mine and self.in_gun) else (0, 200, 255)
            for a, b in HAND_LINKS:
                cv2.line(frame, (int(lm[a].x * w), int(lm[a].y * h)), (int(lm[b].x * w), int(lm[b].y * h)), col, 2)
            for p in lm:
                cv2.circle(frame, (int(p.x * w), int(p.y * h)), 4, col, -1)
            if mine and self.in_gun:
                tip = (int(lm[8].x * w), int(lm[8].y * h))
                end = (int((2 * lm[8].x - lm[5].x) * w), int((2 * lm[8].y - lm[5].y) * h))
                cv2.line(frame, tip, end, (0, 255, 255), 3)

    def draw_fps(self, frame, now):
        slow = "   SLOW CAMERA: add light" if self.fps < 20 and now - self.t_start > 5 else ""
        cv2.putText(frame, f"{self.fps:.0f} fps{slow}", (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    def write_log(self, now, hand):
        if self.log_rows >= MAX_LOG_ROWS:
            return
        if self.logf is None:
            self.logf = open(log_path("diagnostics.csv"), "w", buffering=1)
            self.logf.write("t,state,step,phase,hands,gun,held,click,prob,press,raw_x,raw_y,filt_x,filt_y,"
                            "target_x,target_y,fps,sens,dead_zone,speed,detect_ms,loop_ms,idx_cos,idx_ext,ring,pinky\n")
        step = self.cur_step() if self.cal else None
        state = "setup" if self.cal else ("on" if self.active else "off")
        def xy(p):
            return (f"{p[0]:.1f}", f"{p[1]:.1f}") if p is not None else ("", "")
        hs = (f"{hand['idx_cos']:.2f},{hand['idx_ext']:.2f},{hand['ring']:.2f},{hand['pinky']:.2f}"
              if hand is not None else ",,,")
        rx, ry = xy(self.last_raw_px)
        fx, fy = xy(self.last_p)
        tx, ty = xy(self.out_target)
        self.logf.write(f"{now - self.t_start:.3f},{state},{step['type'] if step else ''},{self.cal['ph'] if self.cal else ''},"
                        f"{int(self.hand_seen)},{int(self.in_gun)},{int(self.held)},{int(self.btn_down)},"
                        f"{self.click.prob if self.click else 0:.3f},{self.cfg['press']:.3f},{rx},{ry},{fx},{fy},{tx},{ty},"
                        f"{self.fps:.1f},{self.cfg['sens']:.3f},{self.cfg['radius']:.1f},{self.speed:.0f},"
                        f"{self.det_ms:.1f},{self.loop_ms:.1f},{hs}\n")
        self.log_rows += 1

    def quit(self):
        if self.closed:
            return
        self.closed = True
        self.running = False
        self.release_click()
        self.driver.target = None
        self.driver.alive = False
        self.keys.alive = False
        self.grab.stop()
        self.cap.release()
        self.accel.restore()
        if self.cal:
            self.cfg = self.cal["backup"]
        self.save()
        if self.logf:
            self.logf.close()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        self.hand.close()
        try:
            self.root.destroy()
        except tk.TclError:
            pass


# ---------- offline evaluation of every saved dataset session ----------
def load_session(path):
    d = np.load(path, allow_pickle=False)
    meta = json.loads(str(d["meta"]))
    X, y, rid, ts = d["click_X"], d["click_y"], d["click_rec"], d["click_t"]
    recs = {0: [], 1: []}
    for r in sorted(set(rid.tolist())):
        idx = np.where(rid == r)[0]
        recs[int(y[idx[0]])].append([(float(ts[i]), X[i]) for i in idx])
    segs = []
    for g in sorted(set(d["seg_id"].tolist())):
        idx = np.where(d["seg_id"] == g)[0]
        segs.append([(float(d["seg_t"][i]), d["seg_F"][i]) for i in idx])
    src = d["aim_src"].astype(str)
    keep = src == "setup"
    return {"meta": meta, "base": recs[0], "press": recs[1], "neg": list(d["neg_X"]),
            "aim_F": d["aim_F"][keep], "aim_T": d["aim_T"][keep], "aim_w": d["aim_w"][keep], "segs": segs,
            "name": os.path.basename(path)}


def draw_bars(path, title, groups, series, ylabel, ymax=None):
    """Simple grouped bar chart with OpenCV. groups: labels; series: list of (name, values, BGR colour)."""
    W, H = 1200, 620
    img = np.full((H, W, 3), 255, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, title, (24, 40), font, 0.8, (20, 20, 20), 2)
    x0, y0, x1, y1 = 90, 80, W - 30, H - 120
    vals = [v for _, vs, _ in series for v in vs if v is not None and not math.isnan(v)]
    top = ymax or (max(vals) * 1.15 if vals else 1.0) or 1.0
    cv2.line(img, (x0, y1), (x1, y1), (0, 0, 0), 1)
    cv2.line(img, (x0, y0), (x0, y1), (0, 0, 0), 1)
    for k in range(6):
        v = top * k / 5
        y = int(y1 - (y1 - y0) * k / 5)
        cv2.line(img, (x0 - 5, y), (x1, y), (225, 225, 225), 1)
        cv2.putText(img, f"{v:.3g}", (10, y + 5), font, 0.5, (0, 0, 0), 1)
    cv2.putText(img, ylabel, (x0, y0 - 12), font, 0.55, (60, 60, 60), 1)
    gw = (x1 - x0) / max(len(groups), 1)
    bw = gw * 0.8 / max(len(series), 1)
    for gi, g in enumerate(groups):
        for si, (_, vs, col) in enumerate(series):
            v = vs[gi]
            if v is None or math.isnan(v):
                continue
            bx = int(x0 + gi * gw + gw * 0.1 + si * bw)
            by = int(y1 - (y1 - y0) * min(v / top, 1.0))
            cv2.rectangle(img, (bx, by), (int(bx + bw - 4), y1), col, -1)
            cv2.putText(img, f"{v:.3g}", (bx, by - 6), font, 0.45, (0, 0, 0), 1)
        cv2.putText(img, g[:24], (int(x0 + gi * gw + 6), y1 + 24), font, 0.5, (0, 0, 0), 1)
    lx = x0
    for name, _, col in series:
        cv2.rectangle(img, (lx, H - 60), (lx + 22, H - 40), col, -1)
        cv2.putText(img, name, (lx + 30, H - 44), font, 0.55, (0, 0, 0), 1)
        lx += 30 + 12 * len(name) + 40
    cv2.imwrite(path, img)


def run_evaluation():
    files = sorted(glob.glob(os.path.join(DATASET_DIR, "session_*.npz")))
    if not files:
        print("No saved sessions in the 'dataset' folder yet. Finish a setup first.")
        return
    S = []
    for f in files:
        try:
            S.append(load_session(f))
        except Exception as e:
            print("Skipping", f, repr(e))
    out = [f"==== Offline evaluation {datetime.datetime.now():%Y-%m-%d %H:%M:%S} ====",
           f"Sessions: {len(S)}  (folder '{DATASET_DIR}')", ""]
    rows = []
    for s in S:
        m = s["meta"]
        out.append(f"--- {s['name']}   condition: {m.get('condition')}   camera {m.get('camera_fps', 0):.0f} fps "
                   f"({m.get('camera_mode')})")
        row = {"name": m.get("session", s["name"]), "cond": m.get("condition", "?")}
        if s["base"] and s["press"]:
            ev = evaluate_click(s["base"], s["press"], s["neg"], m.get("sustain", 0.1))
            out += click_eval_lines(ev)
            row.update(f1=ev["model"]["f1"], f1_base=ev["baseline"]["f1"], fpm=ev["model"]["false_per_min"],
                       fpm_base=ev["baseline"]["false_per_min"], auc=ev["model"]["auc"])
        if len(s["aim_F"]) >= 8:
            fit = fit_aim(s["aim_F"], s["aim_T"], s["aim_w"])
            if fit:
                out.append("Aim, leave one target out error by map (px): " +
                           ", ".join(f"{k}={v:.0f}" for k, v in fit["all"].items()) + f"   chosen {fit['model']['name']}")
                row.update(aim=fit["score"], aim_tip=fit["all"].get("tip only"))
                if s["segs"]:
                    raw = jitter_p95(fit["model"], s["segs"], 1e6, 0.0)
                    filt = jitter_p95(fit["model"], s["segs"], m["settings"].get("mincut", 0.8), m["settings"].get("beta", 0.006))
                    out.append(f"Hover shake p95 while holding still: unfiltered {raw:.1f} px, One Euro filtered {filt:.1f} px")
                    row.update(jit_raw=raw, jit_filt=filt)
        for T in m.get("tests", []):
            res = T["results"]
            hits = sum(r["hit"] for r in res)
            times = [r["time"] for r in res if r["hit"] and r["time"] is not None]
            em = [r["err"] for r in res if r["mid"] and r["err"] is not None]
            eo = [r["err"] for r in res if not r["mid"] and r["err"] is not None]
            out.append(f"Target test round {T['round']}: hits {hits}/{len(res)}, mean time "
                       f"{np.mean(times) if times else float('nan'):.2f} s, click error middle "
                       f"{np.mean(em) if em else float('nan'):.1f} px, edges {np.mean(eo) if eo else float('nan'):.1f} px")
            row["hit_rate"] = hits / max(len(res), 1)
            row["time"] = float(np.mean(times)) if times else float("nan")
        rows.append(row)
        out.append("")
    # cross session: does a calibration from other sessions still work today?
    if len(S) >= 2:
        out.append("--- Cross session (train on all other sessions, test on this one)")
        for i, s in enumerate(S):
            others = [o for j, o in enumerate(S) if j != i]
            line = f"  {s['name']}:"
            Xn = [f for o in others for f in flat(o["base"])] + [f for o in others for f in o["neg"]]
            Xp = [f for o in others for f in flat(o["press"])]
            if Xn and Xp and s["base"] and s["press"]:
                mdl = train_logreg(Xn + Xp, [0] * len(Xn) + [1] * len(Xp))
                pb = [click_prob(mdl, f) for o in others for f in flat(o["base"])]
                press = float(np.clip(np.percentile(pb, 99.5) + 0.1, 0.45, 0.9))
                r = run_click_test(mdl, s["base"], s["press"], press, s["meta"].get("sustain", 0.1))
                line += f" click F1 {100 * r['f1']:.1f}%, AUC {r['auc']:.3f}, false clicks {r['false_per_min']:.1f}/min;"
            same = [o for o in others if o["meta"].get("screen") == s["meta"].get("screen") and len(o["aim_F"])]
            if same and len(s["aim_F"]):
                F = np.vstack([o["aim_F"] for o in same])
                T = np.vstack([o["aim_T"] for o in same])
                w = np.concatenate([o["aim_w"] for o in same])
                fit = fit_aim(F, T, w)
                if fit:
                    e = np.linalg.norm(aim_predict(fit["model"], s["aim_F"]) - s["aim_T"], axis=1)
                    line += f" aim error {float(np.sqrt(np.mean(e ** 2))):.0f} px with old calibration"
            out.append(line)
        out.append("")
    # by condition
    conds = sorted(set(r["cond"] for r in rows))
    out.append("--- Averages by condition")
    for cnd in conds:
        rs = [r for r in rows if r["cond"] == cnd]
        avg = lambda k: np.nanmean([r[k] for r in rs if r.get(k) is not None]) if any(r.get(k) is not None for r in rs) else float("nan")
        out.append(f"  {cnd}: sessions {len(rs)}, click F1 {100 * avg('f1'):.1f}% (baseline {100 * avg('f1_base'):.1f}%), "
                   f"false clicks {avg('fpm'):.1f}/min (baseline {avg('fpm_base'):.1f}), aim error {avg('aim'):.0f} px "
                   f"(tip only {avg('aim_tip'):.0f}), target hit rate {100 * avg('hit_rate'):.0f}%")
    text = "\n".join(out) + "\n"
    open(log_path("evaluation_report.txt"), "w", encoding="utf-8").write(text)
    print(text)
    names = [r["name"][-6:] + " " + r["cond"][:16] for r in rows]
    g = lambda k: [r.get(k) if r.get(k) is not None else float("nan") for r in rows]
    draw_bars(log_path("eval_click_f1.png"), "Click detection F1 on the test split (higher is better)", names,
              [("trained detector", [100 * v for v in g("f1")], (40, 140, 240)),
               ("baseline distance rule", [100 * v for v in g("f1_base")], (170, 170, 170))], "F1 percent", 100)
    draw_bars(log_path("eval_false_clicks.png"), "False clicks per minute in the default pose (lower is better)", names,
              [("trained detector", g("fpm"), (40, 140, 240)), ("baseline distance rule", g("fpm_base"), (170, 170, 170))],
              "false clicks per minute")
    draw_bars(log_path("eval_aim_error.png"), "Aim error on unseen targets, leave one out (lower is better)", names,
              [("chosen map", g("aim"), (60, 170, 60)), ("fingertip position only", g("aim_tip"), (170, 170, 170))], "pixels")
    draw_bars(log_path("eval_shake.png"), "Cursor shake while holding still, p95 (lower is better)", names,
              [("no filter", g("jit_raw"), (170, 170, 170)), ("One Euro filter", g("jit_filt"), (200, 120, 30))], "pixels")
    print("Saved troubleshooting/evaluation_report.txt and eval_*.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None, help="camera index (0 is usually the built in camera)")
    ap.add_argument("--setup", action="store_true", help="run the full setup again")
    ap.add_argument("--no-log", action="store_true", help="do not write troubleshooting/diagnostics.csv")
    ap.add_argument("--no-preview", action="store_true", help="hide the camera window outside setup")
    ap.add_argument("--condition", default="normal", help='label saved with the dataset session, e.g. "dim light"')
    ap.add_argument("--evaluate", action="store_true", help="evaluate all saved dataset sessions and exit")
    a = ap.parse_args()
    if a.evaluate:
        run_evaluation()
    else:
        App(a.camera, not a.no_log, not a.no_preview, a.setup, a.condition).run()
