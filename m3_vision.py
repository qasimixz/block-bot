"""Match-3 (suits & chips) vision: finds the gem grid and reads each gem's colour.

Gems: red heart, orange square, yellow diamond, green club, blue spade, purple chip.
The grid is found from the gems themselves (saturated blobs in the middle of the
screen), so it doesn't depend on the exact phone size.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

FW, FH = 587, 1265          # same frame size as the Block Party bot (bp_vision)

COLORS = ["red", "orange", "yellow", "green", "blue", "purple"]
UNKNOWN = -1
# OpenCV hue (0..179) ranges for each gem
_HUE = [("red", 0, 7), ("orange", 8, 19), ("yellow", 20, 35), ("green", 36, 85),
        ("blue", 86, 120), ("purple", 121, 165), ("red", 166, 180)]
_BGR = {"red": (60, 60, 230), "orange": (30, 140, 250), "yellow": (40, 210, 250),
        "green": (60, 190, 60), "blue": (230, 170, 40), "purple": (200, 60, 150)}


@dataclass
class Grid:
    x0: float          # centre of column 0
    y0: float          # centre of row 0
    pitch: float       # distance between cell centres
    rows: int
    cols: int

    def center(self, r: int, c: int) -> tuple:
        return self.x0 + c * self.pitch, self.y0 + r * self.pitch


NORMAL, SPECIAL = 0, 1             # SPECIAL = rocket (4 in a row) or bomb (L / T shape)


@dataclass
class State:
    board: Optional[np.ndarray]          # rows x cols of colour index (or UNKNOWN), None if no board
    grid: Optional[Grid] = None
    goal: Optional[int] = None           # colour the level wants collected, if seen
    unsure: int = 0                      # cells that couldn't be read (mid-animation)
    special: Optional[np.ndarray] = None  # rows x cols: NORMAL / SPECIAL
    magnet_ready: bool = False           # the magnet card is charged (lit, no "x/6" counter)
    charge: Optional[int] = None         # colour that charges the magnet
    extra: dict = field(default_factory=dict)


def normalize(img: np.ndarray) -> np.ndarray:
    if img.shape[1] != FW or img.shape[0] != FH:
        img = cv2.resize(img, (FW, FH), interpolation=cv2.INTER_AREA)
    return img


def _hue_name(h: float) -> Optional[str]:
    for name, a, b in _HUE:
        if a <= h <= b:
            return name
    return None


def _gem_mask(hsv: np.ndarray) -> np.ndarray:
    return ((hsv[..., 1] > 110) & (hsv[..., 2] > 120)).astype(np.uint8)


def _cluster(vals: list, tol: float) -> list:
    vals = sorted(vals)
    groups: list = []
    for v in vals:
        if groups and v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [float(np.median(g)) for g in groups if len(g) >= 2]


_grid_cache: Optional[Grid] = None


def find_grid(img: np.ndarray) -> Optional[Grid]:
    """Gem blobs -> evenly spaced rows and columns."""
    h, w = img.shape[:2]
    y_lo, y_hi = int(0.30 * h), int(0.82 * h)
    hsv = cv2.cvtColor(img[y_lo:y_hi], cv2.COLOR_BGR2HSV)
    m = cv2.morphologyEx(_gem_mask(hsv), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stt, cen = cv2.connectedComponentsWithStats(m)
    blobs = []
    for i in range(1, n):
        x, y, bw, bh, a = stt[i]
        if 0.07 * w < bw < 0.2 * w and 0.07 * w < bh < 0.2 * w and a > 0.35 * bw * bh:
            blobs.append((cen[i][0], cen[i][1] + y_lo, bw))
    if len(blobs) < 12:
        return None
    size = float(np.median([b[2] for b in blobs]))
    xs = _cluster([b[0] for b in blobs], 0.3 * size)
    ys = _cluster([b[1] for b in blobs], 0.3 * size)
    if len(xs) < 5 or len(ys) < 5:
        return None
    pitch = float(np.median(np.diff(xs)))
    pitch_y = float(np.median(np.diff(ys)))
    if abs(pitch - pitch_y) > 0.15 * pitch:
        pitch = (pitch + pitch_y) / 2
    cols = int(round((xs[-1] - xs[0]) / pitch)) + 1
    rows = int(round((ys[-1] - ys[0]) / pitch)) + 1
    if not (5 <= cols <= 10 and 5 <= rows <= 10):
        return None
    return Grid(xs[0], ys[0], pitch, rows, cols)


def read_cell(hsv: np.ndarray, cx: float, cy: float, r: float) -> int:
    """Colour of the gem centred at (cx, cy): median hue of its saturated pixels."""
    y0, y1 = int(cy - r), int(cy + r)
    x0, x1 = int(cx - r), int(cx + r)
    patch = hsv[max(0, y0):y1, max(0, x0):x1]
    if patch.size == 0:
        return UNKNOWN
    m = _gem_mask(patch).astype(bool)
    if m.mean() < 0.25:
        return UNKNOWN                      # empty / falling / special gem
    hues = patch[..., 0][m].astype(np.int32)
    # red wraps around 0/180: fold the top end down so the median works
    hues = np.where(hues > 165, hues - 180, hues)
    h = float(np.median(hues))
    if h < 0:
        h += 180
    # a mixed-colour patch (special gem, two gems mid-swap) has a wide hue spread
    if np.percentile(hues, 80) - np.percentile(hues, 20) > 18:
        return UNKNOWN
    name = _hue_name(h)
    return COLORS.index(name) if name else UNKNOWN


def read_goal(img: np.ndarray) -> Optional[int]:
    """The Goal box (top right) shows one gem: its colour."""
    h, w = img.shape[:2]
    band = img[int(0.115 * h):int(0.165 * h), int(0.80 * w):int(0.95 * w)]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    m = _gem_mask(hsv).astype(bool)
    if m.mean() < 0.08:
        return None
    hues = hsv[..., 0][m].astype(np.int32)
    hues = np.where(hues > 165, hues - 180, hues)
    h0 = float(np.median(hues)) % 180
    name = _hue_name(h0)
    return COLORS.index(name) if name else None


MAGNET_XY = (0.5, 0.84)                 # magnet card centre, as a fraction of the frame


def magnet_ready(img: np.ndarray) -> bool:
    """Charging, the card is small with a dark "x/6" bar at its foot; charged, the card
    is lit and its cream face covers that spot."""
    h, w = img.shape[:2]
    p = cv2.cvtColor(img[int(0.865 * h):int(0.88 * h), int(0.43 * w):int(0.57 * w)], cv2.COLOR_BGR2HSV)
    return bool(((p[..., 1] < 70) & (p[..., 2] > 200)).mean() > 0.5)


def read_charge(img: np.ndarray) -> Optional[int]:
    """Colour of the little gem icon beside the magnet's "x/6" counter (what charges it)."""
    h, w = img.shape[:2]
    p = cv2.cvtColor(img[int(0.86 * h):int(0.885 * h), int(0.43 * w):int(0.475 * w)], cv2.COLOR_BGR2HSV)
    m = _gem_mask(p).astype(bool)
    if m.mean() < 0.1:
        return None
    hues = p[..., 0][m].astype(np.int32)
    hues = np.where(hues > 165, hues - 180, hues)
    name = _hue_name(float(np.median(hues)) % 180)
    return COLORS.index(name) if name else None


def _cell_mask(hsv: np.ndarray, g: Grid, r: int, c: int) -> np.ndarray:
    cx, cy = g.center(r, c)
    h = int(0.42 * g.pitch)
    p = hsv[int(cy - h):int(cy - h) + 2 * h, int(cx - h):int(cx - h) + 2 * h]
    return _gem_mask(p).astype(bool)


def read_specials(hsv: np.ndarray, g: Grid, board: np.ndarray) -> np.ndarray:
    """Rockets and bombs carry their gem's colour but not its shape: compare each
    cell's outline with the usual outline of that colour on this board."""
    masks = {(r, c): _cell_mask(hsv, g, r, c) for r in range(g.rows) for c in range(g.cols)}
    spec = np.zeros(board.shape, np.int8)
    for col in set(board.flatten().tolist()) - {UNKNOWN}:
        cells = [rc for rc in masks if board[rc] == col]
        if len(cells) < 3:
            continue
        tmpl = np.median(np.stack([masks[rc] for rc in cells]).astype(np.float32), 0) > 0.5
        for rc in cells:
            m = masks[rc]
            iou = (m & tmpl).sum() / max(1, (m | tmpl).sum())
            if iou > 0.8:
                continue
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            # measured: normal gems are 0.86-1.02 tall per wide, rockets and bombs 1.14-1.29
            # (rockets and bombs look too alike to tell apart reliably: both are "special")
            if (np.ptp(ys) + 1) / (np.ptp(xs) + 1) > 1.07:
                spec[rc] = SPECIAL
    return spec


def analyse(img: np.ndarray) -> State:
    global _grid_cache
    img = normalize(img)
    g = find_grid(img)
    if g is None:
        # mid-cascade some gems are missing: keep the last good grid if it still mostly reads
        g = _grid_cache
        if g is None:
            return State(None)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    board = np.full((g.rows, g.cols), UNKNOWN, np.int8)
    for r in range(g.rows):
        for c in range(g.cols):
            cx, cy = g.center(r, c)
            board[r, c] = read_cell(hsv, cx, cy, 0.28 * g.pitch)
    unsure = int((board == UNKNOWN).sum())
    if unsure > 0.5 * board.size:
        return State(None)
    _grid_cache = g
    ready = magnet_ready(img)
    return State(board, g, read_goal(img), unsure, read_specials(hsv, g, board), ready,
                 None if ready else read_charge(img))


def looks_like_game(img: np.ndarray) -> bool:
    return analyse(img).board is not None


def draw(img: np.ndarray, st: State, plan=None) -> np.ndarray:
    out = normalize(img).copy()
    if st is None or st.board is None:
        return out
    g = st.grid
    rad = int(0.18 * g.pitch)
    for r in range(g.rows):
        for c in range(g.cols):
            cx, cy = map(int, g.center(r, c))
            v = int(st.board[r, c])
            if v == UNKNOWN:
                cv2.drawMarker(out, (cx, cy), (255, 255, 255), cv2.MARKER_TILTED_CROSS, rad * 2, 2)
            else:
                cv2.circle(out, (cx, cy), rad, _BGR[COLORS[v]], -1)
                cv2.circle(out, (cx, cy), rad, (0, 0, 0), 1)
                s = int(st.special[r, c]) if st.special is not None else NORMAL
                if s:
                    cv2.putText(out, "*", (cx - 7, cy + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                (255, 255, 255), 2)
    if st.magnet_ready:
        h, w = out.shape[:2]
        cv2.putText(out, "MAGNET READY", (int(0.32 * w), int(0.95 * h)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 255), 2)
    if plan is not None:
        (r0, c0), (r1, c1) = plan
        a = tuple(map(int, g.center(r0, c0)))
        b = tuple(map(int, g.center(r1, c1)))
        cv2.arrowedLine(out, a, b, (255, 255, 255), 4, tipLength=0.4)
    return out
