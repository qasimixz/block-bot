"""Reads a Space Man frame and works out the board.

Every frame is resized to the reference size of the recording (590x1280),
so all positions below are in that coordinate system.

Board model (from the recording):
  * 9 equal columns across the screen.
  * Ceiling: one metal block per column, ending in a yellow/black hazard stripe.
  * Floor: one metal pillar per column, with the astronaut standing on one.
  * The whole ceiling slams down the same distance, so the safest column is
    the one with the most room between ceiling bottom and floor top.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

REF_W, REF_H = 590, 1280
COLS = 9
COL_W = REF_W / COLS

# Vertical search bands (reference pixels)
CEIL_MIN_Y = 318                 # just below the siren bases
CEIL_MAX_Y = 600                 # resting ceiling never hangs lower than ~545
FLOOR_SCAN_START = 1030          # just above the on-screen arrow buttons
FLOOR_MIN_Y = int(0.45 * REF_H)
SIREN_Y = (int(0.17 * REF_H), int(0.26 * REF_H))

# Arrow buttons (centres, reference pixels)
LEFT_BTN = (125, 1098)
RIGHT_BTN = (465, 1098)


@dataclass
class Board:
    ceiling_up: bool = False
    ceil_bottom: list = field(default_factory=lambda: [None] * COLS)
    floor_top: list = field(default_factory=lambda: [None] * COLS)
    room: list = field(default_factory=lambda: [None] * COLS)
    astro_col: int | None = None
    siren_lit: bool = False
    game_over: bool = False

    @property
    def best_col(self) -> int | None:
        if not self.ceiling_up or any(r is None for r in self.room):
            return None
        best = max(self.room)
        # Columns within a few pixels of the best count as equally good;
        # pick the one closest to the astronaut so fewer taps are needed.
        good = [c for c, r in enumerate(self.room) if r >= best - 6]
        if self.astro_col is None:
            return good[0]
        return min(good, key=lambda c: abs(c - self.astro_col))


def _strip(c: int, margin: int = 12) -> tuple[int, int]:
    x0 = int(c * COL_W) + margin
    x1 = int((c + 1) * COL_W) - margin
    return x0, x1


def normalize(frame: np.ndarray) -> np.ndarray:
    if frame.shape[1] != REF_W or frame.shape[0] != REF_H:
        frame = cv2.resize(frame, (REF_W, REF_H), interpolation=cv2.INTER_AREA)
    return frame


def analyse(frame: np.ndarray) -> Board:
    frame = normalize(frame)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # Hazard stripe yellow; the siren's red glow pushes it towards orange.
    yellow = (h >= 11) & (h <= 34) & (s > 130) & (v > 150)
    metal = (s <= 95) & (v > 60) & (v < 215)
    orange = (h >= 5) & (h <= 17) & (s > 120) & (v > 180)
    white = (s < 45) & (v > 215)
    red = ((h <= 7) | (h >= 173)) & (s > 170) & (v > 170)
    green = (h >= 45) & (h <= 85) & (s > 80) & (v > 150)

    b = Board()

    # Game over panel: big green "LEVEL N" text on a dark-green screen in the middle.
    b.game_over = int(green[580:720, 100:490].sum()) > 6000

    # Sirens
    b.siren_lit = int(red[SIREN_Y[0]:SIREN_Y[1]].sum()) > 250

    # Ceiling bottom per column = lowest hazard-stripe row in the band.
    for c in range(COLS):
        x0, x1 = _strip(c)
        frac = yellow[CEIL_MIN_Y:CEIL_MAX_Y, x0:x1].mean(axis=1)
        rows = np.nonzero(frac > 0.2)[0]
        if rows.size:
            b.ceil_bottom[c] = int(CEIL_MIN_Y + rows.max())
    b.ceiling_up = sum(cb is not None for cb in b.ceil_bottom) >= 8

    # Floor top per column = climb up through solid pillar metal.
    for c in range(COLS):
        x0, x1 = _strip(c)
        frac = metal[:, x0:x1].mean(axis=1)
        y = FLOOR_SCAN_START
        top = y
        miss = 0
        while y > FLOOR_MIN_Y:
            if frac[y] >= 0.75:
                top = y
                miss = 0
            else:
                miss += 1
                if miss > 4:
                    break
            y -= 1
        b.floor_top[c] = top

    # Astronaut: orange belt + white suit just above a pillar top.
    scores = []
    for c in range(COLS):
        x0, x1 = _strip(c, margin=4)
        ft = b.floor_top[c]
        y0, y1 = max(0, ft - 110), max(1, ft - 2)
        o = int(orange[y0:y1, x0:x1].sum())
        w = int(white[y0:y1, x0:x1].sum())
        scores.append((o * 10 + w, o, w))
    # Clouds behind the floor are white too, so the orange belt decides.
    best = max(range(COLS), key=lambda c: (scores[c][1], scores[c][2]))
    if scores[best][1] >= 15 and scores[best][2] >= 120:
        b.astro_col = best

    if b.ceiling_up:
        b.room = [
            (b.floor_top[c] - b.ceil_bottom[c]) if b.ceil_bottom[c] is not None else None
            for c in range(COLS)
        ]
        # A column whose stripe wasn't found counts as no room.
        b.room = [r if r is not None else -1 for r in b.room]
    return b


def draw(frame: np.ndarray, b: Board) -> np.ndarray:
    out = normalize(frame).copy()
    for c in range(COLS):
        x0, x1 = _strip(c, margin=4)
        if b.ceil_bottom[c] is not None:
            cv2.line(out, (x0, b.ceil_bottom[c]), (x1, b.ceil_bottom[c]), (0, 0, 255), 3)
        if b.floor_top[c] is not None:
            cv2.line(out, (x0, b.floor_top[c]), (x1, b.floor_top[c]), (0, 255, 0), 3)
        if b.ceiling_up and b.room[c] is not None:
            cv2.putText(out, str(b.room[c]), (x0, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    bc = b.best_col
    if bc is not None:
        x0, x1 = _strip(bc, margin=2)
        cv2.rectangle(out, (x0, 560), (x1, 1020), (0, 255, 255), 2)
    if b.astro_col is not None:
        x0, x1 = _strip(b.astro_col, margin=2)
        cv2.rectangle(out, (x0, b.floor_top[b.astro_col] - 110), (x1, b.floor_top[b.astro_col]), (255, 0, 255), 2)
    status = f"up={b.ceiling_up} siren={b.siren_lit} astro={b.astro_col} best={bc} over={b.game_over}"
    cv2.putText(out, status, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out

