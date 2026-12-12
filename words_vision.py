"""Reads the 5x5 letter board of the word game (Blitz word game: swipe letters that touch).

Finds the 25 cream tiles by colour (no fixed coordinates, so it works on the phone
stream and on screen recordings alike), then reads each tile's letter and its
little point number by comparing them with templates in words/templates.npz
(built by words_templates.py from screen recordings).

A joker tile shows "*" and can stand for any letter.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATES = os.path.join(HERE, "words", "templates.npz")
N = 5
GW, GH = 40, 40                 # normalised glyph size

# Scrabble values (matches the numbers on the tiles seen so far)
VALUES = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
                  [1, 3, 3, 2, 1, 4, 2, 4, 1, 8, 5, 1, 3, 1, 1, 3, 10, 1, 1, 1, 1, 4, 4, 8, 4, 10]))
VALUES["*"] = 0


@dataclass
class Board:
    letters: list                       # 5 strings of 5 letters ("*" = joker, "?" = unreadable)
    centers: np.ndarray                 # (5, 5, 2) tile centres, x/y pixels of the image read
    pitch: float                        # px between tile centres
    conf: np.ndarray = field(default=None)  # (5, 5) match score 0..1 (1 = perfect)
    digits: list = field(default=None)  # point numbers read off the tiles (0 = none seen)
    boxes: np.ndarray = field(default=None, repr=False)   # (5, 5) tile face boxes (x, y, w, h) or None

    @property
    def key(self) -> str:
        return "/".join(self.letters)

    def cell(self, r: int, c: int) -> str:
        return self.letters[r][c]

    @property
    def shuffle_btn(self) -> tuple:
        """Bottom-left power-up (shuffle), measured from a recording: 1.71 tile
        pitches below the last row's centre, 0.82 pitches left of the middle."""
        cx, cy = self.centers[N - 1, N // 2]
        return cx - 0.82 * self.pitch, cy + 1.71 * self.pitch

    @property
    def joker_btn(self) -> tuple:
        cx, cy = self.centers[N - 1, N // 2]
        return cx + 0.82 * self.pitch, cy + 1.71 * self.pitch


# ---------------------------------------------------------------------------
def tile_mask(img: np.ndarray) -> np.ndarray:
    """Cream tile faces: bright and nearly grey (letters are dark navy)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return ((hsv[..., 2] > 200) & (hsv[..., 1] < 60)).astype(np.uint8)


def find_tiles(img: np.ndarray, need: int = N * N):
    """Tile face boxes (x, y, w, h) on a 5x5 grid. Returns (grid, pitch) where grid
    is a 5x5 array of boxes (None where no cream tile is seen: a highlighted tile
    while a word is being swiped), or (None, 0) if no board is on screen.
    `need`: how many cream tiles must be seen."""
    W = img.shape[1]
    lo, hi = 0.13 * W, 0.20 * W           # tile face ~97 px on a 590-wide screen
    n, lab, stats, cent = cv2.connectedComponentsWithStats(tile_mask(img))
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if lo < w < hi and lo * 0.85 < h < hi and a > 0.45 * w * h:
            boxes.append((x, y, w, h))
    if len(boxes) < need:
        return None, 0.0
    xs = np.array([b[0] + b[2] / 2 for b in boxes])
    ys = np.array([b[1] + b[3] / 2 for b in boxes])
    pitch = float(np.median([b[2] for b in boxes])) * 1.15     # face 97 px, pitch ~111.6
    # cluster into columns / rows
    def groups(v):
        """Centres of the rows (or columns): values closer than half a pitch go together."""
        order = np.sort(v)
        cent = []
        cur = [order[0]]
        for a in order[1:]:
            if a - cur[-1] > pitch * 0.5:
                cent.append(float(np.mean(cur)))
                cur = [a]
            else:
                cur.append(a)
        cent.append(float(np.mean(cur)))
        return cent
    # rows first: other cream things on screen (the joker button's tile icon) sit
    # alone in their row, so keep the 5 rows that hold the most tiles
    cy = groups(ys)
    if len(cy) > N:
        counts = [int(np.sum(np.abs(ys - v) < pitch * 0.5)) for v in cy]
        keep = sorted(np.argsort(counts)[-N:])
        cy = [cy[i] for i in keep]
        inrow = np.array([min(abs(y - v) for v in cy) < pitch * 0.5 for y in ys])
        boxes = [b for b, k in zip(boxes, inrow) if k]
        xs, ys = xs[inrow], ys[inrow]
        if len(boxes) < need:
            return None, 0.0
    cx = groups(xs)
    if len(cx) != N or len(cy) != N:
        return None, 0.0
    step_x = np.diff(cx)
    step_y = np.diff(cy)
    if step_x.max() > step_x.min() * 1.15 or step_y.max() > step_y.min() * 1.15:
        return None, 0.0
    pitch = float((np.mean(step_x) + np.mean(step_y)) / 2)
    grid = np.empty((N, N), dtype=object)
    for b, x, y in zip(boxes, xs, ys):
        c = int(np.argmin([abs(x - v) for v in cx]))
        r = int(np.argmin([abs(y - v) for v in cy]))
        if abs(x - cx[c]) < pitch * 0.25 and abs(y - cy[r]) < pitch * 0.25:
            grid[r, c] = b
    return grid, pitch


def _norm_glyph(bw: np.ndarray, gw: int = GW, gh: int = GH) -> Optional[np.ndarray]:
    """Binary glyph -> fixed size, scaled by its height (keeps I narrow and W wide)."""
    ys, xs = np.nonzero(bw)
    if len(xs) < 8:
        return None
    g = bw[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = g.shape
    s = (gh - 4) / h
    nw = max(1, min(gw - 2, int(round(w * s))))
    g = cv2.resize(g, (nw, gh - 4), interpolation=cv2.INTER_AREA)
    out = np.zeros((gh, gw), np.float32)
    x0 = (gw - nw) // 2
    out[2:gh - 2, x0:x0 + nw] = g
    return out


def glyphs(img: np.ndarray, box) -> tuple:
    """(letter glyph, digit glyph) of one tile face, normalised; either may be None."""
    x, y, w, h = box
    face = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    dark = (face < 150).astype(np.uint8)
    # the point number sits in the top-right corner
    dx0, dy1 = int(w * 0.76), int(h * 0.30)
    digit = dark[:dy1, dx0:].copy()
    # on the phone the tile's shaded corner leaves specks at the region's edge; they
    # stretched the number's box (an 8 then looked like a 5): keep the number's blobs only
    n, lab, st, _ = cv2.connectedComponentsWithStats(digit)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        clean = np.zeros_like(digit)
        dh, dw = digit.shape
        for i in range(1, n):
            x0, y0, ww, hh, a = st[i]
            edge = y0 == 0 or x0 + ww >= dw
            if a >= 0.3 * big and not (edge and a < 0.6 * big):
                clean[lab == i] = 1
        digit = clean
    letter = dark.copy()
    letter[:dy1, dx0:] = 0
    letter[:, :int(w * 0.10)] = 0
    letter[:, int(w * 0.92):] = 0
    letter[:int(h * 0.12), :] = 0
    letter[int(h * 0.95):, :] = 0
    # keep the biggest dark blobs only (drops specks and edge shading)
    n, lab, st, _ = cv2.connectedComponentsWithStats(letter)
    keep = np.zeros_like(letter)
    if n > 1:
        big = st[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            if st[i, cv2.CC_STAT_AREA] >= max(15, 0.15 * big):
                keep[lab == i] = 1
    return _norm_glyph(keep), _norm_glyph(digit, 24, 24)


# ---------------------------------------------------------------------------
_T = None


def templates() -> dict:
    global _T
    if _T is None:
        d = np.load(TEMPLATES)
        _T = {"letters": list(d["letters"]), "L": d["L"], "digits": list(d["digits"]), "D": d["D"]}
    return _T


def _match(g: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """Similarity of glyph g to each template (IoU-like, 0..1)."""
    inter = np.minimum(bank, g[None]).sum(axis=(1, 2))
    union = np.maximum(bank, g[None]).sum(axis=(1, 2))
    return inter / np.maximum(union, 1e-6)


def classify(letter_g, digit_g) -> tuple:
    """-> (letter, score 0..1, digit value or 0)."""
    T = templates()
    dig = 0
    if digit_g is not None:
        s = _match(digit_g, T["D"])
        if s.max() > 0.45:
            dig = int(T["digits"][int(s.argmax())])
    if letter_g is None:
        return "?", 0.0, dig
    s = _match(letter_g, T["L"])
    order = np.argsort(-s)
    best = T["letters"][int(order[0])]
    # the point number settles close calls (e.g. a font-made template vs a real one)
    if dig:
        for i in order[:3]:
            cand = T["letters"][int(i)]
            if s[i] > s[order[0]] - 0.06 and VALUES.get(cand) == dig:
                return cand, float(s[i]), dig
        # ...and overrules a clear-looking letter whose value doesn't match it: a letter only
        # known from a font picture (C, M, P...) can look more like a real O than like its
        # own template. The 22:11 game read 7-8 "O"s per board, and every word swiped after
        # the first two was turned down (each one costing points).
        # Only when the letter itself is unclear: on 2026-12-07 a misread number (8 as 5)
        # turned clear X tiles (0.95 match) into K. Every letter now has real pictures.
        if VALUES.get(best) != dig and s[order[0]] < 0.8:
            for i in order:
                cand = T["letters"][int(i)]
                if VALUES.get(cand) == dig and s[i] > 0.35:
                    return cand, float(s[i]) * 0.9, dig       # (marked a bit less sure)
    return best, float(s[order[0]]), dig


def read_board(img: np.ndarray, need: int = N * N) -> Optional[Board]:
    grid, pitch = find_tiles(img, need)
    if grid is None:
        return None
    letters, conf, digs = [], np.zeros((N, N)), []
    centers = np.zeros((N, N, 2))
    # centres of missing (highlighted) tiles come from their row/column neighbours
    for r in range(N):
        row, drow = "", []
        for c in range(N):
            b = grid[r, c]
            if b is None:
                row += "?"
                drow.append(0)
                continue
            lg, dg = glyphs(img, b)
            ch, s, d = classify(lg, dg)
            if dg is None and ch != "*" and s < 0.75:
                ch = "*"            # every letter tile has a point number; the joker has none (assumed)
            row += ch
            conf[r, c] = s
            drow.append(d)
            centers[r, c] = (b[0] + b[2] / 2, b[1] + b[3] / 2 + 0.05 * pitch)   # face box excludes the shadow
        letters.append(row)
        digs.append(drow)
    for r in range(N):
        for c in range(N):
            if grid[r, c] is None:
                xs = [centers[rr, c, 0] for rr in range(N) if grid[rr, c] is not None]
                ys = [centers[r, cc, 1] for cc in range(N) if grid[r, cc] is not None]
                centers[r, c] = (np.mean(xs) if xs else 0, np.mean(ys) if ys else 0)
    return Board(letters, centers, pitch, conf, digs, grid)


def font_made() -> set:
    """Letters whose template was drawn with a font (not yet seen in the game)."""
    d = np.load(TEMPLATES)
    return set(d["made"]) if "made" in d else set()


def draw(img: np.ndarray, board: Optional[Board], path=None) -> np.ndarray:
    """Overlay for the app: letters read, and the word about to be swiped."""
    out = img.copy()
    if board is None:
        return out
    for r in range(N):
        for c in range(N):
            x, y = board.centers[r, c]
            col = (0, 200, 0) if board.conf is None or board.conf[r, c] > 0.6 else (0, 0, 255)
            cv2.putText(out, board.letters[r][c], (int(x) - 12, int(y) - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
    if path:
        pts = [tuple(int(v) for v in board.centers[r, c]) for r, c in path]
        for a, b in zip(pts, pts[1:]):
            cv2.line(out, a, b, (0, 140, 255), 6)
    return out


if __name__ == "__main__":
    import sys
    for p in sys.argv[1:]:
        b = read_board(cv2.imread(p), need=20)
        if b is None:
            print(p, "no board")
            continue
        print(p)
        for r in range(N):
            print("  ", b.letters[r], " ".join(f"{v:.2f}" for v in b.conf[r]), b.digits[r])
