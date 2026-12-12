"""Reads an 8x8 block-puzzle frame (Triumph Block Party, Block Blast and look-alikes):
the board and the pieces waiting in the tray.

The board's position isn't hard-coded: Triumph's layout is recognised directly,
any other game's board is found by flood-filling its empty grid (see
find_layout). The result is kept in `L` (the current layout) and re-checked
cheaply on every frame.

All coordinates are pixels in the 587x1265 frame phone.Phone.frame() returns.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

FW, FH = 587, 1265


@dataclass
class Layout:
    name: str
    bx0: float
    by0: float
    bx1: float
    by1: float
    tray: tuple                     # (y0, y1, x0, x1)
    empty: Optional[tuple] = None   # mean BGR of an empty cell (None = Triumph's bright-block rule)
    rim: Optional[np.ndarray] = None
    mini: Optional[float] = None    # tray cell size, learned from the pieces
    drag: Optional[dict] = None     # finger->piece mapping (see player.finger_for)
    n: int = 8                      # board size (cells per side)
    slots: Optional[tuple] = None   # x ranges of the tray boxes, when the game draws boxes
    bright: Optional[int] = None    # filled cell = B+G+R above this (theme-proof rule)
    board_bright: Optional[int] = None  # board-only cutoff when the tray needs a higher one
    tray_diff: Optional[int] = None     # tray piece = differs from the tray background by this much
    empties: Optional[tuple] = None     # checkered board: BGR of each empty-cell shade

    @property
    def cw(self):
        return (self.bx1 - self.bx0) / self.n

    @property
    def ch(self):
        return (self.by1 - self.by0) / self.n

    @property
    def key(self):
        # rounded, so a board measured a few px differently is still the same game
        return f"{self.name}_{round(self.bx1 - self.bx0, -1):.0f}_{round(self.by0, -1):.0f}"


TRIUMPH = Layout("triumph", 36, 313, 551, 830, (878, 1042, 40, 547), mini=28.0,
                 drag={"k": 1.0, "c": 0.000491, "lift_x": 0.0, "lift_y": -119.9})
# 10x10 game with the tray in three boxes and a 3:00 timer (theme colours change
# from game to game, so it is recognised by shape, not colour)
GRID10 = Layout("grid10", 18, 282, 567, 831, (871, 1009, 95, 490), n=10, mini=21.4,
                slots=((95, 210), (235, 349), (377, 490)), bright=420,
                # measured: the held piece moves 1.4x the finger ("Drag speed" on) and sits
                # 154 px above its tray spot; the drop snaps to the cell under each block's centre
                drag={"k": 1.4, "c": 0.0, "lift_x": 0.0, "lift_y": -154.4})
# 8x8 game with a "Streak Bar" on a blue background (seen on the second PC): measured
# from a screenshot only, so its drag model is learned by sight in the first moves
BLUE8 = Layout("blue8", 24, 362, 562, 900, (990, 1150, 20, 567), n=8, mini=32.5, bright=350,
               # board: empty cells ~175, green blocks ~345, so 350 missed green
               board_bright=260,
               # tray: red pieces (~290) are darker than the blue background's glow,
               # so pieces are found by colour difference from the background
               tray_diff=90,
               # learned on this game earlier (dragmaps "auto_550_360"); still checked by sight
               # measured on the iPhone at a 0.3 s swipe (fast swipes land inconsistently: up to 42 px off)
               drag={"k": 1.497, "c": 0.0, "lift_x": 6.3, "lift_y": -194.7})
# Block Blast-style 8x8 on a near-black background (3 gold streak dots above the
# board, tray in a box below). Measured from a screen recording. Its drag model
# isn't measured yet, so the bot steers the first pieces in by sight and learns it.
DARK8 = Layout("dark8", 33, 312, 554, 831, (900, 1040, 25, 562), n=8, mini=25.2, bright=160,
               # measured on the iPhone (finger move -> held piece's centre move, px from the
               # grab point). Not a simple curve: 1.4x at first, 1:1 once the piece is high up.
               # (measured with a 1-row piece; the game holds pieces by their bottom edge)
               drag={"k": 1.0, "c": 0.0, "lift_x": -11.0, "lift_y": -95.0, "bottom": True,
                     # sideways it's the same both ways: +100 -> +141, -100 -> -141
                     "tx": [(0, 0.0), (-25, -35.5), (-100, -141.0), (-250, -346.5)],
                     "ty": [(0, -95.0), (-10, -109.0), (-100, -235.0), (-190, -362.0), (-200, -376.0),
                            (-275, -463.5), (-300, -489.0), (-400, -588.0), (-500, -688.5),
                            (-600, -788.5), (-700, -888.5)]})
# purple 6x6 game with a checkered board (two purple shades), a bright purple frame on a
# light background, and the tray on a pinkish strip below. Measured from one screenshot
# (12-07); its drag model is learned by sight. Magenta blocks are as dark as the empty
# cells, so a cell is filled when its colour is far from BOTH empty shades.
# (tray band runs to the screen edges: wide pieces in the outer slots stick out past the
# panel - a 3-wide L at x 27-186 was read as a 1x2 and dropped where it couldn't fit)
PURPLE6 = Layout("purple6", 54, 330, 530, 806, (920, 1094, 12, 575), n=6, mini=52.0,
                 tray_diff=70, empties=((144, 68, 74), (120, 47, 53)),
                 # measured on the iPhone 12-08 (0.3 s swipes, a 2x2 piece): picked up, the piece's
                 # centre jumps 169 px above the finger, then moves 1.3x the finger sideways and
                 # 1.2x up (checked at finger moves of -20..-400 up and +-100/200 sideways). The
                 # self-learned aim had come out at 0.55x and put pieces off the board.
                 drag={"k": 1.0, "c": 0.0, "lift_x": 0.0, "lift_y": -169.0,
                       "tx": [(0, 0.0), (-100, -130.0), (-200, -261.5)],
                       "ty": [(0, -169.0), (-100, -289.5), (-400, -651.0)]})
# dark-purple "space" 6x6 game (12-09): near-black purple cells with lit grid lines inside a
# bright purple frame, starry background, tray in a dark box below, 1:00 timer. Measured
# from one screenshot; cells are 87 px. Its drag isn't measured yet (learned by sight).
SPACE6 = Layout("space6", 32, 309, 554, 828, (880, 1022, 45, 540), n=6, mini=46.0,
                tray_diff=90, empties=((92, 0, 42),),
                # measured on the iPhone 12-09 (2x2 L piece): the held piece's centre sits 127 px
                # above the finger and follows it 1:1 both ways (finger up 200..450 -> piece up
                # 327..574; sideways +100/+200 -> +100/+200)
                drag={"k": 1.0, "c": 0.0, "lift_x": 0.0, "lift_y": -127.0})
# Legends' other game (12-09): light-blue 8x8, dark navy cells with lit grid lines, 3 streak
# dots above, tray in a box below, 3:00 timer. Tray pieces are drawn at different sizes (a
# 4-long piece is squeezed to fit), so cells are counted by the dark lines between them.
# Its drag is measured by the bot itself on the first middle-tray piece.
SKY8 = Layout("sky8", 33, 310, 553, 827, (872, 1030, 20, 567), n=8, mini=None,
              tray_diff=90, empties=((76, 26, 8),))
# Legends "Thrillz" 8x8 (12-09): like sky8 but lower on the screen (board under a 5-part
# streak bar), 62.5 px cells, smaller tray pieces (~31 px). Measured from a screenshot; its
# drag is measured by the bot itself, like sky8.
# Its tray cells are always ~30.7 px (84 pieces measured 12-11, never squeezed like sky8's):
# sky8's per-piece size guess read a 5-long bar as 2 long and stalled a game (12-11 18:24).
THRILLZ = Layout("thrillz", 42.5, 387.5, 542.5, 887.5, (962, 1142, 34, 553), n=8, mini=30.7,
                 tray_diff=90, empties=((67, 24, 15),))
MEASURE = ("sky8", "thrillz")       # games whose drag the bot measures itself (player._calibrate)
SKYLIKE = ("sky8", "thrillz")       # pieces drawn at their own sizes: measured piece by piece


class _Fixed(tuple):
    """Layouts with a measured drag model. A MEASURE game counts once the bot has measured
    its aim table (it is then trusted the same way)."""
    def __contains__(self, name):
        if tuple.__contains__(self, name):
            return True
        return name in MEASURE and L.name == name and bool(L.drag) and "ty" in L.drag


FIXED = _Fixed(("triumph", "grid10", "blue8", "dark8", "purple6", "space6"))  # layouts with a measured drag model: aim once, no checking
L: Layout = TRIUMPH                 # current layout
KNOWN: list = []                    # boards found this session (other than Triumph)
AUTO_SEARCH = False                 # flood-fill search for unknown games (off: it mistook menus for boards)
ONLY = None                         # boards the bot may play (set by the app's game switch); None = any
_last_search = 0.0


@dataclass
class Piece:
    cells: tuple            # ((r, c), ...) normalised so min r = min c = 0
    rows: int
    cols: int
    grab: tuple             # (x, y) pixel to press on to pick it up
    slot: int               # 0, 1, 2 (left to right)


@dataclass
class State:
    board: np.ndarray                     # 8x8 bool, True = filled
    pieces: list = field(default_factory=list)
    in_game: bool = False
    unsure: bool = False
    dots: int = 0                         # lit streak dots (0-3), Triumph only
    rotate: bool = False                  # the game says "Tap to rotate" (pieces can be turned)
    img: Optional[np.ndarray] = field(default=None, repr=False, compare=False)   # Blitz: the frame read


def normalize(img: np.ndarray) -> np.ndarray:
    if img.shape[1] != FW or img.shape[0] != FH:
        img = cv2.resize(img, (FW, FH), interpolation=cv2.INTER_AREA)
    return img


def cell_center(r: int, c: int) -> tuple:
    return L.bx0 + (c + 0.5) * L.cw, L.by0 + (r + 0.5) * L.ch


# ---------------------------------------------------------------------------
# Finding the board
def _grid10_board(img: np.ndarray) -> bool:
    """The 10x10 game: a sharp edge all round the board and around each tray box."""
    t = GRID10
    g = img.astype(np.int32).sum(2)
    x0, y0, x1, y1 = int(t.bx0), int(t.by0), int(t.bx1), int(t.by1)
    xs, ys = slice(x0 + 20, x1 - 20, 9), slice(y0 + 20, y1 - 20, 9)
    edges = [np.abs(g[y0 - 9, xs] - g[y0 + 4, xs]).mean(), np.abs(g[y1 + 9, xs] - g[y1 - 4, xs]).mean(),
             np.abs(g[ys, x0 - 9] - g[ys, x0 + 4]).mean(), np.abs(g[ys, x1 + 9] - g[ys, x1 - 4]).mean()]
    ty = slice(t.tray[0] + 10, t.tray[1] - 10, 6)
    boxes = [np.abs(g[ty, a - 8] - g[ty, a + 6]).mean() for a, _ in t.slots]
    # (the top edge is faint in some themes: the sky there is close to the board colour)
    # (an edge row full of blocks the same colour as the sky behind hides that side's
    # edge - a pale bottom row on a pale sunset - so two strong sides are enough)
    strong = sum(e > 120 for e in edges)
    return strong >= 2 and min(edges) > 40 and min(boxes) > 120 and not game_over(img)


def _blue8_board(img: np.ndarray) -> bool:
    """The blue 8x8 game: dark gaps between all cells, and a lighter frame on both sides."""
    t = BLUE8
    g = img.astype(np.int32).sum(2)
    ys = slice(int(t.by0) + 6, int(t.by1) - 6, 5)
    xs = slice(int(t.bx0) + 6, int(t.bx1) - 6, 5)
    # a gap line is dark where it runs past an empty cell. Between two blocks it lights up,
    # so counting every gap made a busy board (half full or more) look like "no board" and
    # the bot stopped mid-game: only count gap points with an empty cell on at least one side.
    yv = np.arange(int(t.by0) + 6, int(t.by1) - 6, 5)
    xv = np.arange(int(t.bx0) + 6, int(t.bx1) - 6, 5)
    d = int(t.cw * 0.3)
    gap_dark, beside_empty = [], []
    for k in range(1, 8):
        x, y = int(round(t.bx0 + k * t.cw)), int(round(t.by0 + k * t.ch))
        for gap, a, b in ((g[yv, x], g[yv, x - d], g[yv, x + d]), (g[y, xv], g[y - d, xv], g[y + d, xv])):
            gap_dark.append(gap < 200)
            beside_empty.append(np.minimum(a, b) < 260)
    gap_dark, beside_empty = np.concatenate(gap_dark), np.concatenate(beside_empty)
    # (an almost full board has few such points: the frame and Streak Bar checks below decide)
    dark = gap_dark[beside_empty].mean() if beside_empty.sum() >= 100 else 1.0
    left = g[ys, int(t.bx0) - 12].mean()
    right = g[ys, int(t.bx1) + 14].mean()
    inside = np.median(g[ys, xs])
    # the dark "Streak Bar" strip above the board, on the lighter blue background
    below = np.median(g[320:326, 60:520])
    # each part of the bar is either dark (empty) or lit pink (streak), never background-blue,
    # and a half-filled bar is both at once - so judge pixel by pixel, not by the average
    bar_ok = (np.abs(g[298:312, 60:520] - below) > 35).mean() > 0.7
    # gem mode has gem counters where the Streak Bar would be: no bar, so ask for a
    # very clean grid instead (menus and score screens have no grid at all)
    return (dark > 0.6 and left > 260 and right > 260 and inside < 450
            and (bar_ok or dark > 0.7) and below > 260 and not game_over(img))


def _dark8_board(img: np.ndarray) -> bool:
    """The near-black 8x8 game (Outskill): near-black at both screen edges, lit border
    lines on all four sides of the board, the tray box's top and bottom lines, and dark
    strips above the board and between board and tray. (A looser test - dark sides plus
    two lines - took the iPhone home screen, notification list and Instagram for a board;
    this one passed 47 of 48 in-game frames, missing only a "NICE CLEAR" flash, and none
    of ~450 other screens.)"""
    g = img.astype(np.int32).sum(2)
    lo = np.median(g[330:820, 3:12])                 # outside the board, left / right
    ro = np.median(g[330:820, 575:584])
    if lo >= 40 or ro >= 40:
        return False
    # The whole layout can sit a bit higher or lower (the 23:01 game on 12-07 had it 11 px
    # higher than the recording it was measured on, and was never recognised): try the
    # measured height first, then the heights where a top border line actually is.
    col = np.median(g[280:330, 60:530], axis=1)
    lit = [int(y) for y in np.argsort(-col) if col[y] > 110]          # brightest line rows first
    shifts = [0] + [y + 280 - 310 for y in lit if y + 280 - 310 != 0]
    for dy in shifts[:8]:
        if abs(dy) > 25:
            continue
        lb = np.median(g[330 + dy:820 + dy, 30:35].max(1))      # board's left / right border lines
        rb = np.median(g[330 + dy:820 + dy, 551:557].max(1))
        top = max(np.median(g[y, 60:530]) for y in range(309 + dy, 312 + dy))   # board's top line
        tray = max(np.median(g[y, 40:550]) for y in range(886 + dy, 900 + dy))       # tray box top
        tray_b = max(np.median(g[y, 40:550]) for y in range(1038 + dy, 1052 + dy))   # tray box bottom
        gap = np.median(g[845 + dy:880 + dy, 40:550])         # dark strip between board and tray
        above = np.median(g[240 + dy:290 + dy, 60:220])       # dark area above the board
        if (lb > 85 and rb > 80 and top > 110 and tray > 110 and tray_b > 100
                and gap < 70 and above < 70):
            _shift_dark8(dy)
            return True
    return False


_DARK8_BASE = None


def _shift_dark8(dy: int) -> None:
    """Move the Outskill layout (board and tray) to where the board was found."""
    global _DARK8_BASE
    if _DARK8_BASE is None:
        _DARK8_BASE = (DARK8.by0, DARK8.by1, DARK8.tray)
    by0, by1, tray = _DARK8_BASE
    DARK8.by0, DARK8.by1 = by0 + dy, by1 + dy
    DARK8.tray = (tray[0] + dy, tray[1] + dy, tray[2], tray[3])


def _purple6_board(img: np.ndarray) -> bool:
    """The purple 6x6 game: light screen edges, a bright purple frame, then a thin dark
    rim on all four sides of the board."""
    g = img.astype(np.int32).sum(2)
    ys, xs = slice(345, 790), slice(70, 515)
    lo, ro = np.median(g[ys, 3:11]), np.median(g[ys, 576:584])
    if lo < 450 or ro < 450:
        return False
    fl, fr = img[ys, 24:33].reshape(-1, 3), img[ys, 554:563].reshape(-1, 3)
    frame = min(np.median(fl[:, 0]), np.median(fr[:, 0]))      # frame: strongly blue-purple
    frame_r = min(np.median(fl[:, 2]), np.median(fr[:, 2]))
    rims = [np.median(g[ys, 45:51]), np.median(g[ys, 534:540]),
            np.median(g[320:327, xs]), np.median(g[809:816, xs])]
    return frame > 200 and frame_r < 150 and max(rims) < 140 and not game_over(img)


def _space6_board(img: np.ndarray) -> bool:
    """The space 6x6 game: bright purple frame on both sides and along the bottom, a lit
    top edge, a near-black tray box below, and dark empty cells (when there are any)."""
    g = img.astype(np.int32).sum(2)
    ys = slice(330, 800)
    left = np.median(g[ys, 9:21].max(1))
    right = np.median(g[ys, 565:577].max(1))
    bottom = max(np.median(g[y, 60:520]) for y in range(828, 846))
    top = max(np.median(g[y, 60:520]) for y in range(279, 296))
    # (the whole tray box, not one corner: a piece sitting in the left slot covered the corner
    # patch and made the board "disappear" mid-game, 12-09 07:00)
    tray = np.median(g[885:1015, 50:535])
    # the lit grid lines between cells (dark cells either side wherever the board is empty)
    lines = np.median(np.concatenate([g[320:820:4, int(32 + k * 87) - 2:int(32 + k * 87) + 3].max(1)
                                      for k in range(1, 6)]))
    # empty cells are purple-black (B ~92, G 0): a green 8x8 game with a flash over it passed
    # the frame checks once
    cells = img[330:810:6, 50:540:6].reshape(-1, 3).astype(np.int32)
    dark = cells[cells.sum(1) < 220]
    purple = len(dark) > 0.1 * len(cells) and np.median(dark[:, 0] - dark[:, 1]) > 50
    return (left > 380 and right > 380 and bottom > 350 and top > 300 and tray < 130
            and lines > 200 and purple and not game_over(img))


def _sky8_board(img: np.ndarray) -> bool:
    """Legends' light-blue 8x8: light sky at both screen edges, a mid-blue frame, navy empty
    cells (B > G > R) with lit grid lines, and the tray box below."""
    g = img.astype(np.int32).sum(2)
    ys = slice(330, 810)
    out = min(np.median(g[ys, 2:8]), np.median(g[ys, 579:585]))
    frame = min(np.median(g[ys, 15:28]), np.median(g[ys, 558:572]))
    tray = np.median(g[885:1015, 20:565])
    lines = np.median(np.concatenate([g[320:820:4, int(33 + k * 65) - 2:int(33 + k * 65) + 3].max(1)
                                      for k in range(1, 8)]))
    cells = img[320:820:5, 45:545:5].reshape(-1, 3).astype(np.int32)
    dark = cells[cells.sum(1) < 200]
    navy = (len(dark) > 0.1 * len(cells) and np.median(dark[:, 0] - dark[:, 1]) > 25
            and np.median(dark[:, 1] - dark[:, 2]) > 5)
    return (out > 380 and 280 < frame < 420 and 200 < tray < 340 and lines > 180 and navy
            and not game_over(img))


def _thrillz_board(img: np.ndarray) -> bool:
    """Legends' Thrillz 8x8: light sky at both screen edges and just above the board (where
    sky8's board already starts), navy cells with lit grid lines, navy tray box below."""
    g = img.astype(np.int32).sum(2)
    ys = slice(400, 870)
    out = min(np.median(g[ys, 2:8]), np.median(g[ys, 579:585]))
    above = np.median(g[355:372, 60:520])
    gap = np.median(g[900:950, 60:520])               # light strip between board and tray
    tray = np.median(g[970:1135, 40:545])
    lines = np.median(np.concatenate([g[400:880:4, int(42.5 + k * 62.5) - 2:int(42.5 + k * 62.5) + 3].max(1)
                                      for k in range(1, 8)]))
    cells = img[395:880:5, 50:535:5].reshape(-1, 3).astype(np.int32)
    dark = cells[cells.sum(1) < 200]
    navy = (len(dark) > 0.1 * len(cells) and np.median(dark[:, 0] - dark[:, 1]) > 25
            and np.median(dark[:, 1] - dark[:, 2]) > 5)
    return (out > 330 and above > 300 and gap > 330 and 120 < tray < 260 and lines > 135 and navy
            and not game_over(img))


def _triumph_board(img: np.ndarray) -> bool:
    t = TRIUMPH
    g = img.astype(np.int32).sum(2)
    top = g[int(t.by0) - 14, int(t.bx0):int(t.bx1):20].mean()
    bot = g[int(t.by1) + 14, int(t.bx0):int(t.bx1):20].mean()
    gaps = np.median(np.concatenate([g[int(t.by0) + 2:int(t.by1) - 2:6, int(t.bx0 + k * t.cw)] for k in range(1, 8)]))
    return 80 < top < 140 and 45 < bot < 110 and gaps < 160 and not game_over(img)


def _rim(img, lay: Layout) -> np.ndarray:
    """Colours of thin strips just outside the board, to re-check it cheaply."""
    x0, y0, x1, y1 = int(lay.bx0), int(lay.by0), int(lay.bx1), int(lay.by1)
    o = 12
    strips = [img[max(0, y0 - o - 3):y0 - o + 3, x0:x1], img[y1 + o - 3:y1 + o + 3, x0:x1],
              img[y0:y1, max(0, x0 - o - 3):x0 - o + 3], img[y0:y1, x1 + o - 3:x1 + o + 3]]
    return np.array([s.reshape(-1, 3).mean(0) if s.size else (0, 0, 0) for s in strips])


def _flood_board(img: np.ndarray) -> Optional[Layout]:
    """Largest square, uniformly coloured region in the middle of the screen = the
    empty board (grid lines are thin and get blurred away)."""
    h, w = img.shape[:2]
    blur = cv2.GaussianBlur(img, (7, 7), 0)
    for tol in (10, 7, 14):
        lay = _flood_board_tol(img, blur, tol)
        if lay is not None:
            return lay
    return None


def _flood_board_tol(img, blur, tol) -> Optional[Layout]:
    """Fill from many seeds, comparing to the SEED colour (fixed range), so the
    fill can't creep across gradual edges; blocks already on the board just
    leave holes in the region - its bounding box is still the board."""
    h, w = img.shape[:2]
    best = None
    flags = cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | 4 | (255 << 8)
    for sy in np.linspace(0.25, 0.65, 9):
        for sx in np.linspace(0.2, 0.8, 7):
            seed = (int(sx * w), int(sy * h))
            mask = np.zeros((h + 2, w + 2), np.uint8)
            cv2.floodFill(blur, mask, seed, (0, 0, 0), (tol,) * 3, (tol,) * 3, flags)
            region = mask[1:-1, 1:-1]
            ys, xs = np.nonzero(region)
            if len(xs) < 0.12 * w * w:
                continue
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            if not (0.9 < bw / bh < 1.1) or bw < 0.6 * w:
                continue
            if x0 < 4 or x1 > w - 5:          # a board never touches the screen edge (backgrounds do)
                continue
            if best is None or len(xs) > best[0]:
                best = (len(xs), (x0, y0, x1, y1), img[region > 0].reshape(-1, 3).mean(0))
    if best is None:
        return None
    (x0, y0, x1, y1), empty = best[1], best[2]
    bw = x1 - x0
    lay = Layout("auto", float(x0), float(y0), float(x1 + 1), float(y1 + 1),
                 (int(y1 + 0.06 * bw), int(min(FH - 1, y1 + 0.44 * bw)), int(x0), int(x1)),
                 empty=tuple(float(v) for v in empty))
    lay.rim = _rim(img, lay)
    return lay


def find_layout(img: np.ndarray) -> Optional[Layout]:
    """The board on screen, or None. With ONLY set (Outskill mode), any other game's board
    counts as no board: a video of a Blitz game in Chrome got a drag at 19:20 otherwise."""
    global L
    prev = L
    lay = _find_layout(img)
    if lay is not None and ONLY is not None and lay.name not in ONLY:
        L = prev
        return None
    return lay


def _find_layout(img: np.ndarray) -> Optional[Layout]:
    """Keep the current layout while it still fits; otherwise look for a board again
    (at most every 0.7 s - the flood fill is the slow part)."""
    global L, _last_search
    if L.name == "triumph" and _triumph_board(img):
        return L
    if _grid10_board(img):
        L = GRID10
        return L
    # (the space 6x6 board passed Blitz's blue 8x8 check on 12-09 and was played as an 8x8:
    # check the 6x6 boards first - their checks are stricter)
    if _purple6_board(img):
        L = PURPLE6
        return L
    if _space6_board(img):
        L = SPACE6
        return L
    if _sky8_board(img):
        L = SKY8
        return L
    if _thrillz_board(img):
        L = THRILLZ
        return L
    if _blue8_board(img):
        L = BLUE8
        return L
    if _dark8_board(img):
        L = DARK8
        return L
    if L.name == "auto" and L.rim is not None and np.abs(_rim(img, L) - L.rim).max() < 30:
        return L
    if _triumph_board(img):
        L = TRIUMPH
        return L
    if not AUTO_SEARCH:
        return None
    now = time.monotonic()
    if now - _last_search < 0.7:
        return None
    _last_search = now
    lay = _flood_board(img)
    if lay is None:
        return None
    # Same board as one seen before? Blocks along the edge make the filled area a
    # bit smaller, so keep the biggest (most complete) measurement and everything
    # learned for it (tray cell size, drag model).
    for known in KNOWN:
        if abs((lay.bx0 + lay.bx1) - (known.bx0 + known.bx1)) < 30 and abs(lay.by0 - known.by0) < 20 \
                and abs((lay.bx1 - lay.bx0) - (known.bx1 - known.bx0)) < 30:
            if lay.bx1 - lay.bx0 > known.bx1 - known.bx0 + 2:
                known.bx0, known.by0, known.bx1, known.by1 = lay.bx0, lay.by0, lay.bx1, lay.by1
                known.tray, known.empty = lay.tray, lay.empty
            known.rim = _rim(img, known)
            L = known
            return L
    KNOWN.append(lay)
    L = lay
    return L


def looks_like_game(img: np.ndarray) -> bool:
    return find_layout(normalize(img)) is not None


# ---------------------------------------------------------------------------
# Reading the board and the tray
def read_board(img: np.ndarray) -> tuple:
    """Returns (board, unsure). A block fills its whole cell; the particles of a
    line clear only cover part of it, so a half-lit cell means an animation is
    still playing (unsure=True)."""
    if L.empties is not None:
        im = img.astype(np.int32)
        lit = np.min([np.abs(im - np.array(e, np.int32)).sum(2) for e in L.empties], axis=0) > 70
    elif L.bright is not None:
        lit = img.astype(np.int32).sum(2) > (L.board_bright or L.bright)
    elif L.empty is None:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lit = (hsv[..., 2] > 85) | ((hsv[..., 1] > 90) & (hsv[..., 2] > 60))
    else:
        lit = np.abs(img.astype(np.int16) - np.array(L.empty, np.int16)).sum(2) > 60
    b = np.zeros((L.n, L.n), bool)
    unsure = False
    # gem tiles (blue 8x8 gem mode) read 0.82-0.86 lit because of the gem drawn on them:
    # count that as a sure block, or every reading looks mid-animation
    sure = 0.78 if L.name == "blue8" else 0.85
    rr = int(L.cw * 0.34)
    for r in range(L.n):
        for c in range(L.n):
            x, y = cell_center(r, c)
            frac = lit[int(y) - rr:int(y) + rr, int(x) - rr:int(x) + rr].mean()
            b[r, c] = frac > 0.5
            if 0.12 < frac < sure:
                unsure = True
    return b, unsure


def _runs(v: np.ndarray) -> int:
    """Number of filled runs in a 0/1 profile, ignoring 1-px specks."""
    n, prev, length = 0, 0, 0
    for x in v:
        if x:
            length += 1
            if length == 2:
                n += 1
        else:
            length = 0
    return n


def read_tray(img: np.ndarray) -> list:
    y0, y1, x0, x1 = L.tray
    band = img[y0:y1, x0:x1]
    if L.tray_diff is not None:
        bg = np.median(band.reshape(-1, 3), axis=0).astype(np.int32)
        m = (np.abs(band.astype(np.int32) - bg).sum(2) > L.tray_diff).astype(np.uint8)
        m[:6], m[-6:] = 0, 0
    elif L.bright is not None:
        m = (band.astype(np.int32).sum(2) > L.bright).astype(np.uint8)
        if L.slots:
            keep = np.zeros(band.shape[1], bool)    # only inside the boxes
            for a, b in L.slots:
                keep[a - x0 + 6:b - x0 - 6] = True
            m[:, ~keep] = 0
        m[:6], m[-6:] = 0, 0
    elif L.empty is None:
        hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
        m = ((hsv[..., 2] > 110) & (hsv[..., 1] > 70)).astype(np.uint8)
    else:
        bg = np.median(band.reshape(-1, 3), axis=0)
        m = (np.abs(band.astype(np.int16) - bg.astype(np.int16)).sum(2) > 60).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if L.name == "purple6":
        # the tray's backdrop is all blue-purple shades (a lighter strip on top, panel edges),
        # and the band has to cover them: 3-tall pieces reach y 929-1087 and wide ones stick
        # out past the panel. Blocks are the only things with real green or red in them
        # (purple blocks: red ~0.7 of blue; backdrop ~0.4), so judge by colour, not by
        # difference from the backdrop. Then wipe anything thinner than a cell.
        bd = band.astype(np.int32)
        # (pieces that can't fit are drawn dimmed: dark green ~G 110, so the cut-offs stay low)
        m = ((bd[..., 1] > 95) | ((bd[..., 2] > 0.62 * bd[..., 0]) & (bd[..., 2] > 90))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((13, 13), np.uint8))
    if L.name in SKYLIKE:
        # white sparkles burst around a new tray: blocks are strongly coloured, sparkles aren't
        bd = band.astype(np.int32)
        m &= (bd.max(2) - bd.min(2) > 120).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))   # (keeps the lines between cells)
    if L.name == "space6":
        # the tray box's lit edges are thin lines; tray cells are ~46 px
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((11, 11), np.uint8))
    if L.name == "blue8":
        # Blitz: sparkles from a line clear drift over the tray. A speck inside a slot
        # stretched the piece's box, so the piece was read shifted (or a cell too big) and
        # dropped a cell off or not at all - 8 of today's slip screenshots (17:24-22:53),
        # each also breaking the streak. A real tray cell is ~mini^2 px; specks are far smaller.
        n, lab, stt, _ = cv2.connectedComponentsWithStats(m)
        small = [i for i in range(1, n) if stt[i, cv2.CC_STAT_AREA] < 0.3 * (L.mini or 30.0) ** 2]
        if small:
            m[np.isin(lab, small)] = 0
    third = (x1 - x0) / 3
    own = None
    if L.name in ("purple6", "space6") + SKYLIKE:
        # big tray cells: a long piece reaches a few px into the next third, which read as a
        # stray cell there. Give each blob (cells joined up) to the third its middle is in.
        mk = cv2.dilate(m, np.ones((1, 15), np.uint8))
        n, lab, _, cen = cv2.connectedComponentsWithStats(mk)
        own = np.full(n, -1)
        own[1:] = np.clip((cen[1:, 0] // third).astype(int), 0, 2)
        own = own[lab]
    blobs = []
    for slot in range(3):
        sx0, sx1 = int(slot * third), int((slot + 1) * third)
        if L.slots:
            sx0, sx1 = L.slots[slot][0] - x0, L.slots[slot][1] - x0
        sm = m[:, sx0:sx1]
        if own is not None:
            sx0, sx1 = 0, m.shape[1]
            sm = m * (own == slot)
        ys, xs = np.nonzero(sm)
        if len(xs) < 120:
            continue
        bx0, bx1, by0, by1 = xs.min(), xs.max(), ys.min(), ys.max()
        if bx1 - bx0 < 8 or by1 - by0 < 8:
            continue
        crop = sm[by0:by1 + 1, bx0:bx1 + 1]
        blobs.append((slot, sx0, bx0, bx1, by0, by1, crop))
    # tray cell size: from pieces whose cells are visibly separated by gaps
    if L.mini is None:
        est = []
        for *_, crop in blobs:
            nx, ny = _runs(crop.any(0)), _runs(crop.any(1))
            if nx > 1:
                est.append(crop.shape[1] / nx)
            if ny > 1:
                est.append(crop.shape[0] / ny)
        if est:
            L.mini = float(np.median(est))
    mini = L.mini or L.cw * 0.45
    pieces = []
    for slot, sx0, bx0, bx1, by0, by1, crop in blobs:
        cols = max(1, int(round((bx1 - bx0 + 1) / mini)))
        rows = max(1, int(round((by1 - by0 + 1) / mini)))
        if L.name == "sky8":
            # pieces come in different sizes here (42 px cells; long pieces shrunk to 31-35 px,
            # and not by one fixed rule): measure this piece's own cell size. In the picture each
            # cell is lit with a dark line between cells, so along any row (or column) of the
            # piece: cell size = the row's length / its number of lit stretches.
            gy0, gx0 = y0 + by0, x0 + sx0 + bx0
            gray = img[gy0:gy0 + crop.shape[0], gx0:gx0 + crop.shape[1]].astype(np.int32).sum(2)
            est = []
            for gm, cm in ((gray, crop), (gray.T, crop.T)):
                for i in range(2, gm.shape[0] - 2, 3):
                    inside = cm[i] > 0
                    if inside.sum() < 20:
                        continue
                    # cells = stretches of the (colour-only) mask at least 8 px long: the lines
                    # between cells are gaps in it (shading inside a cell made the picture's
                    # own brightness split green cells in two)
                    n_seg, run = 0, 0
                    for v in inside:
                        run = run + 1 if v else 0
                        if run == 8:
                            n_seg += 1
                    # ...but some colours (orange) run together in the mask: also count the
                    # deep dark lines in the picture itself, and keep the larger count
                    lit = inside & (gm[i] > 0.6 * np.median(gm[i][inside]))
                    n2, run = 0, 0
                    for v in lit:
                        run = run + 1 if v else 0
                        if run == 12:
                            n2 += 1
                    n_seg = max(n_seg, n2)
                    # (a row may cover two separate parts of an L: use the stretch it covers;
                    # only rows crossing 2+ cells - one cell alone reads short - and add back
                    # the ~5 px line the stretch leaves out at its far end)
                    if n_seg >= 2:
                        idx = np.nonzero(inside)[0]
                        est.append((idx[-1] - idx[0] + 1 + 5) / n_seg)
            if not est and max(crop.shape) > 60:
                # cells ran together in the mask (seen with orange): count the dark lines in
                # the picture itself along the piece's long side instead
                for gm, cm in ((gray, crop), (gray.T, crop.T)):
                    for i in range(2, gm.shape[0] - 2, 3):
                        inside = cm[i] > 0
                        if inside.sum() < 20:
                            continue
                        lit = inside & (gm[i] > 0.6 * np.median(gm[i][inside]))
                        n_seg, run = 0, 0
                        for v in lit:
                            run = run + 1 if v else 0
                            if run == 8:
                                n_seg += 1
                        if n_seg >= 2:
                            idx = np.nonzero(inside)[0]
                            est.append((idx[-1] - idx[0] + 1 + 5) / n_seg)
            # (single blocks are drawn 42 px on sky8, 31 px on thrillz)
            s = float(np.median(est)) if est else (31.0 if L.name == "thrillz" else 42.0)
            if True:
                cols = max(1, int(round((bx1 - bx0 + 1) / s)))
                rows = max(1, int(round((by1 - by0 + 1) / s)))
        if cols > 5 or rows > 5:
            continue
        sw, sh = (bx1 - bx0 + 1) / cols, (by1 - by0 + 1) / rows
        cells = []
        for r in range(rows):
            for c in range(cols):
                cy, cx = int((r + 0.5) * sh), int((c + 0.5) * sw)
                if crop[max(0, cy - 4):cy + 5, max(0, cx - 4):cx + 5].mean() > 0.5:
                    cells.append((r, c))
        if not cells:
            continue
        gx = x0 + sx0 + (bx0 + bx1) / 2
        gy = y0 + (by0 + by1) / 2
        if L.name == "dark8":
            # glowing dice power-up (pink/purple square with white dots; real pieces have no
            # white, the dice ~7%): it's one board cell, drawn full size in the tray. Play it as
            # a 1x1 - the game deals no new pieces until it's used, so skipping it stalled the bot.
            box = img[y0 + by0:y0 + by1 + 1, x0 + sx0 + bx0:x0 + sx0 + bx1 + 1].astype(np.int32)
            if (box.min(2) > 190).mean() > 0.02:
                pieces.append(Piece(((0, 0),), 1, 1, (gx, gy), slot))
                continue
        pieces.append(Piece(tuple(cells), rows, cols, (gx, gy), slot))
    return pieces


# ---------------------------------------------------------------------------
# Triumph-only screens
PRACTICE_BTN = (293, 1087)     # orange "Practice Game" button in the lobby
CONTINUE_BTN = (290, 1058)     # "CONTINUE" on the GAME OVER screen
RESULTS_TAP = (293, 1088)      # "Tap to continue" on the practice results screen


def practice_lobby(img: np.ndarray) -> bool:
    """Triumph Block Party lobby with the Practice tab selected."""
    img = normalize(img)
    g = img.astype(np.int32).sum(2) / 3
    pill = max(g[y, 60:160].mean() for y in range(358, 370))
    other = max(g[y, 230:320].mean() for y in range(358, 370))
    hsv = cv2.cvtColor(img[1080:1095, 60:180], cv2.COLOR_BGR2HSV)
    orange = ((hsv[..., 0] >= 3) & (hsv[..., 0] <= 18) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)).mean()
    return pill > 150 and other < 110 and orange > 0.8


def results_screen(img: np.ndarray) -> bool:
    """Triumph's post-game results ("Tap to continue" over a dark, blurred red band).
    A lobby Play button sits in the same spot but is bright, so this never matches a lobby."""
    img = normalize(img)
    hsv = cv2.cvtColor(img[1060:1125, 40:547], cv2.COLOR_BGR2HSV)
    txt = cv2.cvtColor(img[1088:1112, 215:372], cv2.COLOR_BGR2HSV)
    white = ((txt[..., 2] > 200) & (txt[..., 1] < 50)).mean()
    return hsv[..., 1].mean() > 150 and hsv[..., 2].mean() < 130 and white > 0.08


def game_over(img: np.ndarray) -> bool:
    img = normalize(img)
    hsv = cv2.cvtColor(img[180:225, 110:480], cv2.COLOR_BGR2HSV)
    txt = ((hsv[..., 0] >= 5) & (hsv[..., 0] <= 22) & (hsv[..., 1] > 120) & (hsv[..., 2] > 150)).mean()
    return txt > 0.15


DOTS_X, DOTS_Y = (243, 293, 343), 268


def streak_dots(img: np.ndarray) -> int:
    """Triumph's streak meter: lit (orange) dots under the score."""
    img = normalize(img)
    hsv = cv2.cvtColor(img[DOTS_Y - 6:DOTS_Y + 7], cv2.COLOR_BGR2HSV)
    n = 0
    for x in DOTS_X:
        p = hsv[:, x - 6:x + 7].reshape(-1, 3)
        top = p[p[:, 2].argsort()[-8:]].mean(0)
        if top[1] > 90 and top[2] > 120:
            n += 1
    return n


# ---------------------------------------------------------------------------
# Blitz (blue 8x8) comes in two modes. "streak": a Streak Bar above the board; the score is
# 20 a block cell plus streak points (lines alone score 0 - 22:44 results: 7000 + 40000).
# "gem": gem goals there instead (e.g. 14 orange, 14 purple, 14 red); no streak points,
# 15 a cell + 120 a line + 50 a gem, and +3000 once every goal is done (22:55: 14175).
def blitz_mode(img: np.ndarray) -> str:
    # the Streak Bar strip differs from the background on 62-93% of its pixels (lit, dark or
    # sparkling); in gem mode only the small numbers / ticks there do (5-7%)
    im = img.astype(np.int32)
    bg = np.median(im[320:326, 60:520].reshape(-1, 3), axis=0)
    far = (np.abs(im[298:312, 60:520] - bg).sum(2) > 60).mean()
    return "streak" if far > 0.3 else "gem"


def _hue_of(hsv_px: np.ndarray) -> Optional[float]:
    """Dominant hue (0-180, red wraps) of saturated, bright pixels, or None."""
    k = hsv_px.reshape(-1, 3)
    k = k[(k[:, 1] > 120) & (k[:, 2] > 90)]
    if len(k) < 12:
        return None
    hist = np.bincount((k[:, 0].astype(int) // 6) % 30, minlength=30)
    b = int(hist.argmax())
    sel = k[:, 0][(k[:, 0].astype(int) // 6) % 30 == b]
    return float(np.median(sel))


def hue_gap(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def gem_goals(img: np.ndarray) -> list:
    """Gem mode: [(hue, done)] for the goal gems above the board, left to right
    (done = green tick under it instead of a number)."""
    crop = img[245:335, 90:500]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    im = crop.astype(np.int32)
    bg = np.median(img[320:326, 60:520].reshape(-1, 3).astype(np.int32), axis=0)
    # icons: clearly not the blue background (the purple gem is close to it in hue only)
    icon = np.abs(im[:42] - bg).sum(2) > 90
    cols = icon.sum(0) >= 4
    goals, x = [], 0
    while x < len(cols):
        if not cols[x]:
            x += 1
            continue
        x0 = x
        while x < len(cols) and cols[x]:
            x += 1
        if x - x0 < 14:
            continue
        hue = _hue_of(hsv[:42, x0:x][icon[:, x0:x]])
        under = hsv[52:88, max(0, x0 - 6):x + 6]
        tick = ((under[..., 0] > 40) & (under[..., 0] < 85) & (under[..., 1] > 120) & (under[..., 2] > 120)).mean()
        if hue is not None:
            goals.append((hue, bool(tick > 0.06)))
    return goals


def _gem_hue(hsv: np.ndarray, x: float, y: float, size: float) -> Optional[float]:
    """Hue of the gem on the tile centred at (x, y) (cell size `size`), or None when it's
    not a gem tile (gem tiles have a pale tan rim: hue ~17, saturation ~100)."""
    h, i = int(size * 0.42), int(size * 0.30)
    x, y = int(x), int(y)
    box = hsv[y - h:y + h, x - h:x + h]
    if box.shape[0] < 2 * h or box.shape[1] < 2 * h:
        return None
    yy, xx = np.mgrid[-h:h, -h:h]
    rim = box[(np.abs(yy) > i) | (np.abs(xx) > i)]
    tan = ((rim[:, 0] >= 10) & (rim[:, 0] <= 26) & (rim[:, 1] > 50) & (rim[:, 1] < 150) & (rim[:, 2] > 160)).mean()
    if tan < 0.5:
        return None
    c = int(size * 0.22)
    return _hue_of(box[h - c:h + c, h - c:h + c])


def gem_board(img: np.ndarray) -> dict:
    """Gem mode: {(r, c): gem hue} for board cells holding a gem tile."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = {}
    for r in range(L.n):
        for c in range(L.n):
            x, y = cell_center(r, c)
            hue = _gem_hue(hsv, x, y, L.cw)
            if hue is not None:
                out[(r, c)] = hue
    return out


def gem_tray(img: np.ndarray, pieces: list) -> list:
    """Gem mode: for each tray piece, {(r, c): gem hue} of its gem cells."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mini = L.mini or L.cw * 0.45
    out = []
    for p in pieces:
        gx, gy = p.grab
        d = {}
        for r, c in p.cells:
            x = gx + (c + 0.5 - p.cols / 2) * mini
            y = gy + (r + 0.5 - p.rows / 2) * mini
            hue = _gem_hue(hsv, x, y, mini)
            if hue is not None:
                d[(r, c)] = hue
        out.append(d)
    return out


def analyse(img: np.ndarray) -> State:
    img = normalize(img)
    if find_layout(img) is None:
        return State(np.zeros((L.n, L.n), bool), [], False)
    board, unsure = read_board(img)
    dots = streak_dots(img) if L.name == "triumph" else 3
    return State(board, read_tray(img), True, unsure, dots,
                 rotate=L.name == "blue8" and tap_to_rotate(img),
                 img=img if L.name == "blue8" else None)      # (gem mode reads gems from it)


# "Tap to rotate" caption under the tray of the blue 8x8 game: white text on the blue
# background. Measured: ~15% white pixels in this box when it's there, 0% in gem mode.
ROTATE_TXT = (1165, 1215, 150, 440)          # y0, y1, x0, x1 in the normalised frame


def tap_to_rotate(img: np.ndarray) -> bool:
    y0, y1, x0, x1 = ROTATE_TXT
    band = normalize(img)[y0:y1, x0:x1]
    return (band.min(2) > 200).mean() > 0.05


def draw(img: np.ndarray, st: State, plan=None) -> np.ndarray:
    out = normalize(img).copy()
    for r in range(L.n):
        for c in range(L.n):
            x, y = cell_center(r, c)
            col = (0, 200, 0) if st.board[r, c] else (90, 90, 90)
            cv2.circle(out, (int(x), int(y)), 5, col, -1)
    for p in st.pieces:
        cv2.circle(out, (int(p.grab[0]), int(p.grab[1])), 6, (255, 0, 255), -1)
    if plan:
        piece, (R, C) = plan
        for (r, c) in piece.cells:
            x, y = cell_center(R + r, C + c)
            cv2.rectangle(out, (int(x - L.cw / 2 + 3), int(y - L.ch / 2 + 3)),
                          (int(x + L.cw / 2 - 3), int(y + L.ch / 2 - 3)), (0, 255, 255), 2)
    return out
