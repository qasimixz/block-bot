"""Match-3 move picker: try every swap, play out the matches and cascades, score it.

Rules learned from a recorded game:
- Moves are scarce (8 chips). A match of 4+ gives an EXTRA MOVE and leaves a rocket;
  an L / T shape leaves a bomb. Matching a rocket or bomb sets it off.
- Clearing the goal count of the goal colour ends the game, and the moves and time
  left over turn into a big bonus (68 -> 1182 points in the recording). So the bot
  plays for goal gems first, extra moves second, everything else a distant third.
- Gems of the magnet's charge colour fill the magnet (6 needed).

New gems that fall in from the top are unknown, so the simulation stops creating
matches from them (unknown cells never match).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

UNKNOWN = -1

W_GOAL = 10.0          # per goal-colour gem cleared
W_EXTRA_MOVE = 35.0    # a 4+ match gives a move back
W_NEW_SPECIAL = 12.0   # rocket / bomb made (clears a lot later)
W_CHARGE = 2.0         # per magnet-charge gem
W_GEM = 1.0            # any gem cleared
CASCADE = 0.3          # later waves are luck-free bonus clears: count them a bit more


def _runs(b: np.ndarray):
    """Yield (cells, length) for every horizontal / vertical run of 3+ of one colour."""
    R, C = b.shape
    for r in range(R):
        c = 0
        while c < C:
            e = c
            while e + 1 < C and b[r, e + 1] == b[r, c]:
                e += 1
            if b[r, c] != UNKNOWN and e - c >= 2:
                yield [(r, k) for k in range(c, e + 1)], e - c + 1, "h"
            c = e + 1
    for c in range(C):
        r = 0
        while r < R:
            e = r
            while e + 1 < R and b[e + 1, c] == b[r, c]:
                e += 1
            if b[r, c] != UNKNOWN and e - r >= 2:
                yield [(k, c) for k in range(r, e + 1)], e - r + 1, "v"
            r = e + 1


def find_matches(b: np.ndarray) -> tuple:
    """Returns (hit mask, longest run, number of L/T crossings)."""
    hit = np.zeros(b.shape, bool)
    hmark = np.zeros(b.shape, bool)
    vmark = np.zeros(b.shape, bool)
    longest = 0
    for cells, n, d in _runs(b):
        longest = max(longest, n)
        for rc in cells:
            hit[rc] = True
            (hmark if d == "h" else vmark)[rc] = True
    return hit, longest, int((hmark & vmark).sum())


def _explode(hit: np.ndarray, spec: np.ndarray) -> np.ndarray:
    """Specials caught in a match go off. Rockets and bombs can't be told apart
    reliably, so each is counted as clearing its column (the recorded rockets were
    vertical) - a fair middle estimate between a rocket and a 3x3 bomb."""
    out = hit.copy()
    todo = list(zip(*np.nonzero(hit & (spec > 0))))
    done = set()
    while todo:
        r, c = todo.pop()
        if (r, c) in done:
            continue
        done.add((r, c))
        out[:, c] = True
        for rr in range(hit.shape[0]):                # chain into other specials
            if spec[rr, c] > 0 and (rr, c) not in done:
                todo.append((rr, c))
    return out


def collapse(b: np.ndarray, spec: np.ndarray, hit: np.ndarray) -> tuple:
    """Remove hit cells, let gems fall, fill the top with unknowns."""
    nb = np.full(b.shape, UNKNOWN, b.dtype)
    ns = np.zeros(spec.shape, spec.dtype)
    for c in range(b.shape[1]):
        keep = ~hit[:, c]
        k = int(keep.sum())
        if k:
            nb[b.shape[0] - k:, c] = b[keep, c]
            ns[b.shape[0] - k:, c] = spec[keep, c]
    return nb, ns


def simulate(b: np.ndarray, spec: np.ndarray, goal: Optional[int] = None,
             charge: Optional[int] = None) -> dict:
    """Play out a board until nothing matches."""
    res = {"score": 0.0, "gems": 0, "goal": 0, "extra": 0, "specials": 0}
    wave = 0
    while True:
        hit, longest, crosses = find_matches(b)
        if not hit.any():
            break
        made = (1 if longest >= 4 else 0) + crosses
        cleared = _explode(hit, spec)
        n = int(cleared.sum())
        g = int((cleared & (b == goal)).sum()) if goal is not None else 0
        ch = int((cleared & (b == charge)).sum()) if charge is not None else 0
        extra = 1 if longest >= 4 else 0
        mult = 1 + CASCADE * wave
        res["score"] += mult * (W_GEM * n + W_GOAL * g + W_CHARGE * ch) \
            + W_EXTRA_MOVE * extra + W_NEW_SPECIAL * made
        res["gems"] += n
        res["goal"] += g
        res["extra"] += extra
        res["specials"] += made
        # the new rocket / bomb stays on the board (approximation: the swapped-in cell is kept
        # as an ordinary gem; it's already been scored above)
        b, spec = collapse(b, spec, cleared)
        wave += 1
    return res


def swaps(b: np.ndarray):
    R, C = b.shape
    for r in range(R):
        for c in range(C):
            if c + 1 < C:
                yield (r, c), (r, c + 1)
            if r + 1 < R:
                yield (r, c), (r + 1, c)


def best_move(b: np.ndarray, spec: Optional[np.ndarray] = None, goal: Optional[int] = None,
              charge: Optional[int] = None, avoid: set = frozenset()) -> Optional[tuple]:
    """Returns ((r0, c0), (r1, c1), result dict) for the best swap, or None if no swap matches."""
    if spec is None:
        spec = np.zeros(b.shape, np.int8)
    best = None
    R = b.shape[0]
    for a, d in swaps(b):
        if (a, d) in avoid:
            continue
        if b[a] == UNKNOWN or b[d] == UNKNOWN or (b[a] == b[d] and not (spec[a] and spec[d])):
            continue
        t, s = b.copy(), spec.copy()
        t[a], t[d] = t[d], t[a]
        s[a], s[d] = s[d], s[a]
        res = simulate(t, s, goal, charge)
        if res["gems"] == 0:
            continue
        res["score"] += 2.0 * max(a[0], d[0]) / R          # lower swaps: more cascade chances
        if best is None or res["score"] > best[2]["score"]:
            best = (a, d, res)
    return best


def show(b: np.ndarray) -> str:
    sym = "ROYGBP"
    return "\n".join(" ".join(sym[v] if v >= 0 else "." for v in row) for row in b)
