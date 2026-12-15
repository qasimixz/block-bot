"""Finds the best word on a 5x5 (or 4x4) letter board.

A word is a path of touching tiles (sideways or diagonal), each tile used once.
Score (seen in the game): sum of the tiles' points x a length bonus
(3 letters x1, 4 letters x2; longer words are assumed to keep going up by 1).
"*" is a joker: it can be any letter (assumed worth 0 points).

The word list is words/sowpods.txt (one word per line, the Collins Scrabble Words
list: the game accepted REEN and NAT, which only Collins has). words/extra.txt
holds words the game took that this older list lacks (WOU). Words the game turned
down twice are kept in words/rejected.txt and never tried again.
"""
from __future__ import annotations

import bisect
import os
import time
from dataclasses import dataclass

from words_vision import N, VALUES, tile_letters

HERE = os.path.dirname(os.path.abspath(__file__))
WORDLIST = os.path.join(HERE, "words", "sowpods.txt")
EXTRA = os.path.join(HERE, "words", "extra.txt")
REJECTED = os.path.join(HERE, "words", "rejected.txt")
MIN_LEN = 3
MAX_LEN = 12
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def _neigh(n: int) -> dict:
    return {(r, c): [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                     if (dr or dc) and 0 <= r + dr < n and 0 <= c + dc < n]
            for r in range(n) for c in range(n)}


NEIGHS = {n: _neigh(n) for n in (4, 5)}
NEIGH = NEIGHS[N]


def _points(board: list, values) -> list:
    """Points of each tile: the board's own (dots board) or the letter values."""
    if values is not None:
        return [[int(values[r][c]) for c in range(len(board))] for r in range(len(board))]
    return [[VALUES.get(ch, 0) for ch in row] for row in board]


def mult(n: int) -> int:
    return max(1, n - 2)


@dataclass
class Move:
    word: str
    path: list          # [(r, c), ...]
    score: int
    sub: tuple = None   # joker search only: ((r, c), letter) the joker would stand for

    def __repr__(self):
        s = f"{self.word} {self.score}"
        return s + (f" (joker at {self.sub[0]} as {self.sub[1]})" if self.sub else "")


class Dictionary:
    def __init__(self, path: str = WORDLIST):
        words = set()
        for p in (path, EXTRA):
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8", errors="ignore") as f:
                for line in f:
                    w = line.strip().upper()
                    if MIN_LEN <= len(w) <= MAX_LEN and w.isalpha():
                        words.add(w)
        self.rejected = set()
        if os.path.exists(REJECTED):
            self.rejected = {l.strip().upper() for l in open(REJECTED) if l.strip()}
        self.words = words
        self.sorted = sorted(words)
        # every prefix of every word: one set lookup per step of the search
        pre = set()
        for w in words:
            for i in range(1, len(w)):
                pre.add(w[:i])
        self.prefixes = pre

    def reject(self, word: str) -> None:
        """The game said no: never try this word again."""
        self.rejected.add(word)
        try:
            with open(REJECTED, "a") as f:
                f.write(word + "\n")
        except OSError:
            pass

    def ok(self, w: str) -> bool:
        return w in self.words and w not in self.rejected


def all_moves(board: list, d: Dictionary, skip=frozenset(), values=None) -> list:
    """Every playable word (best path for each), best first. board: 5 (or 4) strings;
    values: points of each tile (default: the letter values)."""
    best: dict = {}
    pre, words = d.prefixes, d.words
    N = len(board)
    NEIGH = NEIGHS[N]
    pv = _points(board, values)

    def dfs(r, c, s, pts, path, used):
        ch = board[r][c]
        if ch == "?":
            return
        letters = ALPHA if ch == "*" else [tile_letters(ch)]
        for L in letters:
            w = s + L
            p = pts + pv[r][c]
            if len(w) >= MIN_LEN and w in words:
                sc = p * mult(len(w))
                if w not in skip and w not in d.rejected and (w not in best or best[w].score < sc):
                    best[w] = Move(w, path + [(r, c)], sc)
            if w in pre and len(w) < MAX_LEN:
                used.add((r, c))
                for nb in NEIGH[(r, c)]:
                    if nb not in used:
                        dfs(nb[0], nb[1], w, p, path + [(r, c)], used)
                used.discard((r, c))

    for r in range(N):
        for c in range(N):
            dfs(r, c, "", 0, [], set())
    return sorted(best.values(), key=lambda m: (-m.score, len(m.word)))


def best_with_joker(board: list, d: Dictionary, skip=frozenset(), values=None):
    """Best word if one tile (any) were turned into a joker. One search where, at
    most once per path, a tile may be read as any other letter."""
    best = None
    pre, words = d.prefixes, d.words
    N = len(board)
    NEIGH = NEIGHS[N]
    pv = _points(board, values)

    def dfs(r, c, s, pts, path, used, sub):
        nonlocal best
        ch = board[r][c]
        if ch == "?":
            return
        options = [(tile_letters(ch), pv[r][c], sub)]
        if sub is None and ch != "*":
            options += [(L, 0, ((r, c), L)) for L in ALPHA]
        for L, v, sb in options:
            if L == "*":
                continue
            w = s + L
            p = pts + v
            if len(w) >= MIN_LEN and w in words and w not in skip and w not in d.rejected:
                sc = p * mult(len(w))
                if best is None or sc > best.score:
                    best = Move(w, path + [(r, c)], sc, sb)
            if w in pre and len(w) < MAX_LEN:
                used.add((r, c))
                for nb in NEIGH[(r, c)]:
                    if nb not in used:
                        dfs(nb[0], nb[1], w, p, path + [(r, c)], used, sb)
                used.discard((r, c))

    for r in range(N):
        for c in range(N):
            dfs(r, c, "", 0, [], set(), None)
    return best


if __name__ == "__main__":
    import sys
    t = time.time()
    d = Dictionary()
    print(f"{len(d.words)} words, {len(d.prefixes)} prefixes, loaded in {time.time() - t:.1f}s")
    boards = [["AHHXH", "IEORA", "OVMIE", "LEEEL", "DWUSN"],
              ["ORURW", "AIRIH", "IEHSI", "ANGHJ", "IUUSE"]]
    if len(sys.argv) > 1:
        boards = [sys.argv[1:]]
    for b in boards:
        t = time.time()
        ms = all_moves(b, d)
        t1 = time.time() - t
        t = time.time()
        j = best_with_joker(b, d)
        t2 = time.time() - t
        print(" ".join(b), f"- {len(ms)} words in {t1 * 1000:.0f} ms; best:", ms[:6])
        print(f"   with a joker ({t2 * 1000:.0f} ms):", j)
