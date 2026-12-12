"""Plays the suits & chips match-3 game: read the board, pick the best swap, swipe it, repeat.

    python m3_player.py             # plays the game on screen until it ends (Practice games only)

Uses the same phone link as the Block Party bot (screen server on 127.0.0.1:8080).
"""
from __future__ import annotations

import os
import socket
import time
from typing import Callable, Optional

import numpy as np

import m3_solver as S
import m3_vision as V
import touch

HERE = os.path.dirname(os.path.abspath(__file__))


class Player:
    def __init__(self, frame_fn: Callable, log: Callable[[str], None] = print):
        self.frame_fn = frame_fn          # returns (frame_id, BGR image or None)
        self.log = log
        self.running = False
        self.watching = False             # only waiting for a board (never touches the phone then)
        self.moves = 0
        self.lines = 0                    # gems cleared (shown as "lines" in the app's stats)
        self.last_state: Optional[V.State] = None
        self.last_plan = None
        self.slow = 0.0                   # 0 = full speed, 1 = slowest (app's Speed slider)
        self.avoid: set = set()
        self.fail_key = None
        self.stuck = 0
        self.swipe_time = 0.12            # how long a swipe takes
        self.goal: Optional[int] = None   # goal colour (kept for the whole game)
        self.magnet_tried = 0.0

    # ------------------------------------------------------------------
    def _read(self) -> V.State:
        _, img = self.frame_fn()
        if img is None:
            return V.State(None)
        st = V.analyse(img)
        self.last_state = st
        return st

    def stable_state(self, timeout: float = 4.0, hold: float = 0.25) -> Optional[V.State]:
        """A board reading that stays the same for `hold` s with every gem readable
        (so no match / fall animation is playing). A reading with a few unreadable
        cells that stays put for 1 s is accepted too: those are special gems."""
        t0 = time.monotonic()
        prev, since = None, 0.0
        while time.monotonic() - t0 < timeout and self.running:
            st = self._read()
            now = time.monotonic()
            if st.board is None:
                prev = None
                time.sleep(0.03)
                continue
            key = st.board.tobytes()
            if key != prev:
                prev, since = key, now
            elif now - since >= hold and (st.unsure == 0 or now - since >= 1.0):
                return st
            time.sleep(0.03)
        return None

    @staticmethod
    def _n(x: float, y: float) -> tuple:
        return (max(0, min(65535, round(x / V.FW * 65535))),
                max(0, min(65535, round(y / V.FH * 65535))))

    def swipe(self, g: V.Grid, a: tuple, b: tuple) -> None:
        """Drag gem a onto its neighbour b."""
        ax, ay = g.center(*a)
        bx, by = g.center(*b)
        x, y = self._n(ax, ay)
        touch.post({"type": "contact", "x": x, "y": y})
        time.sleep(0.03)
        dur = self.swipe_time * (1 + 2 * self.slow)
        t0 = time.perf_counter()
        while True:
            t = min(1.0, (time.perf_counter() - t0) / dur)
            x, y = self._n(ax + (bx - ax) * t, ay + (by - ay) * t)
            touch.post({"type": "contact", "x": x, "y": y})
            if t >= 1.0:
                break
            time.sleep(0.008)
        time.sleep(0.02)
        touch.post({"type": "release", "x": x, "y": y})

    def tap(self, xy) -> None:
        x, y = self._n(*xy)
        touch.post({"type": "contact", "x": x, "y": y})
        time.sleep(0.06)
        touch.post({"type": "release", "x": x, "y": y})

    # ------------------------------------------------------------------
    def step(self) -> bool:
        """One swap. Returns False when there's nothing to do (no board / no move)."""
        st = self.stable_state()
        if st is None:
            return False
        self.watching = False
        if self.goal is None and st.goal is not None:
            self.goal = st.goal               # lock it in: effects later cover the Goal box and misread
            self.log(f"goal colour: {V.COLORS[self.goal]}")
        if st.magnet_ready and self.goal is not None and time.monotonic() - self.magnet_tried > 6:
            self.use_magnet(st)
            return True
        key = st.board.tobytes()
        if key != self.fail_key:
            self.fail_key, self.avoid = key, set()
        mv = S.best_move(st.board, st.special, self.goal, st.charge, self.avoid)
        if mv is None:
            self.log("no swap makes a match (waiting for a shuffle)")
            time.sleep(0.8)
            return False
        a, b, res = mv
        self.last_plan = (a, b)
        n, gn = res["gems"], res["goal"]
        self.swipe(st.grid, a, b)
        time.sleep(0.8 * self.slow)
        # did the board react? (an invalid / ignored swipe leaves it as it was)
        t0 = time.monotonic()
        changed = False
        while time.monotonic() - t0 < 1.2 and self.running:
            now = self._read()
            if now.board is not None and now.board.tobytes() != key:
                changed = True
                break
            time.sleep(0.03)
        if not changed:
            self.avoid.add((a, b))
            self.stuck += 1
            self.log(f"  swap {a}->{b} didn't take - trying another")
            if self.stuck >= 6:
                time.sleep(1.5)
                return False
            return True
        self.stuck = 0
        self.moves += 1
        self.lines += n
        self.log(f"move {self.moves}: {a}->{b}  clears {n}" + (f" ({gn} goal)" if gn else "")
                 + ("  EXTRA MOVE" if res["extra"] else "") + (f"  +{res['specials']} special" if res["specials"] else ""))
        return True

    def use_magnet(self, st: V.State) -> None:
        """Magnet charged: tap it, then tap a goal-colour gem ("Pick a color") - it pulls
        every gem of that colour off the board, and doesn't cost a move."""
        self.magnet_tried = time.monotonic()
        cells = list(zip(*np.nonzero(st.board == self.goal)))
        if not cells:
            return
        self.log(f"magnet charged - using it on {V.COLORS[self.goal]} ({len(cells)} on the board)")
        self.tap((V.MAGNET_XY[0] * V.FW, V.MAGNET_XY[1] * V.FH))
        time.sleep(0.7 + 0.8 * self.slow)            # "Pick a color" appears
        r, c = cells[len(cells) // 2]
        self.tap(st.grid.center(r, c))
        time.sleep(1.5)                              # the pull animation
        self.lines += len(cells)

    # ------------------------------------------------------------------
    def wait_for_game(self) -> bool:
        said = False
        self.watching = True
        while self.running:
            _, img = self.frame_fn()
            if img is not None and V.looks_like_game(img):
                return True
            if not said:
                self.log("watching for a match-3 board - open a Practice game on the phone")
                said = True
            time.sleep(0.3)
        return False

    def run(self, games: Optional[int] = None) -> None:
        # Only one bot may play at a time (shares the Block Party bot's lock).
        self._lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._lock.bind(("127.0.0.1", 47821))
        except OSError:
            self.log("another bot is already playing - stop that one first")
            self._lock.close()
            return
        try:
            self._run(games)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log(f"bot error: {e!r} - press Start again")
            self.log(traceback.format_exc().strip().splitlines()[-3])
        finally:
            self.running = False
            self._lock.close()

    def _run(self, games: Optional[int]) -> None:
        self.running = True
        g = 0
        while self.running and (games is None or g < games):
            if not self.wait_for_game():
                break
            self.moves = self.lines = self.stuck = 0
            self.goal = None
            gone = None
            while self.running:
                if self.step():
                    gone = None
                    continue
                _, img = self.frame_fn()
                if img is None or not V.looks_like_game(img):
                    gone = gone or time.monotonic()
                    if time.monotonic() - gone > 5:
                        break                          # board gone: game over
                    self.watching = True
                time.sleep(0.2)
            if self.moves:
                g += 1
                self.log(f"game {g} finished: {self.moves} moves, {self.lines} gems cleared")
        self.running = False


if __name__ == "__main__":
    import sys
    import phone
    import player as PL
    phone.crop_padding = PL.fixed_crop
    from phone import Phone

    ph = Phone()
    ph.start_stream()
    while ph.frame()[1] is None:
        time.sleep(0.1)
    touch.warm()
    p = Player(ph.frame)
    try:
        p.run(games=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    finally:
        print(f"done: {p.moves} moves, {p.lines} gems")
        ph.stop()
