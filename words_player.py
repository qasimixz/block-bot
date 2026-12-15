"""Plays the word game (5x5 or 4x4 board): read the letters, find the best word, swipe it, repeat.

    python words_player.py          # plays the game on screen (screen server must be running)

Per game it may also use the two power-ups (each assumed usable once a game;
a button that does nothing is marked used up):
  * shuffle (bottom left): when the board has nothing better than a small word
  * joker (bottom right): tap it, then tap a tile; that tile becomes "*" (any
    letter). Used when it makes a much bigger word, or late in the game anyway.
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

import words_solver as WS
import words_vision as WV

HERE = os.path.dirname(os.path.abspath(__file__))
LEARNED = os.path.join(HERE, "words", "learned")
GAME_SECONDS = 120

_DICT: Optional[WS.Dictionary] = None
_DICT_LOCK = threading.Lock()


def dictionary(log=print) -> WS.Dictionary:
    """Loaded once per program run (takes a few seconds)."""
    global _DICT
    with _DICT_LOCK:
        if _DICT is None:
            t = time.monotonic()
            _DICT = WS.Dictionary()
            log(f"word list loaded: {len(_DICT.words):,} words ({time.monotonic() - t:.1f} s)")
        return _DICT


def _http_post(body: str) -> bool:
    import touch
    try:
        touch.post(json.loads(body))
        return True
    except OSError:
        return False


class WordPlayer:
    SHUFFLE_BELOW = 8          # shuffle when the best word scores less than this
    JOKER_GAIN = 15            # use the joker when it adds at least this many points...
    JOKER_LATE = 85            # ...or anything at all once this many seconds have gone by

    def __init__(self, frame_fn: Callable, log: Callable[[str], None] = print,
                 post: Optional[Callable[[str], bool]] = None):
        self.frame_fn = frame_fn
        self.log = log
        self.post = post or _http_post
        self.running = False
        self.watching = False      # only waiting for a board: the app lets you tap then
        self.slow = 0.0            # app's speed slider: 0 = full speed
        self.use_shuffle = True
        self.use_joker = True
        self.moves = 0             # words played (all games)
        self.lines = 0             # points scored (all games)
        self.last_state: Optional[WV.Board] = None
        self.last_plan = None      # path being swiped (for the app's overlay)
        self._fails: dict = {}     # word -> times the game turned it down
        self._new_game()
        self.in_game = False

    # ------------------------------------------------------------------
    def _new_game(self) -> None:
        self.t0 = time.monotonic()
        self.played: set = set()
        self.skip: set = set()
        self.game_words = 0
        self.game_points = 0
        self.shuffles = 1
        self.jokers = 1
        self.joker_on_board = False
        self.fail_streak = 0
        self.game_fails = 0
        self.learned_new = False

    def _frame(self):
        _, img = self.frame_fn()
        return img

    def _read(self):
        img = self._frame()
        if img is None:
            return None, None
        b = WV.read_board(img, missing=1 if self.joker_on_board else 0)
        if b is not None and self.joker_on_board:
            # a joker tile that isn't cream: the one tile that's missing
            miss = [(r, c) for r in range(b.n) for c in range(b.n) if b.boxes[r, c] is None]
            if len(miss) == 1:
                r, c = miss[0]
                b.letters[r] = b.letters[r][:c] + "*" + b.letters[r][c + 1:]
        if b is not None:
            self.last_state = b
        return b, img

    def stable(self, timeout: float = 3.0, hold: float = 0.12):
        """A board reading that stays the same for `hold` s (tiles not falling)."""
        t_end = time.monotonic() + timeout
        prev, since = None, 0.0
        while self.running and time.monotonic() < t_end:
            b, img = self._read()
            now = time.monotonic()
            if b is None or "?" in b.key:
                prev = None
                time.sleep(0.03)
                continue
            if prev is not None and b.key == prev.key:
                if now - since >= hold:
                    return b, img
            else:
                prev, since = b, now
            time.sleep(0.03)
        return None, None

    # ------------------------------------------------------------------
    def _nx(self, x, img):
        return max(0, min(65535, round(x / img.shape[1] * 65535)))

    def _ny(self, y, img):
        return max(0, min(65535, round(y / img.shape[0] * 65535)))

    def _touch(self, kind: str, x: float, y: float, img) -> None:
        self.post(json.dumps({"type": kind, "x": self._nx(x, img), "y": self._ny(y, img)}))

    def tap(self, x: float, y: float, img) -> None:
        self._touch("contact", x, y, img)
        time.sleep(0.06)
        self._touch("release", x, y, img)

    def swipe(self, board: WV.Board, path: list, img) -> None:
        """Finger down on the first tile, through each tile's centre, up on the last.
        Each step also touches a point 70% of the way, which is already inside the
        next tile (a diagonal's midpoint is the gap between tiles)."""
        dt = 0.018 * (1 + 4 * self.slow)
        pts = [board.centers[r, c] for r, c in path]
        self._touch("contact", *pts[0], img)
        time.sleep(dt * 2)
        for a, b in zip(pts, pts[1:]):
            for t in (0.7, 1.0):
                self._touch("contact", a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, img)
                time.sleep(dt)
        time.sleep(dt * 2)
        self._touch("release", *pts[-1], img)

    def wait_change(self, old_key: str, timeout: float = 2.0, hold: float = 0.2,
                    same_after: float = 0.9):
        """Did the game take the word? True = the board settled into a different one
        (tiles gone, new ones fell in); False = it settled back into the same board
        (a turned-down word flashes red, then the tiles go back); None = Stop was
        pressed meanwhile (not the game's answer).

        It used to say yes to any reading that differed even for a moment, and tiles
        fading back from red get misread mid-fade, so turned-down words counted as
        played (and their tiles were saved as letter pictures)."""
        t0 = time.monotonic()
        prev, since = None, 0.0
        while time.monotonic() - t0 < timeout:
            if not self.running:
                return None
            b, _ = self._read()
            now = time.monotonic()
            if b is None or "?" in b.key:
                prev = None
            elif prev is not None and b.key == prev:
                if now - since >= hold:
                    if b.key != old_key:
                        return True
                    if now - t0 >= same_after:
                        return False
            else:
                prev, since = b.key, now
            time.sleep(0.03)
        return False if self.running else None

    # ------------------------------------------------------------------
    def _learn(self, board: WV.Board, path: list, img) -> None:
        """The game took the word, so its letters were read right: keep real
        pictures of letters that so far only had a font-made template."""
        if board.style == "dots":
            return                  # the letter pictures are built from the 5x5 tiles' look
        made = WV.font_made()
        os.makedirs(LEARNED, exist_ok=True)
        have = {}
        for f in os.listdir(LEARNED):
            tag = os.path.splitext(f)[0].rsplit("_", 1)[-1]
            have[tag] = have.get(tag, 0) + 1
        for r, c in path:
            ch = board.letters[r][c]
            tag = "joker" if ch == "*" else ch
            if ch in made and have.get(tag, 0) < 3 and board.boxes[r, c] is not None:
                x, y, w, h = board.boxes[r, c]
                cv2.imwrite(os.path.join(LEARNED, f"{time.strftime('%m%d_%H%M%S')}_{r}{c}_{tag}.png"),
                            img[y:y + h, x:x + w])
                have[tag] = have.get(tag, 0) + 1
                self.learned_new = True
                self.log(f"learned what a real '{ch}' tile looks like")

    @staticmethod
    def _sure(board: WV.Board, path: list) -> bool:
        """Every tile on the path read clearly and matches its point number."""
        for r, c in path:
            ch = board.letters[r][c]
            if ch == "*":
                continue
            dig = board.digits[r][c] if board.digits else 0
            if board.conf is not None and board.conf[r, c] < 0.6:
                return False
            if board.style == "dots":
                continue            # dots board: no number to check the letter against
            if not dig or WV.VALUES.get(ch) != dig:
                return False
        return True

    def _save_fail(self, board: WV.Board, move, img) -> None:
        """Keep the frame of a turned-down word (frames/words_fail, newest 40) to check the reading."""
        try:
            d = os.path.join(HERE, "frames", "words_fail")
            os.makedirs(d, exist_ok=True)
            k = f"{time.strftime('%m%d_%H%M%S')}_{move.word}"
            cv2.imwrite(os.path.join(d, k + ".png"), img)
            with open(os.path.join(d, k + ".txt"), "w") as f:
                f.write(f"word {move.word} path {move.path}\n")
                for r in range(board.n):
                    f.write(f"{board.letters[r]}  conf {' '.join(f'{v:.2f}' for v in board.conf[r])}"
                            f"  digits {board.digits[r]}\n")
            for old in sorted(os.listdir(d))[:-80]:
                os.remove(os.path.join(d, old))
        except Exception as e:  # noqa: BLE001
            self.log(f"  (couldn't save the frame: {e})")

    def _end_game(self) -> None:
        self.log(f"game over: {self.game_words} words, {self.game_points} points (as counted by the bot)")
        if self.learned_new:
            try:
                import words_templates
                words_templates.main()
                self.log("letter pictures updated with the new tiles")
            except Exception as e:  # noqa: BLE001
                self.log(f"couldn't update letter pictures: {e}")
        self.in_game = False

    # ------------------------------------------------------------------
    def use_joker_on(self, board: WV.Board, cell: tuple, img) -> bool:
        bx, by = board.joker_btn
        self.log(f"joker: tapping the joker button, then tile {cell} ('{board.letters[cell[0]][cell[1]]}')")
        self.tap(bx, by, img)
        time.sleep(0.5 + self.slow)
        x, y = board.centers[cell]
        self.tap(x, y, img)
        time.sleep(0.7 + self.slow)
        self.jokers -= 1
        self.joker_on_board = True
        b, _ = self.stable(timeout=2.5)
        if b is not None and "*" in b.key:
            self.log("joker is on the board")
            return True
        self.joker_on_board = False
        self.jokers = 0
        self.log("joker didn't show up as '*' - not using the joker again this game "
                 "(tell Claude what the screen did)")
        return False

    def use_shuffle(self, board: WV.Board, img) -> bool:
        x, y = board.shuffle_btn
        self.log("shuffle: board has no good words")
        self.tap(x, y, img)
        self.shuffles -= 1
        if self.wait_change(board.key, timeout=2.5, same_after=2.0):
            time.sleep(0.3)
            return True
        self.shuffles = 0
        self.log("shuffle did nothing - not using it again this game")
        return False

    def step(self) -> None:
        b, img = self.stable()
        if b is None:
            if self.in_game and time.monotonic() - self.last_seen > 4:
                self._end_game()
            self.watching = True
            time.sleep(0.15)
            return
        self.watching = False
        now = time.monotonic()
        if not self.in_game or now - self.last_seen > 4:
            if self.in_game:
                self._end_game()
            self._new_game()
            self.in_game = True
            self.log("new game: " + " ".join(b.letters))
        self.last_seen = now
        d = dictionary(self.log)
        skip = self.played | self.skip
        moves = WS.all_moves(b.letters, d, skip, b.values)
        if b.style == "dots":
            # 4x4 dots board: only 3-5 letter words (the user's ask, 2026-12-15)
            moves = [m for m in moves if 3 <= len(m.word) <= 5]
        if self.game_fails:
            # a word was turned down this game (and each one costs points): from now on only
            # words whose every tile was read clearly and agrees with its point number
            sure = [m for m in moves if self._sure(b, m.path)]
            moves = sure or moves[:0]
        best = moves[0] if moves else None
        best_sc = best.score if best else 0
        elapsed = now - self.t0
        if not self.joker_on_board:
            self.joker_on_board = "*" in b.key

        # joker: a much bigger word, or late in the game
        if self.use_joker and self.jokers > 0 and not self.joker_on_board and b.joker_btn is not None and (
                best_sc < 20 or elapsed > self.JOKER_LATE):
            j = WS.best_with_joker(b.letters, d, skip, b.values)
            if j and j.sub and (j.score >= best_sc + self.JOKER_GAIN
                                or (elapsed > self.JOKER_LATE and j.score > best_sc)):
                self.log(f"joker would make {j.word} ({j.score}) vs {best.word if best else '-'} ({best_sc})")
                self.use_joker_on(b, j.sub[0], img)
                return

        if self.use_shuffle and self.shuffles > 0 and best_sc < self.SHUFFLE_BELOW:
            self.use_shuffle(b, img)
            return
        if best is None:
            time.sleep(0.3)
            return

        self.last_plan = best.path
        self.swipe(b, best.path, img)
        took = self.wait_change(b.key)
        if took is None:            # Stop pressed mid-word: not the game turning it down
            self.last_plan = None
            return
        if took:
            self.played.add(best.word)
            self.moves += 1
            self.game_words += 1
            self.lines += best.score
            self.game_points += best.score
            self.fail_streak = 0
            if "*" in "".join(b.letters[r][c] for r, c in best.path):
                self.joker_on_board = False
            self.log(f"{best.word} +{best.score}  ({self.game_points} this game, {elapsed:.0f}s)")
            self._learn(b, best.path, img)
            time.sleep(0.05)
        else:
            self.skip.add(best.word)
            self.fail_streak += 1
            self.game_fails += 1
            n = self._fails[best.word] = self._fails.get(best.word, 0) + 1
            if n >= 2:
                d.reject(best.word)
                self.log(f"{best.word}: turned down twice - won't try it again")
            else:
                self.log(f"{best.word}: board didn't change (not a word in this game, or the swipe missed)"
                         f" - read as {' '.join(b.letters)}")
            self._save_fail(b, best, img)
            if self.fail_streak >= 6:
                # (it used to stop after 4, which threw away the rest of the 22:11 game)
                self.log("6 words in a row didn't go through - stopping (is the swipe landing?)")
                self.running = False
        self.last_plan = None

    def run(self) -> None:
        self.running = True
        self.last_seen = 0.0
        self.log("word bot: waiting for a letter board")
        threading.Thread(target=dictionary, args=(self.log,), daemon=True).start()
        try:
            while self.running:
                self.step()
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log(f"word bot crashed: {e}")
            self.log(traceback.format_exc())
        finally:
            self.running = False
            self.watching = False


if __name__ == "__main__":
    import phone
    import player as PL
    phone.crop_padding = PL.fixed_crop
    p = phone.Phone()
    p.connect()
    wp = WordPlayer(p.frame, post=p._post)
    wp.run()
