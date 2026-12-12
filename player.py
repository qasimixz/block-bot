"""Plays Block Party: read the board, pick a move, drag the piece there, repeat.

    python player.py            # plays the game that's on screen until it ends

Needs the screen server running (start it with the app, or screen_server.py).
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Callable, Optional

import numpy as np

import bp_vision as V
import solver
import touch

HERE = os.path.dirname(os.path.abspath(__file__))
DRAGMAPS = os.path.join(HERE, "dragmaps.json")      # learned drag calibration per game layout
DRAG_OBS: dict = {}                                  # observed (finger move, piece move) per layout


def _load_dragmaps() -> dict:
    try:
        return json.load(open(DRAGMAPS))
    except (OSError, ValueError):
        return {}


def fixed_crop(img):
    """The stream pads the picture with a few black rows/columns; cut exactly
    those (phone.crop_padding also eats black UI, which shifts the lobby)."""
    return img[:V.FH, :V.FW]


def _inv(D: float, k: float, c: float) -> float:
    """Solve k*d + c*d*|d| = D for d."""
    if abs(D) < 1e-9:
        return 0.0
    disc = k * k + 4 * c * abs(D)
    if abs(c) < 1e-7 or disc <= 0:
        return D / k
    return (1 if D > 0 else -1) * (-k + (k * k + 4 * c * abs(D)) ** 0.5) / (2 * c)


def finger_for(cx: float, cy: float, grab: tuple, m: dict) -> tuple:
    """Where to hold the finger so the lifted piece's centre is drawn at (cx, cy).

    Model (measured, see calibrate()): picked up at `grab`, the piece is drawn at
    grab + lift, then a finger move of d px moves it k*d + c*d*|d| px (games make
    the piece move faster than the finger so it can reach the top of the board)."""
    gx, gy = grab
    if "ty" in m:
        # measured table (finger move -> piece-centre move), for games whose pull isn't a
        # simple curve (Outskill: 1.4x at first, then 1:1 higher up). Invert by interpolation.
        def inv(D, table):
            d = [a for a, _ in table]
            p = [b for _, b in table]
            if D > p[0]:                                   # below the first point: same slope
                return d[0] + (D - p[0]) * (d[1] - d[0]) / (p[1] - p[0])
            if D < p[-1]:
                return d[-1] + (D - p[-1]) * (d[-1] - d[-2]) / (p[-1] - p[-2])
            return float(np.interp(-D, [-v for v in p], d))
        dx = cx - gx
        fx = gx + (inv(dx, m["tx"]) if dx <= m["tx"][0][1] else -inv(-dx + 2 * m["tx"][0][1], m["tx"]))
        return fx, gy + inv(cy - gy, m["ty"])
    fx = gx + _inv(cx - (gx + m["lift_x"]), m["k"], m["c"])
    fy = gy + _inv(cy - (gy + m["lift_y"]), m["k"], m["c"])
    return fx, fy


class Player:
    def __init__(self, frame_fn: Callable, log: Callable[[str], None] = print):
        self.frame_fn = frame_fn          # returns (frame_id, BGR image or None)
        self.log = log
        self.running = False
        self.moves = 0
        self.lines = 0
        self.last_state: Optional[V.State] = None
        self.last_plan = None
        self.move_log: list = []
        self.dot_log: list = []
        self.score_crops: list = []
        self.streak = 0
        self.best_streak = 0
        self.last_n = 0
        self.sim_dots = 3
        self.stuck = 0
        self.avoid: set = set()
        self.fail_key = None
        self.drag_obs: dict = {}
        self.drag_err: dict = {}
        self.last_tray = None
        self.debug_dir = None
        self.drag_steps = 7
        self.settle = 0.30                # wait after releasing before re-reading
        # space6 (12-09 test): drop the next piece straight away after a clear instead of
        # waiting ~1 s for the clear animation (turned off by itself if a drop gets lost)
        self.space_fast = True
        self.thz_level = 0                # thrillz speed level (see step(): 0 fastest, 2 safest)
        self.thz_gap_used = False
        self.moves_at_tray = 0
        self.next_state = None            # settled reading left over from the last step
        self.misplaced = 0                # plans whose result didn't match the board afterwards
        self.tray_emptied = False         # the last plan used the whole tray (a new one is coming)
        self.misses = 0                   # moves without a clear that end the streak (app switch; 0 = board default)
        self.rot_taps = 0                 # "Tap to rotate" taps since the last placement
        self.rot_last = None              # (slot, cells) of the piece just tapped
        self.no_rotate = set()            # tray slots whose piece didn't turn when tapped
        self.watching = False             # only waiting for a board (never touches the phone then)
        self.tray_wait = 0.15             # new tray sliding in (10x10 game)
        self.drop_wait = 0.03             # between drops (10x10 game)
        self.slow = 0.0                   # 0 = full speed, 1 = slowest (app's Speed slider)
        self.bmode = None                 # Blitz: "streak" or "gem", read once per game
        self.gem_note = ""                # Blitz gem mode: what the last plan knew about gems
        # Triumph: fast tray play only in Practice games (no setting: told apart by the Practice
        # lobby showing right before the board). Every other Triumph game plays as before.
        self.practice = False             # this game was started from Triumph's Practice tab
        self.lobby_t = None               # last time the Practice lobby was on screen
        self.away_t = None                # first non-lobby, non-board screen after it
        # practice speed (12-12): 0 = quickest (0.12 s swipes, no extra wait for a tray already read
        # settled), 1 = the v1.1.0 pace, 2 = 0.12 s between pieces, 3 = wait for each drop.
        # A tray that doesn't land as planned steps one level slower (_tri_slower).
        self.tri_level = 0

    # ------------------------------------------------------------------
    def _read(self) -> V.State:
        _, img = self.frame_fn()
        if img is None:
            return V.State(np.zeros((V.L.n, V.L.n), bool), [], False)
        st = V.analyse(img)
        self.last_state = st
        return st

    def stable_state(self, timeout: float = 4.0, hold: float = 0.3,
                     expect: Optional[int] = None) -> Optional[V.State]:
        """A board + tray reading that stays the same for `hold` seconds with no
        half-lit cells, so no clear animation or new-piece animation is mid-way.
        `expect`: the board the bot knows it should see; a steady reading that matches
        it is accepted at once even with "half-lit" cells (gem tiles always look
        half-lit, which cost an extra 0.8 s on every read in gem mode)."""
        t0 = time.monotonic()
        prev = None
        since = 0.0
        while time.monotonic() - t0 < timeout and self.running:
            st = self._read()
            now = time.monotonic()
            if not st.in_game or not st.pieces:
                prev = None
                time.sleep(0.03)
                continue
            key = (st.board.tobytes(), tuple(p.cells for p in st.pieces))
            if key != prev:
                prev, since = key, now
            elif now - since >= hold and ((not st.unsure and not self._lit_line(st.board)) or now - since >= 0.8
                                          or (expect is not None and solver.to_bits(st.board) == expect)):
                # (a half-lit cell that stays put for 0.8 s is a game effect, not an animation)
                return st
            time.sleep(0.03)
        return None

    @staticmethod
    def _lit_line(board) -> bool:
        """Blitz: a full row or column on screen is a line still being cleared (a settled
        board never has one). Gem mode's clear animation is slow: 5 of the 12 "board differs"
        alarms in the 22:51/22:55 games were reads with the cleared line still lit, and the
        next plan was then made from that stale board."""
        return V.L.name == "blue8" and bool(board.all(0).any() or board.all(1).any())

    def _save_score_crop(self, img) -> None:
        """Blitz: timer, score and Streak Bar at the start of every tray (frames/score, named by
        time, mode, moves, streak and lines so far), to pin down the exact streak scoring from
        a whole game. The Streak Bar has 6 parts and the 22:44 game's 40000 streak points were
        exactly its 4 streaks of 6+ clears - whether a 12-clear streak fills it twice isn't known."""
        try:
            import cv2
            d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames", "score")
            os.makedirs(d, exist_ok=True)
            k = (f"{time.strftime('%m%d_%H%M%S')}{int(time.time() * 10) % 10}_{self.bmode}"
                 f"_m{self.moves:03d}_s{self.streak:02d}_l{self.lines:03d}.jpg")
            # the whole screen (board and tray too): the 08:44 game ended "no more moves" with a
            # half-empty board as the bot read it, and only the score strip had been kept
            cv2.imwrite(os.path.join(d, k), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            self.score_saved = getattr(self, "score_saved", 0) + 1
            if self.score_saved % 50 == 0:                  # keep the newest 900 (~25 games)
                for f in sorted(os.listdir(d))[:-900]:
                    os.remove(os.path.join(d, f))
        except Exception:  # noqa: BLE001 - only a record; never stop the game for it
            pass

    def _record_loop(self) -> None:
        """Blitz: keep the last ~20 s of the screen (5 a second, small JPEGs in memory) so the
        moments before a game ends can be looked at afterwards (see _dump_rec)."""
        import collections
        import cv2
        self.rec = collections.deque(maxlen=100)
        last = -1
        while self.running:
            try:
                if V.L.name == "blue8":
                    fid, img = self.frame_fn()
                    if img is not None and fid != last:
                        last = fid
                        small = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2))
                        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                        if ok:
                            self.rec.append((time.time(), buf.tobytes()))
            except Exception:  # noqa: BLE001 - only a record; never stop the game for it
                pass
            time.sleep(0.2)

    def _dump_rec(self, why: str) -> None:
        """Write the recorded seconds to frames/replay/<time>_<why>/ (newest 15 kept)."""
        try:
            rec = list(getattr(self, "rec", ()))
            if not rec:
                return
            base = os.path.join(HERE, "frames", "replay")
            d = os.path.join(base, f"{time.strftime('%m%d_%H%M%S')}_{why}")
            os.makedirs(d, exist_ok=True)
            for i, (t, data) in enumerate(rec):
                ms = int((t % 1) * 1000)
                with open(os.path.join(d, f"{i:03d}_{time.strftime('%H%M%S', time.localtime(t))}_{ms:03d}.jpg"), "wb") as f:
                    f.write(data)
            for old in sorted(os.listdir(base))[:-15]:
                import shutil
                shutil.rmtree(os.path.join(base, old), ignore_errors=True)
            self.log(f"  saved the last {len(rec) // 5} s of the screen to frames/replay")
        except Exception as e:  # noqa: BLE001
            self.log(f"  (couldn't save the replay: {e})")

    def _blitz_setup(self, st) -> None:
        """Blitz: pick the rules for this game's mode, and in gem mode tell the solver which
        gems on the board and in the tray a goal still needs."""
        img = st.img
        solver.GEMS, self.gem_note = None, ""
        if self.bmode != "gem":
            solver.set_rules("blue8", self.misses)
            return
        solver.set_rules("blue8_gem", self.misses)
        gval = solver.POINTS.get("gem", 0.0)
        if img is None:
            return
        try:
            goals = V.gem_goals(img)
            need = [h for h, done in goals if not done]
            if not need:
                self.gem_note = f"goals {[round(h) for h, _ in goals]} all done" if goals else "goals unread"
                return
            if not gval:                              # not chasing gems: just log the goals left
                self.gem_note = f"goals left {[round(h) for h in need]} of {[round(h) for h, _ in goals]}"
                return

            def needed(h):
                # nearest goal colour (orange 8 and red 175 are only 13 apart), and not done yet
                g = min(goals, key=lambda gd: V.hue_gap(h, gd[0]))
                return V.hue_gap(h, g[0]) <= 10 and not g[1]

            on_board = V.gem_board(img)
            n = st.board.shape[1]
            gmask = 0
            for (r, c), h in on_board.items():
                if needed(h) and st.board[r, c]:
                    gmask |= 1 << (n * r + c)
            tray = V.gem_tray(img, st.pieces)
            pg = [tuple(rc for rc, h in d.items() if needed(h)) for d in tray]
            solver.GEMS = (gmask, pg, gval)
            self.gem_note = (f"need {[round(h) for h in need]} gems board {bin(gmask).count('1')}/{len(on_board)} "
                             f"tray {[len(p) for p in pg]}")
        except Exception as e:  # noqa: BLE001 - a bad gem read must never stop the game
            solver.GEMS = None
            self.gem_note = f"gem read failed: {e!r}"

    def _glide(self, a: tuple, b: tuple, n: int = 10) -> None:
        """Move the finger from a to b in a fixed time, by the clock: some games move
        the piece further for a faster finger, so the drag must take the same time
        however busy the PC is (the app window competes with the bot for the CPU)."""
        # longer = smoother swipe; the Speed slider stretches it (10 = 0.018 s/step, 1 = 0.045 s/step)
        if V.L.name == "space6":                         # Legends: the piece follows the finger 1:1, so speed does not change where it lands
            dur = 0.18 + 0.20 * self.slow
        elif V.L.name in ("blue8", "dark8", "purple6"):   # (dark8 / purple6 measured at the same 0.3 s swipe)
            dur = 0.30 + 0.20 * self.slow          # measured: 0.3 s swipes land within 8 px, faster ones scatter
        else:
            # Triumph Practice at the quickest level: 0.12 s swipes (a miss steps back to 0.16 s)
            tri = 0.012 if (self.practice and self.tri_level == 0 and self.slow == 0) else 0.016
            dur = n * (tri if V.L.name == "triumph" else 0.018 + 0.027 * self.slow)
        t0 = time.perf_counter()
        while True:
            t = min(1.0, (time.perf_counter() - t0) / dur)
            e = t * t * (3 - 2 * t)        # ease in/out so the end point is held steady
            touch.post({"type": "contact", "x": self._nx(a[0] + (b[0] - a[0]) * e),
                        "y": self._ny(a[1] + (b[1] - a[1]) * e)})
            if t >= 1.0:
                break
            time.sleep(0.004)

    def _find_held(self, img, base, piece: V.Piece, near: tuple):
        """Centre of the held piece as the game draws it (board-size blocks), or None.
        Only counts bright change on the board, so a dark "landing preview" is ignored."""
        import cv2
        L = V.L
        img = V.normalize(img).astype(np.int16)
        changed = np.abs(img - base).sum(2) > 50
        if L.bright is not None:
            changed &= img.sum(2) > (L.board_bright or L.bright)   # held blocks are bright; ignore the dark landing shadow
        elif L.empty is not None:
            bright = img.sum(2) > sum(L.empty) + 150
            on_board = np.zeros(changed.shape, bool)
            on_board[int(L.by0):int(L.by1), int(L.bx0):int(L.bx1)] = True
            changed &= bright | ~on_board
        changed[L.tray[0]:, :] = False
        m = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        n, _, stt, _ = cv2.connectedComponentsWithStats(m)
        pw, ph = piece.cols * L.cw, piece.rows * L.ch
        best = None
        for i in range(1, n):
            x, y, w, h, a = stt[i]
            if abs(w - pw) < 0.4 * L.cw and abs(h - ph) < 0.4 * L.ch:
                c = (x + w / 2, y + h / 2)
                dist = abs(c[0] - near[0]) + abs(c[1] - near[1])
                if best is None or dist < best[0]:
                    best = (dist, c)
        return None if best is None else best[1]

    def _settled(self, base, piece: V.Piece, near: tuple, timeout: float = 0.7):
        """Where the held piece ends up once it stops moving. Some games let the
        piece trail behind the finger and catch up, so a single early look lies."""
        t0 = time.monotonic()
        last, last_id = None, -1
        while time.monotonic() - t0 < timeout:
            fid, img = self.frame_fn()
            if fid == last_id or img is None:
                time.sleep(0.01)
                continue
            last_id = fid
            s = self._find_held(img, base, piece, near)
            if s is not None and last is not None and abs(s[0] - last[0]) < 3 and abs(s[1] - last[1]) < 3:
                return s
            last = s if s is not None else last
            time.sleep(0.03)
        return last

    def _calibrate(self, piece: V.Piece) -> Optional[dict]:
        """Measure how this game moves a held piece (games in V.MEASURE: no hand-measured
        model yet, and learning from the bot's own drops fitted nonsense twice - 0.55x and
        0.66x where the truth was 1.2-1.3x). Picks the piece up, holds the finger at a few
        spots for 0.35 s each, finds the drawn piece against the frame from before, then
        puts it back in the tray. ~5 s, once per game layout (saved in dragmaps.json)."""
        import cv2
        L = V.L
        gx, gy = piece.grab
        _, base = self.frame_fn()
        base = V.normalize(base).astype(np.int32)
        pw, ph = piece.cols * L.cw, piece.rows * L.ch

        def held():
            _, img = self.frame_fn()
            img = V.normalize(img).astype(np.int32)
            # only the piece's own coloured blocks: the space game draws a white outline box
            # (where it would land) next to the held piece, and counting it made the piece look
            # the wrong size, so every look was thrown away (12-09 06:52)
            d = ((np.abs(img - base).sum(2) > 90) & (img.max(2) - img.min(2) > 110)).astype(np.uint8)
            d[int(L.tray[0]) - 10:] = 0
            d[:max(0, int(L.by0) - 60)] = 0            # the score bar above changes too
            d = cv2.morphologyEx(d, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            d = cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            n, _, st, _ = cv2.connectedComponentsWithStats(d)
            best = None
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if x < 8 or x + w > V.FW - 8:
                    continue                               # pushed against the screen edge: not where the aim put it
                if abs(w - pw) < 0.3 * L.cw and abs(h - ph) < 0.3 * L.ch and (best is None or a > best[2]):
                    best = (x + w / 2, y + h / 2, a)
            return best

        touch.post({"type": "contact", "x": self._nx(gx), "y": self._ny(gy)})
        time.sleep(0.1)
        cur, ys, xs = (gx, gy), [], []
        spots = [(0, -60), (0, -150), (0, -250), (0, -350), (0, -450), (-120, -300), (120, -300), (0, -300)]
        for dx, dy in spots:
            nxt = (gx + dx, gy + dy)
            if not (5 < nxt[0] < V.FW - 5 and 5 < nxt[1] < V.FH - 5):
                continue
            self._glide(cur, nxt)
            cur = nxt
            time.sleep(0.35)
            h = held()
            if h is None:
                continue
            if dx == 0:
                ys.append((dy, h[1] - gy, h[0] - gx))
            else:
                xs.append((dx, h[0] - gx))
        self._glide(cur, (gx, gy))
        time.sleep(0.1)
        touch.post({"type": "release", "x": self._nx(gx), "y": self._ny(gy)})
        time.sleep(0.4)
        if len(ys) < 3:
            self.log(f"  aim measurement failed (saw the piece {len(ys)} times) - steering by sight")
            return None
        ys.sort(reverse=True)                      # finger moves 0 -> up (more negative)
        x0 = float(np.median([p for *_, p in ys]))   # sideways offset with the finger straight up
        kx = float(np.median([(px - x0) / dx for dx, px in xs])) if xs else 1.0
        if not 0.6 < kx < 3.0:
            kx = 1.0
        m = {"k": 1.0, "c": 0.0, "lift_x": x0, "lift_y": ys[0][1], "measured_rows": piece.rows,
             "tx": [(0, x0), (-120, x0 - 120 * kx), (-240, x0 - 240 * kx)],
             "ty": [(float(dy), float(py)) for dy, py, _ in ys]}
        # the table needs piece moves that keep going up as the finger does
        if any(b[1] >= a[1] for a, b in zip(m["ty"], m["ty"][1:])):
            self.log(f"  aim measurement looked wrong ({m['ty']}) - steering by sight")
            return None
        maps = _load_dragmaps()
        maps[L.key] = m
        json.dump(maps, open(DRAGMAPS, "w"), indent=1)
        self.log(f"  measured the aim: sideways x{kx:.2f}, up {m['ty']}")
        return m

    def _model(self) -> dict:
        L = V.L
        if L.name in V.MEASURE and L.drag is None:
            L.drag = _load_dragmaps().get(L.key)
        if L.name not in V.FIXED and not DRAG_OBS.get(L.key):
            # first move since the app started: use the aim learned on this phone before, if any
            saved = _load_dragmaps().get(L.key)
            if saved:
                L.drag = saved
        if L.drag is None:
            L.drag = {"k": 1.0, "c": 0.0, "lift_x": 0.0, "lift_y": -2.0 * L.ch}
        return L.drag

    def _learn(self, d: tuple, D: tuple) -> None:
        """Refit the drag model from where pieces actually ended up (last 30 moves)."""
        L = V.L
        obs = DRAG_OBS.setdefault(L.key, [])
        obs.append((d[0], d[1], D[0], D[1]))
        del obs[:-30]
        if len(obs) < 3:
            return
        def fit(quad):
            A, b = [], []
            for dx, dy, Dx, Dy in obs:
                A.append([1, 0, dx] + ([dx * abs(dx)] if quad else [])); b.append(Dx)
                A.append([0, 1, dy] + ([dy * abs(dy)] if quad else [])); b.append(Dy)
            sol, *_ = np.linalg.lstsq(np.array(A, float), np.array(b, float), rcond=None)
            return sol[0], sol[1], sol[2], (sol[3] if quad else 0.0)
        lx, ly, k, c = fit(len(obs) >= 8)          # only fit the speed-up curve with enough data
        if c < 0:                                  # a "slows down" curve is noise and breaks _inv: go straight-line
            lx, ly, k, c = fit(False)
        if np.isfinite([lx, ly, k, c]).all() and 0.5 < k < 2.5 and c >= 0:
            L.drag = {"k": float(k), "c": float(c), "lift_x": float(lx), "lift_y": float(ly)}
            if len(obs) >= 3 and len(obs) % 3 == 0:
                maps = _load_dragmaps()
                maps[L.key] = L.drag
                json.dump(maps, open(DRAGMAPS, "w"), indent=1)

    def drag(self, piece: V.Piece, R: int, C: int) -> None:
        """Move the piece to its spot: aim with the drag model, look where the game
        actually draws it, nudge it onto the target (up to 3 times), then drop."""
        L = V.L
        if L.name in V.MEASURE and not (L.drag and "ty" in L.drag):
            saved = _load_dragmaps().get(L.key)
            tried = self.__dict__.setdefault("calib_tried", set())
            if saved and "ty" in saved:
                L.drag = saved
            elif L.key not in tried and 0.3 * V.FW < piece.grab[0] < 0.7 * V.FW:
                # (measured with a middle-tray piece: a side piece held at full size gets pushed
                # against the screen edge, which reads as a wrong aim)
                tried.add(L.key)                       # once per run: a failed try steers by sight
                got = self._calibrate(piece)
                if got:
                    L.drag = got
        m = self._model()
        cx = L.bx0 + (C + piece.cols / 2) * L.cw
        cy = L.by0 + (R + piece.rows / 2) * L.ch
        if m.get("bottom"):
            # the game holds the piece by its bottom edge (taller pieces sit higher above the
            # finger); the table was measured with a 1-row piece, so aim that row's centre
            cy += (piece.rows - 1) * L.ch / 2
        gx, gy = piece.grab
        _, base = self.frame_fn()
        base = V.normalize(base).astype(np.int16)
        touch.post({"type": "contact", "x": self._nx(gx), "y": self._ny(gy)})
        time.sleep(0.05)
        obs = DRAG_OBS.setdefault(L.key, [])
        if L.name not in V.FIXED and len(obs) < 5 and L.key not in _load_dragmaps():
            # New game, model not learned yet: steer the piece in by sight. Small
            # first move (the piece stays on screen), then repeatedly: look where
            # it is, measure how far it moves per finger pixel, correct.
            f = (gx + 0.25 * (cx - gx), gy - 0.10 * (L.by1 - L.by0))
            self._glide((gx, gy), f, 4)
            kx = ky = 1.3
            prev = None
            for _ in range(5):
                s = self._settled(base, piece, (f[0], f[1] - 2.5 * L.ch))
                if s is None:
                    break
                self._learn((f[0] - gx, f[1] - gy), (s[0] - gx, s[1] - gy))
                if prev is not None:
                    (pf, ps) = prev
                    if abs(f[0] - pf[0]) > 15:
                        kx = min(3.0, max(0.6, (s[0] - ps[0]) / (f[0] - pf[0])))
                    if abs(f[1] - pf[1]) > 15:
                        ky = min(3.0, max(0.6, (s[1] - ps[1]) / (f[1] - pf[1])))
                ex, ey = cx - s[0], cy - s[1]
                if abs(ex) < 0.15 * L.cw and abs(ey) < 0.15 * L.ch:
                    break
                prev = (f, s)
                nf = (f[0] + ex / kx, f[1] + ey / ky)
                self._glide(f, nf, 5)
                f = nf
            time.sleep(0.05)
            touch.post({"type": "release", "x": self._nx(f[0]), "y": self._ny(f[1])})
            return
        fx, fy = finger_for(cx, cy, piece.grab, m)
        # (a look-and-nudge before letting go was tried on thrillz 12-09..12-11: it often lost
        # sight of the held piece, once "corrected" a block 122 px off, and doubled the drag time.
        # The misses it was meant for were really the tray misreading a 5-long bar - fixed in
        # bp_vision - so thrillz drops on the measured aim like sky8.)
        self._glide((gx, gy), (fx, fy), 10 if L.name in V.FIXED else self.drag_steps)
        # once the model has landed pieces accurately a few times, stop checking
        errs = self.drag_err.setdefault(L.key, [])
        # games without a measured model always take one look before letting go (a couple
        # of frames): dropping blind is what caused the over/undershoots
        trusted = L.name in V.FIXED
        for attempt in range(3):
            if trusted:
                # let a trailing piece catch up with the finger before letting go
                time.sleep(0.04 if (L.name == "triumph" and self.practice and self.tri_level == 0)
                           else 0.06 if L.name == "space6" else 0.15 if L.name in ("blue8", "dark8", "purple6")
                           else 0.07 if L.name in V.FIXED else 0.2)
                break
            seen = self._settled(base, piece, (cx, cy))
            if seen is None:
                break
            self._learn((fx - gx, fy - gy), (seen[0] - gx, seen[1] - gy))
            ex, ey = cx - seen[0], cy - seen[1]
            if attempt == 0:
                errs.append(max(abs(ex) / L.cw, abs(ey) / L.ch))
            if abs(ex) < 0.2 * L.cw and abs(ey) < 0.2 * L.ch:
                break                                  # snaps to the right cell: let go now
            k_eff = m["k"] + 2 * m["c"] * max(abs(fx - gx), abs(fy - gy))
            nfx, nfy = fx + ex / k_eff, fy + ey / k_eff
            self._glide((fx, fy), (nfx, nfy), 5)
            fx, fy = nfx, nfy
            m = self._model()
        touch.post({"type": "release", "x": self._nx(fx), "y": self._ny(fy)})

    def _thz_slower(self) -> None:
        """Thrillz: a piece of a tray that used the short pause didn't land - go one level safer."""
        if V.L.name == "thrillz" and self.thz_gap_used and self.thz_level < 2 and self.moves_at_tray > 0:
            self.thz_level += 1
            self.log(f"  a piece grabbed after the short pause went wrong - thrillz speed level "
                     f"{self.thz_level} ({'waiting out line clears' if self.thz_level == 1 else 'waiting for every drop'})")

    def _tri_slower(self, n_plan: int) -> None:
        """Triumph Practice: a tray of 2+ pieces didn't land as planned - go one level safer."""
        if V.L.name == "triumph" and self.tri_level < 3 and self.moves_at_tray > 0 and (n_plan > 1 or self.tri_level == 0):
            self.tri_level += 1
            what = {1: "normal swipes and tray waits", 2: "0.12 s between pieces", 3: "waiting for every drop"}
            self.log(f"  a piece didn't land right - practice speed level {self.tri_level} ({what[self.tri_level]})")

    @staticmethod
    def _nx(x: float) -> int:
        return max(0, min(65535, round(x / V.FW * 65535)))

    @staticmethod
    def _ny(y: float) -> int:
        return max(0, min(65535, round(y / V.FH * 65535)))

    # ------------------------------------------------------------------
    def step(self) -> bool:
        """Read the board once, plan every piece in the tray, and place them all back
        to back (the bot already knows what the board looks like after each move,
        so it doesn't stop to look). Returns False when there's nothing to do."""
        T = [time.monotonic()]
        fast = V.L.name in V.FIXED
        # the check after the last tray already read a settled board: reuse it
        st, self.next_state = self.next_state, None
        settled = st is not None                       # already read as steady after the last tray
        if st is None:
            st = self.stable_state(hold=0.06 if fast else 0.12)
        if st is None:
            return False
        self.watching = False                          # a board is up: from here on the bot touches
        T.append(time.monotonic())
        # a brand-new tray slides in and the game ignores touches until it lands:
        # give fresh pieces a moment (a lost tray costs far more than this)
        tray = tuple((p.slot, p.cells) for p in st.pieces)
        # Outskill: just after a whole tray went down the next one is still sliding in, and a
        # read then can catch one half-drawn piece (19:43:18: a 2x2 read at an odd offset was
        # dragged for nothing, ~1.5 s lost). Fewer than 3 pieces, or a piece that doesn't start
        # at row 0 / col 0: wait for the tray to land and read again.
        # (purple6 slides its new tray in from the right the same way)
        if (V.L.name in ("dark8", "purple6") and self.tray_emptied and self.rot_last is None
                and (len(st.pieces) < 3 or any(min(r for r, _ in p.cells) or min(c for _, c in p.cells)
                                               for p in st.pieces))):
            time.sleep(self.tray_wait)
            st = self.stable_state(hold=0.05, expect=solver.to_bits(st.board)) or st
            tray = tuple((p.slot, p.cells) for p in st.pieces)
        self.tray_emptied = False
        # (a tray that changed because the bot just turned a piece isn't a new tray)
        tri_quick = V.L.name == "triumph" and self.practice and self.tri_level == 0 and settled
        if len(st.pieces) >= 2 and tray != self.last_tray and self.rot_last is None and not tri_quick:
            # (Triumph Practice at the quickest level skips this: the reading left over from the
            # last tray already held steady with the new pieces in it)
            time.sleep(self.tray_wait if fast else 0.15)
            st = self.stable_state(hold=0.05 if fast else 0.08, expect=solver.to_bits(st.board)) or st
        T.append(time.monotonic())
        self.last_tray = tuple((p.slot, p.cells) for p in st.pieces)
        if V.L.name != "triumph":
            st.dots = self.sim_dots
        if V.L.name == "triumph":
            # (only Practice games get here) the look-ahead planner picked by simulation
            solver.set_rules("triumph_practice")
        else:
            solver.set_rules(V.L.name, self.misses)
        bits = solver.to_bits(st.board)
        solver.GEMS = None
        if V.L.name == "blue8":
            if st.img is not None:
                # Blitz has a streak mode and a gem mode (read from the strip above the board).
                # Mid-game it only switches after 3 trays in a row say so, so a popup over the
                # strip can't flip it; a new game right after the last one still gets switched.
                mode = V.blitz_mode(st.img)
                self.bmode_odd = 0 if mode == self.bmode else getattr(self, "bmode_odd", 0) + 1
                if mode != self.bmode and (self.bmode is None or self.moves == 0 or self.bmode_odd >= 3):
                    self.bmode, self.bmode_odd = mode, 0
                    self.log(f"Blitz {mode} mode")
                self._save_score_crop(st.img)
            self._blitz_setup(st)
        if st.dots == 0:
            self.streak = 0
        key = (bits, tuple(p.cells for p in st.pieces))
        if key != self.fail_key:
            self.fail_key, self.avoid = key, set()
        mv = solver.best_move(bits, [p.cells for p in st.pieces], dots=st.dots, streak=self.streak,
                              avoid=self.avoid, beam=20 if fast else 40)
        solver.GEMS = None                             # (turned-piece tries below don't know gems)
        # "Tap to rotate" games: turn a piece first when that gives a clearly better plan
        # (the solver still returns a partial plan when not every piece fits as shown, so
        # waiting for "nothing fits" before rotating was too late to save the board)
        if self.rot_last is not None:
            # last tap didn't turn that piece (some pieces, e.g. gem pieces, can't rotate)
            slot, cells = self.rot_last
            if any(p.slot == slot and p.cells == cells for p in st.pieces):
                self.no_rotate.add(slot)
            self.rot_last = None
        if st.rotate and self.rot_taps < 6:            # only when the game says "Tap to rotate"
            i = self._better_rotation(st, bits, mv)
            if i is not None:
                self.rot_taps += 1
                self.rot_last = (st.pieces[i].slot, st.pieces[i].cells)
                self.log(f"rotating the piece in slot {st.pieces[i].slot + 1} for a better fit")
                self.tap(st.pieces[i].grab)
                time.sleep(0.2)                        # let the turn start (the re-read waits for it to finish)
                return True                            # re-read the tray and plan again
        if mv is None:
            if self._rotate_to_fit(st, bits):
                return True                            # re-read: the turned piece is planned next step
            self.log("no piece fits")
            if getattr(self, "nofit_key", None) != key:
                self.nofit_key = key                       # once per board: keep the frame it ended on
                self._save_fail(self.frame_fn()[1], st, ())
            time.sleep(0.5)
            return False
        T.append(time.monotonic())
        plan = mv[3]
        # (thrillz too: its first piece of the 19:56 game didn't land - the game wasn't taking
        # touches yet - and the miss was blamed on the speed level)
        if V.L.name in ("blue8", "thrillz") and self.moves == 0 and len(plan) > 1:
            # Blitz opens with a 3-2-1 countdown that ignores drags (the 22:44 game lost its first
            # tray that way and then planned around the "failed" spot): play one piece, check it
            # went down, then plan the rest
            plan = plan[:1]
        # full record of what the bot saw and chose, so a game can be replayed exactly
        # (Outskill and Blitz both; Blitz's slipped drops are checked against these)
        self.log(f"  saw {solver.show(bits).replace(chr(10), '/')} dots {st.dots} streak {self.streak} "
                 f"tray {[p.cells for p in st.pieces]} plan {plan}" + (f" {self.gem_note}" if self.gem_note else ""))
        board = bits
        t0 = time.monotonic()
        saved = (self.moves, self.lines, self.streak, self.sim_dots, self.best_streak)
        _, plan_img = self.frame_fn()
        quick = False                                  # a piece went down mid-clear-animation
        self.thz_gap_used = False                      # thrillz: a piece was grabbed after the short pause
        self.moves_at_tray = self.moves                # (a game's first tray never counts against the speed)
        for idx, (R, C) in plan:
            piece = st.pieces[idx]
            m = solver.piece_mask(piece.cells, R, C)
            if m & board:
                break                                  # plan no longer fits (shouldn't happen)
            board, n = solver.place(board, m)
            self.last_plan = (piece, (R, C))
            self.drag(piece, R, C)
            time.sleep(0.8 * self.slow)            # Speed slider
            if n:
                self.streak += 1
            elif self.sim_dots <= 1:
                self.streak = 0
            self.sim_dots = solver.STREAK_DOTS if n else max(0, self.sim_dots - 1)
            self.best_streak = max(self.best_streak, self.streak)
            self.moves += 1
            self.lines += n
            time.sleep(self.drop_wait if fast else (0.10 if n else 0.05))   # let the drop register
            if V.L.name == "thrillz" and (idx, (R, C)) != plan[-1]:
                # Thrillz ignores a grab that comes right after a drop: 5 pieces in its first game
                # (12-09) stayed in the tray, every one the 2nd/3rd of a tray, picked up 0.03 s
                # after the last drop. Waiting until the board shows the drop fixed that but cost
                # ~0.5 s a piece (~1 s of a 3.5 s tray). Speed levels (12-11): 0 = a fixed 0.12 s
                # pause, 1 = that but wait out line clears, 2 = always wait for the board. A tray
                # whose piece didn't land steps one level slower for the rest of the session.
                if self.thz_level == 0 or (self.thz_level == 1 and not n):
                    self.thz_gap_used = True
                    time.sleep(0.12)
                else:
                    t_end = time.monotonic() + 1.2
                    while time.monotonic() < t_end and self.running:
                        s = self._read()
                        if s.in_game and not s.unsure and solver.to_bits(s.board) == board:
                            break
                        time.sleep(0.02)
                    time.sleep(0.08)
            elif V.L.name == "triumph" and (idx, (R, C)) != plan[-1]:
                # Triumph Practice: the next piece goes after a short gap; a line clear (the game
                # ignores drags while it plays) or speed level 2 waits for the board to show the drop.
                # A tray whose pieces didn't land right steps one level slower (_tri_slower).
                if not n and self.tri_level < 3:
                    time.sleep(0.12 if self.tri_level == 2 else 0.0)
                else:
                    t_end = time.monotonic() + 1.2
                    while time.monotonic() < t_end and self.running:
                        s = self._read()
                        if s.in_game and not s.unsure and solver.to_bits(s.board) == board:
                            break
                        time.sleep(0.02)
                    time.sleep(0.03 if self.tri_level == 0 else 0.05)
            elif n and (idx, (R, C)) != plan[-1] and V.L.name == "space6" and self.space_fast:
                quick = True
            elif n and (idx, (R, C)) != plan[-1]:
                # the game ignores drags while a line-clear animation plays: the next piece
                # used to "drop" into nothing (most of the board-differs-from-plan cases).
                # Wait until the screen shows the cleared board, then go on.
                t_end = time.monotonic() + 1.2
                while time.monotonic() < t_end and self.running:
                    s = self._read()
                    if s.in_game and not s.unsure and solver.to_bits(s.board) == board:
                        break
                    time.sleep(0.03)
                time.sleep(0.05)
        self.rot_taps = 0
        self.no_rotate = set()
        self.tray_emptied = len(plan) == len(st.pieces)
        T.append(time.monotonic())
        # check the first move really went down; if not, plan around it next time
        after = self.stable_state(timeout=2.0, hold=0.06 if fast else 0.12, expect=board)
        T.append(time.monotonic())
        d = [b - a for a, b in zip(T, T[1:])]
        self.log(f"placed {len(plan)} of {len(st.pieces)} (moves {self.moves}, lines {self.lines}, streak {self.streak})  "
                 f"read {d[0]:.2f} newtray {d[1]:.2f} plan {d[2]:.2f} drag {d[3]:.2f} settle {d[4]:.2f}")
        same = after is not None and solver.to_bits(after.board) == bits
        if same and V.L.name == "dark8" and board == bits:
            # Outskill: three pieces that fill and clear the same lines leave the board exactly
            # as it was, which looked like "nothing went down" (all 4 alarms in two games were
            # this) and undid the move/streak counts. The tray tells: fresh pieces = they went down.
            same = tuple((p.slot, p.cells) for p in after.pieces) == tuple((p.slot, p.cells) for p in st.pieces)
        if same:
            self.moves, self.lines, self.streak, self.sim_dots, self.best_streak = saved
            self.stuck += 1
            if V.L.name in ("blue8", "thrillz") and saved[0] == 0 and self.stuck < 4:
                # first move of a Blitz game: most likely the countdown is still on - same plan again
                self.log("  first piece didn't go down (countdown?) - trying again")
                time.sleep(0.4)
                return True
            if quick:
                self.space_fast = False
                self.log("  a piece dropped during a clear didn't land - waiting for clears again")
            self._thz_slower()
            self._tri_slower(len(plan))
            self.avoid.add(plan[0])
            self.log("  pieces didn't go down - trying other spots")
            self._save_fail(plan_img, st, plan)
            if self.stuck >= 6:
                time.sleep(2)
                return False
        else:
            self.stuck = 0
            if after is not None and not after.unsure:
                got = solver.to_bits(after.board)
                if got != board:
                    self.misplaced += 1
                    if quick:
                        self.space_fast = False
                        self.log("  a piece dropped during a clear went wrong - waiting for clears again")
                    self._thz_slower()
                    self._tri_slower(len(plan))
                    self.log(f"  board differs from plan in {bin(got ^ board).count('1')} cells "
                             f"({self.misplaced} this session) - saved to frames/misplaced")
                    try:
                        import cv2
                        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames", "misplaced")
                        os.makedirs(d, exist_ok=True)
                        k = f"{time.strftime('%H%M%S')}_{self.moves:03d}"
                        cv2.imwrite(os.path.join(d, k + "_before.png"), plan_img)
                        _, now_img = self.frame_fn()
                        if now_img is not None:
                            cv2.imwrite(os.path.join(d, k + "_after.png"), now_img)
                        with open(os.path.join(d, k + ".txt"), "w") as f:
                            f.write(f"before\n{solver.show(bits)}\nplan {[(st.pieces[i].cells, rc) for i, rc in plan]}\n"
                                    f"expected\n{solver.show(board)}\ngot\n{solver.show(got)}\n")
                    except Exception as e:
                        self.log(f"  (couldn't save it: {e})")
            # this settled reading is the next step's starting point: no need to read again
            if after is not None and after.pieces:
                self.next_state = after
        return True

    def _better_rotation(self, st, bits, mv) -> Optional[int]:
        """Would turning one tray piece give a clearly better plan? Returns the index of
        the piece to tap once, or None. The tray is read again after each tap, so the
        game's turning direction doesn't matter: it keeps tapping until the best way round."""
        def turn(cells):
            mr = max(r for r, _ in cells)
            return tuple(sorted((c, mr - r) for r, c in cells))

        base = mv[2] if mv is not None else float("-inf")
        cur = [tuple(sorted(p.cells)) for p in st.pieces]
        best = None
        for i, cells in enumerate(cur):
            if st.pieces[i].slot in self.no_rotate:
                continue
            seen, t = {cells}, cells
            for _ in range(3):
                t = turn(t)
                if t in seen:
                    break                              # symmetric: no new way round
                seen.add(t)
                r = solver.best_move(bits, cur[:i] + [t] + cur[i + 1:], dots=st.dots,
                                     streak=self.streak, beam=10)
                if r is not None and r[2] > base + 15 and (best is None or r[2] > best[0]):
                    best = (r[2], i)
        return None if best is None else best[1]

    def _save_fail(self, img, st, plan) -> None:
        """Keep the frame a failed plan was made from (last 10), for checking later."""
        try:
            import cv2
            if img is None:
                return
            d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frames", "fails")
            os.makedirs(d, exist_ok=True)
            # named by time and board (fail0-9 restarted at 0 each run and overwrote the
            # last game's final screen); the oldest go past 40 saved
            k = f"{time.strftime('%m%d_%H%M%S')}_{V.L.name}"
            cv2.imwrite(os.path.join(d, k + ".png"), img)
            old = sorted(f for f in os.listdir(d) if f.endswith(".png"))
            for f in old[:-40]:
                for ext in (".png", ".txt"):
                    try:
                        os.remove(os.path.join(d, f[:-4] + ext))
                    except OSError:
                        pass
            with open(os.path.join(d, k + ".txt"), "w") as f:
                f.write(f"board {V.L.name}\nmini {V.L.mini}\nplan {plan}\n")
                f.write(f"pieces {[(p.slot, p.cells) for p in st.pieces]}\n")
                f.write(solver.show(solver.to_bits(st.board)) + "\n")
        except Exception as e:
            self.log(f"  (couldn't save fail frame: {e})")

    def step_one(self) -> bool:
        """One move. Returns False when there is nothing to do (game over / no board)."""
        st = self.stable_state()
        if st is None:
            return False
        self.watching = False
        if V.L.name != "triumph":
            st.dots = self.sim_dots               # no streak meter on screen: track it ourselves
        solver.set_rules(V.L.name, self.misses)
        bits = solver.to_bits(st.board)
        if self.debug_dir:
            _, img = self.frame_fn()
            if img is not None:
                self.score_crops.append((self.moves, st.dots, V.normalize(img)[150:225, 150:440].copy()))
        if st.dots == 0:
            self.streak = 0                       # dots ran out: the streak is over
        key = (bits, tuple(p.cells for p in st.pieces))
        if key != self.fail_key:
            self.fail_key, self.avoid = key, set()
        mv = solver.best_move(bits, [p.cells for p in st.pieces], dots=st.dots, streak=self.streak,
                              avoid=self.avoid)
        if mv is None:
            self.log(f"no piece fits - pieces {[(p.slot, p.rows, p.cols) for p in st.pieces]} filled {int(st.board.sum())}")
            if self.debug_dir:
                import cv2; cv2.imwrite(os.path.join(self.debug_dir, "nofit.png"), self.frame_fn()[1])
            time.sleep(1.0)
            return False
        idx, (R, C), score, _ = mv
        piece = st.pieces[idx]
        m = solver.piece_mask(piece.cells, R, C)
        expected, n = solver.place(bits, m)
        self.last_plan = (piece, (R, C))
        self.log(f"move {self.moves + 1}: dots {st.dots} slot {piece.slot + 1} {piece.rows}x{piece.cols} -> row {R} col {C}"
                 + (f"  clears {n}" if n else ""))
        self.move_log.append((time.monotonic(), n))
        self.drag(piece, R, C)
        time.sleep(0.8 * self.slow)                # Speed slider
        time.sleep(self.settle + (0.5 if n else 0.0))
        after = self.stable_state(timeout=2.5)
        if after is not None:
            got = solver.to_bits(after.board)
            if got == bits and any(p.cells == piece.cells and p.slot == piece.slot for p in after.pieces):
                # didn't drop: try the next-best move next time instead of the same one
                self.avoid.add((idx, (R, C)))
                self.stuck += 1
                self.log(f"  the piece didn't go down - trying another spot")
                if self.stuck >= 6:
                    self.log("nothing will go down (time up / paused?) - waiting")
                    time.sleep(2)
                    return False
                return True
        # the move went through: update the streak
        if n:
            self.streak += 1
        elif st.dots <= 1:
            self.streak = 0
        self.last_n = n
        self.sim_dots = solver.STREAK_DOTS if n else max(0, self.sim_dots - 1)
        self.best_streak = max(self.best_streak, self.streak)
        if after is not None:
            if got != expected:
                diff = bin(got ^ expected).count("1")
                self.log(f"  board differs from plan in {diff} cells (re-reading)")
                if self.debug_dir:
                    import cv2
                    k = self.moves + 1
                    cv2.imwrite(os.path.join(self.debug_dir, f"m{k:03d}.png"), self.frame_fn()[1])
                    def show(x):
                        return solver.show(x)
                    with open(os.path.join(self.debug_dir, f"m{k:03d}.txt"), "w") as f:
                        f.write(f"before\n{show(bits)}\nplan {piece.cells} at {(R, C)} grab {piece.grab}\n"
                                f"expected\n{show(expected)}\ngot\n{show(got)}\n")
        self.stuck = 0
        self.moves += 1
        self.lines += n
        return True

    def _rotate_to_fit(self, st, bits) -> bool:
        """Games with "Tap to rotate": when nothing fits as shown, find a piece that
        fits after turning and tap it. The tray is read again afterwards, so the
        rotation direction doesn't need to be known (it keeps turning until it fits)."""
        if not st.rotate:                              # only when the game says "Tap to rotate"
            return False

        def turn(cells):
            mr = max(r for r, _ in cells)
            return tuple(sorted((c, mr - r) for r, c in cells))

        for p in st.pieces:
            cells = tuple(sorted(p.cells))
            for k in (1, 2, 3):
                cells = turn(cells)
                if cells == tuple(sorted(p.cells)):
                    break                              # symmetric: turning doesn't help
                if solver.best_move(bits, [cells], dots=st.dots, streak=self.streak, beam=5) is not None:
                    self.log(f"rotating a piece so it fits")
                    self.tap(p.grab)
                    time.sleep(0.4)                    # let the turn animation finish
                    return True
        return False

    def tap(self, xy) -> None:
        x, y = self._nx(xy[0]), self._ny(xy[1])
        touch.post({"type": "contact", "x": x, "y": y})
        time.sleep(0.06)
        touch.post({"type": "release", "x": x, "y": y})

    PRACTICE_GAP = 4.0                    # s from leaving the Practice lobby to the board

    def _note_screen(self, img, now: float) -> None:
        """While no board is up: remember when Triumph's Practice lobby was last seen, and when
        the screen first showed something else after it (another tab, a match screen...)."""
        try:
            if V.practice_lobby(img):
                self.lobby_t, self.away_t = now, None
            elif self.lobby_t is not None and self.away_t is None:
                self.away_t = now
        except Exception:  # noqa: BLE001 - an odd frame just isn't the lobby
            pass

    def _game_started(self, now: float) -> None:
        """A new board came up: it's a Practice game only if it followed the Practice lobby
        straight away (a few seconds of loading). Anything slower or unknown plays as usual."""
        self.practice = (self.lobby_t is not None and now - self.lobby_t < 30
                         and (self.away_t is None or now - self.away_t <= self.PRACTICE_GAP))
        self.lobby_t = self.away_t = None
        if self.practice:
            self.log("practice game - playing whole trays (fast)")

    def wait_for_game(self) -> bool:
        """Wait until a game board is on screen. On the Triumph lobby it can press
        the free Practice Game button for you; otherwise it just waits for you to
        open a game (any Block Party board works)."""
        said = False
        tapped_at = 0.0
        self.watching = True
        while self.running:
            _, img = self.frame_fn()
            now = time.monotonic()
            if img is not None:
                if V.looks_like_game(V.normalize(img)):
                    self._game_started(now)
                    return True
                self._note_screen(img, now)
                if not said:                        # never taps menus on its own: you start games
                    self.log("watching for a game board - open a game on the phone")
                    said = True
                if False:
                    if V.game_over(img):
                        self.tap(V.CONTINUE_BTN)            # GAME OVER -> results screen
                        tapped_at = now
                    elif V.results_screen(img):
                        self.tap(V.RESULTS_TAP)             # "Tap to continue" -> lobby
                        tapped_at = now
                    elif V.practice_lobby(img) and now - tapped_at > 6:
                        self.log("starting a Practice Game")
                        self.tap(V.PRACTICE_BTN)
                        tapped_at = now
                    elif not said:
                        self.log("watching for a game board - open a game on the phone")
                        said = True
            time.sleep(0.3)
        return False

    def leave_results(self) -> None:
        """GAME OVER -> CONTINUE -> results -> back to the lobby (retries taps the
        screens ignore while they animate in)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < 25 and self.running:
            _, img = self.frame_fn()
            if img is None:
                time.sleep(0.3)
                continue
            if V.practice_lobby(img) or V.looks_like_game(V.normalize(img)):
                return
            self.tap(V.CONTINUE_BTN if V.game_over(img) else V.RESULTS_TAP)
            time.sleep(2.0)

    def run(self, games: Optional[int] = None) -> None:
        """Play games until stopped (games=None) or for a set number of games."""
        # Only one bot may play at a time (two would fight over the same pieces).
        import socket
        self._lock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self._lock.bind(("127.0.0.1", 47821))
        except OSError:
            self.log("another Block Party bot is already playing - stop that one first")
            self._lock.close()
            return
        try:
            self._run(games)
        except Exception as e:  # noqa: BLE001 - show it in the app log instead of dying silently
            import traceback
            self.log(f"bot error: {e!r} - press Start again")
            self.log(traceback.format_exc().strip().splitlines()[-3])
        finally:
            self.running = False
            self._lock.close()

    def _watch_dots(self) -> None:
        """Logs every change of the streak dots with a timestamp (for learning the rules)."""
        last = None
        while self.running:
            _, img = self.frame_fn()
            if img is not None:
                d = V.streak_dots(img)
                if d != last:
                    self.dot_log.append((time.monotonic(), d))
                    last = d
            time.sleep(0.1)

    def _run(self, games: int) -> None:
        self.running = True
        self.dot_log = []
        self.move_log = []
        if self.debug_dir:
            threading.Thread(target=self._watch_dots, daemon=True).start()
        threading.Thread(target=self._record_loop, daemon=True).start()
        g = 0
        while self.running and (games is None or g < games):
            if not self.wait_for_game():
                break
            self.moves = self.lines = self.stuck = 0
            self.streak = self.best_streak = self.last_n = 0
            self.sim_dots = 3
            self.bmode = None
            idle = 0
            gone_since, said_gone = None, False
            dumped = False
            while self.running:
                # Triumph: the proven one-move-at-a-time play (scored 14,561), except Practice games,
                # which play whole trays like the other games; other games: plan the tray
                if (self.step_one() if V.L.name == "triumph" and not self.practice else self.step()):
                    idle = 0
                    continue
                idle += 1
                if idle == 3:
                    self.log("can't get a clear read of the board - still trying")
                _, img = self.frame_fn()
                if img is not None and (V.game_over(img) or not V.looks_like_game(V.normalize(img))):
                    # board hidden (animation, popup, score screen): never quit on our own -
                    # keep watching and carry on when a board shows up again, until Stop
                    self.watching = True
                    if img is not None:
                        self._note_screen(img, time.monotonic())
                    if gone_since is None:
                        gone_since = time.monotonic()
                    elif time.monotonic() - gone_since > 3.0 and not said_gone:
                        self.log("board not visible - waiting for it (press Stop to stop)")
                        said_gone = True
                        if self.moves and V.L.name == "blue8" and not dumped:
                            self._dump_rec("ended")       # how the game ended (no more moves, time up...)
                            dumped = True
                    time.sleep(0.2)
                else:
                    if said_gone:
                        if time.monotonic() - gone_since > 10 and self.moves:
                            # gone a while: that was a new game - log the last one, start fresh counts
                            self.log(f"game finished: {self.moves} moves, {self.lines} lines, best streak {self.best_streak}")
                            self.moves = self.lines = self.streak = self.best_streak = 0
                            self.sim_dots = 3
                            self.bmode = None
                            dumped = False
                        if time.monotonic() - gone_since > 10 or self.lobby_t is not None:
                            self._game_started(time.monotonic())   # a new game: Practice or not?
                        self.log("board is back - playing")
                    gone_since, said_gone = None, False
            if self.moves and V.L.name == "blue8" and not dumped:
                self._dump_rec("stopped")                 # Stop pressed mid-game: keep what led up to it
            if self.moves:
                g += 1
                self.log(f"game {g} finished: {self.moves} moves, {self.lines} lines, best streak {self.best_streak}")
            if games is not None and g >= games:
                break
            # back to watching: the next board that shows up gets played
        self.running = False


if __name__ == "__main__":
    import sys
    import phone
    phone.crop_padding = fixed_crop
    from phone import Phone

    ph = Phone()
    ph.start_stream()
    while ph.frame()[1] is None:
        time.sleep(0.1)
    touch.warm()
    p = Player(ph.frame)
    p.debug_dir = os.path.join(HERE, "debug")
    os.makedirs(p.debug_dir, exist_ok=True)
    try:
        p.run(games=int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    finally:
        print(f"done: {p.moves} moves, {p.lines} lines")
        json.dump({"moves": p.move_log, "dots": p.dot_log}, open(os.path.join(p.debug_dir, "timeline.json"), "w"))
        if p.score_crops:
            np.savez_compressed(os.path.join(p.debug_dir, "scores.npz"),
                                idx=np.array([s[0] for s in p.score_crops]),
                                dots=np.array([s[1] for s in p.score_crops]),
                                img=np.stack([s[2] for s in p.score_crops]))
        ph.stop()
