"""Picks where to put the tray pieces on the NxN board (8x8 Triumph, 10x10 others).

Board = int, bit (r*N + c) set when the cell is filled. For the pieces in
the tray it tries every order and every legal spot (all pieces, with a beam to
keep it fast), applies line clears after each placement, and scores the end
board. Returns the best sequence (first move + the whole plan); the bot plays the plan
after every move, so new information (new pieces, combos) is always used.
"""
from __future__ import annotations

from itertools import permutations

N = 0                      # board size; set_size() switches it


def masks_for(cells) -> list:
    """Every legal (mask, (r, c)) position of a piece on an empty board."""
    h = max(r for r, _ in cells) + 1
    w = max(c for _, c in cells) + 1
    out = []
    for R in range(N + 1 - h):
        for C in range(N + 1 - w):
            m = 0
            for r, c in cells:
                m |= 1 << (N * (R + r) + C + c)
            out.append((m, (R, C)))
    return out


# Common tray shapes and how much it matters that each can still go somewhere
# (bigger = harder to fit = matters more). Used by the "place" feature.
_COMMON = (
    ([(0, 0), (0, 1)], 0.5), ([(0, 0), (1, 0)], 0.5),
    ([(0, c) for c in range(3)], 1.0), ([(r, 0) for r in range(3)], 1.0),
    ([(0, c) for c in range(4)], 2.0), ([(r, 0) for r in range(4)], 2.0),
    ([(0, c) for c in range(5)], 3.0), ([(r, 0) for r in range(5)], 3.0),
    ([(0, 0), (0, 1), (1, 0), (1, 1)], 1.5),
    ([(r, c) for r in range(3) for c in range(3)], 4.0),
    ([(r, c) for r in range(2) for c in range(3)], 3.0), ([(r, c) for r in range(3) for c in range(2)], 3.0),
    ([(0, 0), (1, 0), (1, 1)], 1.0), ([(0, 1), (1, 0), (1, 1)], 1.0),
    ([(0, 0), (0, 1), (1, 0)], 1.0), ([(0, 0), (0, 1), (1, 1)], 1.0),
    ([(0, 0), (1, 0), (2, 0), (2, 1)], 2.0), ([(0, 1), (1, 1), (2, 1), (2, 0)], 2.0),
    ([(0, 0), (0, 1), (1, 0), (2, 0)], 2.0), ([(0, 0), (0, 1), (1, 1), (2, 1)], 2.0),
    ([(0, 0), (0, 1), (0, 2), (1, 0)], 2.0), ([(0, 0), (0, 1), (0, 2), (1, 2)], 2.0),
    ([(0, 0), (1, 0), (1, 1), (1, 2)], 2.0), ([(0, 2), (1, 0), (1, 1), (1, 2)], 2.0),
    ([(0, 0), (0, 1), (0, 2), (1, 1)], 2.0), ([(0, 1), (1, 0), (1, 1), (1, 2)], 2.0),
    ([(0, 0), (1, 0), (1, 1), (2, 0)], 2.0), ([(0, 1), (1, 0), (1, 1), (2, 1)], 2.0),
    ([(0, 0), (0, 1), (1, 1), (1, 2)], 2.0), ([(0, 1), (0, 2), (1, 0), (1, 1)], 2.0),
    ([(0, 0), (1, 0), (1, 1), (2, 1)], 2.0), ([(0, 1), (1, 0), (1, 1), (2, 0)], 2.0),
    ([(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)], 3.0), ([(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)], 3.0),
    ([(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)], 3.0), ([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)], 3.0),
)


def set_size(n: int) -> None:
    global N, FULL, ROWS, COLS, LINES, NOT_LEFT, NOT_RIGHT, _BIG, _FITTAB
    if n == N:
        return
    N = n
    FULL = (1 << (n * n)) - 1
    ROWS = [((1 << n) - 1) << (n * r) for r in range(n)]
    COLS = [sum(1 << (n * r + c) for r in range(n)) for c in range(n)]
    LINES = ROWS + COLS
    NOT_LEFT = FULL & ~COLS[0]
    NOT_RIGHT = FULL & ~COLS[n - 1]
    # Shapes the next tray could bring; keeping room for the awkward ones matters.
    _BIG = [masks_for([(r, c) for r in range(3) for c in range(3)]),
            masks_for([(0, c) for c in range(5)]),
            masks_for([(r, 0) for r in range(5)]),
            masks_for([(r, c) for r in range(2) for c in range(3)]),
            masks_for([(r, c) for r in range(3) for c in range(2)])]
    # bitboard fit test per common shape: AND the empty board shifted by each cell's
    # offset; what's left (within the valid origins) are the spots the shape fits
    _FITTAB = []
    for cells, w in _COMMON:
        h = max(r for r, _ in cells) + 1
        wd = max(c for _, c in cells) + 1
        valid = 0
        for R in range(n + 1 - h):
            for C in range(n + 1 - wd):
                valid |= 1 << (n * R + C)
        _FITTAB.append((valid, tuple(n * r + c for r, c in cells), w))


set_size(8)


def to_bits(board) -> int:
    """Also switches the solver to this board's size."""
    n = len(board)
    set_size(n)
    b = 0
    for r in range(n):
        for c in range(n):
            if board[r][c]:
                b |= 1 << (n * r + c)
    return b


def piece_mask(cells, R: int, C: int) -> int:
    return sum(1 << (N * (R + r) + C + c) for r, c in cells)


def show(bits: int) -> str:
    return "\n".join("".join("#" if bits >> (N * r + c) & 1 else "." for c in range(N)) for r in range(N))


def place(board: int, m: int):
    """Put mask m down and clear full lines. Returns (new board, lines cleared)."""
    b = board | m
    clear = 0
    n = 0
    for L in LINES:
        if b & L == L:
            clear |= L
            n += 1
    return b & ~clear, n


def _popcount(x: int) -> int:
    return bin(x).count("1")


def evaluate(b: int) -> float:
    empty = FULL & ~b
    # roughness: filled/empty changes along rows and columns (walls count as filled)
    sh_r = ((b << 1) & NOT_LEFT) | COLS[0]
    sh_l = ((b >> 1) & NOT_RIGHT) | COLS[N - 1]
    sh_d = ((b << N) & FULL) | ROWS[0]
    sh_u = (b >> N) | ROWS[N - 1]
    trans = _popcount((b ^ sh_r) & FULL) + _popcount((b ^ sh_d) & FULL)
    # isolated single empty cells: all four neighbours filled or wall
    holes = _popcount(empty & sh_r & sh_l & sh_d & sh_u)
    fits = 0
    fw = POINTS.get("fit", 1.0)              # how much room for big pieces matters (per game)
    for w, group in zip((14, 8, 8, 4, 4), _BIG):
        if any(m & b == 0 for m, _ in group):
            fits += w * fw
    # nearly-full lines are good (one more piece clears them)
    near = 0
    for L in LINES:
        k = _popcount(b & L)
        if k >= N - 2:
            near += k - (N - 3)
    v = (_popcount(empty) * 1.0 - trans * 1.6 * POINTS.get("rough", 1.0)
         - holes * 9 * POINTS.get("hole", 1.0) + fits + near * 1.5 * POINTS.get("near", 1.0))
    pw = POINTS.get("place", 0.0)
    if pw:
        # how many of the common shapes still have somewhere to go (2+ spots counts extra:
        # trays bring the same big shape twice, e.g. two upright 5-longs)
        s = 0.0
        for valid, offs, w in _FITTAB:
            f = valid
            for o in offs:
                f &= empty >> o
                if not f:
                    break
            if f:
                s += w
                if f & (f - 1):
                    s += 0.5 * w
        v += pw * s
    return v


# ---------------------------------------------------------------------------
# Streaks (measured in-game): a move that clears refills the 3 streak dots and
# adds 1 to the streak; a move that clears nothing takes one dot away, and when
# the dots reach 0 the streak is over (so at most 2 misses between clears -
# checked against the game's "Longest Streak"). Points grow with the streak, so
# keeping it alive is worth far more than clearing many lines at once.
STREAK_DOTS = 3
POINTS = {"base": 10.0, "per_streak": 10.0, "combo": 0.0}   # refined from measured scores (see fit_scores.py)

# Per game. Triumph: 3 dots (2 misses allowed), points grow with the streak.
# Block Trail (10x10): any move that clears nothing ends the streak; 150 a line;
# clearing 2+ lines in one move earns a combo bonus on top.
RULES = {
    "triumph": (3, {"base": 10.0, "per_streak": 10.0, "combo": 0.0}),
    # Triumph Practice games only (the player plays whole trays there; other Triumph games keep
    # the rules above). 12-12, simulated 8x8 games, 3 dots (streak ends on the 3rd move in a row
    # with no clear), points n x (10 + 10 x (streak-1)), 60 trays, 40 games a setting, same deals:
    # board 5 + look_streak 10 scored 27.9k avg / 5 of 40 stuck vs 16.9k / 14 for the old
    # one-move-at-a-time play with the base rules (Blitz piece mix), 27.3k / 1 vs 23.0k / 1
    # (Legends sky8 mix). Look-ahead (look2) settings: 16.7-20.6k / 3-7 stuck; tray play with
    # the base rules: 14.5k / 21. A second round (look_streak 5/20, board 3/10, keep 2, wider
    # look) was all within noise of this, so it stays the same as Blitz.
    "triumph_practice": (3, {"base": 10.0, "per_streak": 10.0, "combo": 0.0, "board": 5.0,
                             "look_streak": 10.0}),
    # measured from the score screen: 150 a line, 500 a combo, 350 a streak
    "grid10": (1, {"base": 150.0, "per_streak": 350.0, "combo": 500.0}),
    # Blue 8x8 (Block Party): the streak ends if neither of the next 2 moves
    # clears. Board health weighted 5x - in 30 simulated games that scored
    # 61k vs 39k and lost early 1 time instead of 11.
    # look_streak 10: every streak lost in the 22:44/22:51 games died at the start of a tray
    # (one move left, nothing that could clear), so plans are also judged by how likely the
    # next tray can carry the streak on. 48 simulated games (2-minute clock, the bot's measured
    # pace, Blitz piece mix): streak points summed 224 vs 156, 3.2 vs 2.8 streaks reaching 6,
    # best streak 13.3 vs 10.5, no game ended early (6 before); it won under every streak
    # scoring that fits the 22:44 results (e.g. 250 x streak a clear: 63k vs 46k).
    "blue8": (2, {"base": 10.0, "per_streak": 10.0, "combo": 0.0, "board": 5.0, "look_streak": 10.0}),
    # purple 6x6 checkered game (3 streak pills): a small board fills fast, so keep it
    # healthy like Blitz (not tuned on real games yet)
    "purple6": (3, {"base": 10.0, "per_streak": 10.0, "combo": 0.0, "board": 5.0}),
    # space 6x6: 2 lights above the board, the streak ends after 2 moves with no clear (user, 12-09)
    # Legends' light-blue 8x8 (3 streak dots; not tuned yet)
    # Same scoring as the space board (same app). 16 simulated 70-tray games, the logged piece
    # mix, scored the real way: 1.45M avg / 1 jammed vs 1.09M / 3 for the old setting.
    "sky8": (3, {"base": 300.0, "per_streak": 300.0, "combo": 0.0, "board": 20.0,
                 "mult": 100.0, "mult_line": 200.0, "keep": 6.0,
                 "look2": 1.0, "look2_safe": 150000.0, "look2_s": 48, "look2_k1": 60,
                 "look2_streak": 400.0, "tray_n": 3, "streak_cap": 10 ** 6,
                 "unplaced": 1e7, "look2_fail": 1e5}),
    # Legends Thrillz 8x8 (12-09): same app and 3:00 clock as sky8, sky8's piece mix until its
    # own games are logged. The streak ends on the 2nd move in a row with no clear (user).
    # keep 50: 32 simulated 50-tray games with that rule, scored the real way: 132k avg vs 116k
    # at keep 6 (keep 30/80: 131k/132k; board 10 or 30 instead of 20: 114k, more jams)
    # board 5 (12-11, re-run with thrillz's own 8-shape piece mix, 40 games of 60 trays):
    # 74.1k avg, 0 of 40 ran out of moves vs 72.4k and 2 of 40 at board 20 (keep 6/20/100,
    # safety 40k/400k and look2_streak 1000 all within noise or worse)
    "thrillz": (2, {"base": 300.0, "per_streak": 300.0, "combo": 0.0, "board": 5.0,
                    "mult": 100.0, "mult_line": 200.0, "keep": 50.0,
                    "look2": 1.0, "look2_safe": 150000.0, "look2_s": 48, "look2_k1": 60,
                    "look2_streak": 400.0, "tray_n": 3, "streak_cap": 10 ** 6,
                    "unplaced": 1e7, "look2_fail": 1e5}),
    # look2 (12-09, after a game ran out of room 12 moves in): each of the best 60 plans is
    # checked against 48 likely next 2-piece trays and the safest wins. 20 simulated games
    # (piece mix from the logs): 19 lasted 120 trays vs 12, same streak points, ~0.03 s a tray.
    # Real scoring, read off a recorded game (every step matched): each move pays
    # (100 + cells placed + 200 a line) x the streak level, uncapped (min x1). "mult" plans with
    # exactly that; base/per_streak 300 put the streak-keeping terms on the same scale.
    # 40 simulated 70 s games (34 trays), scored the real way: keep 6 + safety 150k averaged
    # 86k vs 57k for the old setting (keep 1: 67k, keep 12: 75k, no look-ahead: 69k).
    "space6": (2, {"base": 300.0, "per_streak": 300.0, "combo": 0.0, "board": 5.0,
                   "mult": 100.0, "mult_line": 200.0, "keep": 6.0,
                   "look2": 1.0, "look2_safe": 150000.0, "look2_s": 48, "look2_k1": 60,
                   "look2_streak": 400.0, "tray_n": 2, "streak_cap": 10 ** 6,
                   # a jammed board ends the game: no plan may leave a piece out when a full one
                   # exists, and a likely next tray that can't go down counts -100k, not -3k
                   # (08:23 game jammed after 16 s). 60 games: 89k avg / 7 jammed vs 82k / 10.
                   "unplaced": 1e7, "look2_fail": 1e5}),
    # Blitz gem mode: no streak points (22:55 results: 15 a block cell + 120 a line + 50 a goal
    # gem + 3000 once all 3 goals are done), so play for lines and a healthy board only - 48
    # simulated games: 15/cell + 120/line came to 11.0k vs 10.2k with the streak rules.
    # "gem": extra for clearing a gem a goal still needs (the player then sets solver.GEMS each
    # tray). Left at 0: the game deals the gems at its own pace (the start blocks, then ~1.8 a
    # tray, all in the goal colours) and the bot clears them anyway while clearing lines - the
    # 22:55 goals were done 62 s in. Simulated with that supply (96 games a setting), valuing
    # them at 10 or 30, or only after 70 s, never beat ignoring them (-880 to +290 a game,
    # within noise) and 100 or more lost ~1000 a game.
    "blue8_gem": (2, {"base": 10.0, "per_streak": 0.0, "combo": 0.0, "board": 5.0, "keep": 0.0,
                      "gem": 0.0}),
    # dark Block Blast-style 8x8 (Outskill): the streak survives 2 misses and ends on the 3rd.
    # Tuned to last the whole 5-minute game (a clear is ~100 points and the streak adds
    # little, so surviving = score). Outskill deals mostly big blocks (1 in 7 pieces is a
    # 3x3), and simulated with that mix, playing whole trays like the bot does, every
    # one-tray setting died around move 90. What fixed it: "look2" - the best 10 plans are
    # each tried against 8 likely next trays and the plan whose end board plays best on
    # average wins (12 games: 167 moves / 100 lines on average, 3 lasting the whole game, vs
    # 87 / 50). "near" 0: no bonus for 7-of-8-full lines - it built a Tetris-style well
    # that only a rare upright long piece could fill. Rough 3: smooth edges.
    # keep 1 / per_streak 10 (streak valued normally): 24 simulated games scored 1.6-2.1x the
    # streak-x0.1 setting under every plausible scoring rule (best streak ~52 vs ~27, about as
    # many moves); chasing it 3x died ~25 moves sooner and scored less.
    "dark8": (3, {"base": 10.0, "per_streak": 10.0, "combo": 0.0, "board": 40.0,
                  "rough": 1.5, "hole": 2.5, "keep": 1.0, "place": 1.0, "unplaced": 1e6,
                  "near": 0.0, "look2": 1.0, "look2_safe": 40000.0, "look2_s": 48, "look2_k1": 60,
                  "look2_streak": 400.0, "streak_cap": 10}),
    # streak_cap 10: the 20:36 game (best streak 24, streak sum 303) scored 3956 - only 32%
    # over the 20:21 one (streak sum 101), so the bonus stops growing near streak 8-10 (best
    # fit: 1/cell + 20 x min(streak, 8) per line, ~15% off over 4 games). Uncapped, the bot
    # paid safety for streaks past that (took a 93% board over a 100% one at streak 22, then
    # died). Same 48 simulated games scored with that fit: capped 13.7k / 145 moves / 11
    # reaching 250, uncapped 13.1k / 139 / 9, no streak term 13.3k / 151 / 10 (all within noise).
    # look2_streak 400: real scores track streak length far more than lines (20:11 and 20:21
    # games: same 46/44 lines, 4001 vs 2995 points, streak sums 167 vs 101). Over 48
    # simulated games streak resets fell from ~2.8 to ~1.0 a game and the average score
    # (18 x streak per line, the best fit to real scores) rose ~22%, though game-by-game it
    # won only half the time - survival length still swings scores most. 1000 died sooner.
    # Thinking longer (beam 40, 150 safety trays, 20 plans x 24 play-outs) took ~1.5 s per
    # tray (up to 3.8 s) and scored no better over 13 games, so it isn't used.
    # look2_safe/look2_s/look2_k1: also weigh how many of 48 likely next trays would still fit,
    # over the best 60 plans, strongly enough to beat tidiness (rough back to 1.5: tidy 7-of-8
    # rows lost the 20:00 game). Same 24 simulated games: 162 moves avg / 9 lasting the whole
    # game, vs 139 / 6 with safety 15000 over 10 plans and 127 / 6 with none.
}


# Pieces each game deals, with how often they were seen (counted from saved games).
# The "look" feature draws next trays from this to check a plan's end board.
DIST = {
    "dark8": [
        (22, [(r, c) for r in range(3) for c in range(3)]),
        (14, [(0, c) for c in range(4)]),
        (11, [(r, c) for r in range(2) for c in range(3)]),
        (9, [(r, c) for r in range(3) for c in range(2)]),
        (6, [(0, 1), (1, 0), (1, 1), (2, 0)]), (5, [(0, 1), (1, 1), (2, 0), (2, 1)]),
        (5, [(0, 0), (1, 0), (2, 0), (2, 1)]), (4, [(0, 0)]), (4, [(r, 0) for r in range(4)]),
        (4, [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]), (4, [(0, 0), (0, 1), (0, 2)]),
        (4, [(r, 0) for r in range(5)]), (3, [(0, 0), (0, 1), (1, 1), (1, 2)]),
        (3, [(0, 0), (0, 1), (1, 0), (1, 1)]), (3, [(0, 2), (1, 0), (1, 1), (1, 2)]),
        (2, [(0, 0), (1, 0)]), (2, [(0, 0), (1, 0), (1, 1)]), (2, [(0, 0), (1, 0), (2, 0)]),
        (2, [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]), (2, [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]),
        (2, [(0, 0), (0, 1), (1, 0), (2, 0)]), (2, [(0, c) for c in range(5)]),
        (1, [(0, 0), (0, 1)]), (1, [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]),
        (1, [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]), (1, [(0, 1), (1, 0), (1, 1), (1, 2)]),
        (1, [(0, 0), (1, 0), (1, 1), (2, 0)]),
    ],
    # Blitz (blue 8x8): 90 full trays logged 22:44-22:57 (streak and gem games); shapes
    # seen once that aren't one connected piece were misreads and are left out
    "blue8": [
        (30, [(0, 0), (0, 1), (1, 0), (1, 1)]), (29, [(0, 0), (1, 0)]),
        (17, [(r, 0) for r in range(4)]), (15, [(0, 0), (0, 1), (1, 1), (1, 2)]),
        (14, [(r, c) for r in range(3) for c in range(2)]), (14, [(r, 0) for r in range(3)]),
        (11, [(0, 0), (1, 0), (1, 1), (2, 1)]), (11, [(0, 1), (1, 0), (1, 1), (1, 2)]),
        (11, [(r, c) for r in range(2) for c in range(3)]), (11, [(0, 0), (1, 0), (1, 1)]),
        (10, [(0, 1), (1, 0), (1, 1), (2, 0)]), (10, [(0, c) for c in range(4)]),
        (9, [(0, 0), (0, 1), (1, 1)]), (9, [(0, 1), (0, 2), (1, 0), (1, 1)]),
        (8, [(0, c) for c in range(3)]), (7, [(0, 0), (0, 1), (0, 2), (1, 1)]),
        (7, [(0, 0), (0, 1), (1, 1), (2, 1)]), (6, [(0, 0), (0, 1), (1, 0), (2, 0)]),
        (5, [(0, 0), (0, 1)]), (5, [(0, 0), (1, 0), (1, 1), (2, 0)]), (4, [(0, 0)]),
        (3, [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]), (3, [(0, 0), (1, 0), (2, 0), (2, 1)]),
        (3, [(0, 1), (1, 0), (1, 1), (2, 1)]), (2, [(0, 1), (1, 0), (1, 1)]),
        (2, [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]), (2, [(0, 0), (0, 1), (1, 0)]),
        (2, [(0, 0), (1, 0), (1, 1), (1, 2)]), (2, [(0, c) for c in range(5)]),
        (1, [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]), (1, [(r, c) for r in range(3) for c in range(3)]),
        (1, [(0, 0), (0, 1), (0, 2), (1, 0)]), (1, [(0, 1), (1, 1), (2, 0), (2, 1)]),
        (1, [(0, 0), (0, 1), (0, 2), (1, 2)]), (1, [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]),
    ],
    # Legends light-blue 8x8: 363 three-piece trays logged 12-09 (a misread split piece left out)
    "sky8": [
        (95, [(0, 0), (0, 1), (1, 0), (1, 1)]), (91, [(0, 0), (1, 0), (2, 0)]), (89, [(0, 0), (0, 1), (0, 2)]),
        (81, [(0, 0), (0, 1)]), (55, [(0, 0), (1, 0)]), (43, [(0, 0), (0, 1), (0, 2), (0, 3)]),
        (39, [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]), (37, [(0, 0), (1, 0), (2, 0), (3, 0)]),
        (34, [(0, 0), (0, 1), (1, 1)]), (33, [(0, 1), (1, 0), (1, 1)]),
        (31, [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]), (28, [(0, 1), (1, 1), (2, 0), (2, 1)]),
        (27, [(0, 0), (0, 1), (1, 0)]), (26, [(0, 0), (0, 1), (0, 2), (1, 2)]),
        (23, [(0, 0), (0, 1), (1, 0), (2, 0)]), (22, [(0, 0), (0, 1), (1, 1), (2, 1)]),
        (22, [(0, 0), (1, 0), (1, 1), (2, 1)]), (22, [(0, 0), (0, 1), (1, 1), (1, 2)]),
        (22, [(0, 0), (1, 0), (1, 1), (1, 2)]), (20, [(0, 0)]), (20, [(0, 0), (0, 1), (0, 2), (1, 0)]),
        (20, [(0, 0), (1, 0), (1, 1)]), (19, [(0, 1), (1, 0), (1, 1), (2, 0)]),
        (19, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]), (19, [(0, 0), (1, 0), (2, 0), (2, 1)]),
        (18, [(0, 2), (1, 2), (2, 0), (2, 1), (2, 2)]), (18, [(0, 2), (1, 0), (1, 1), (1, 2)]),
        (16, [(0, 1), (0, 2), (1, 0), (1, 1)]), (16, [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)]),
        (14, [(0, 0), (0, 1), (0, 2), (1, 0), (2, 0)]), (13, [(0, 0), (0, 1), (0, 2), (1, 1)]),
        (13, [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2)]), (11, [(0, 1), (1, 0), (1, 1), (2, 1)]),
        (11, [(0, 1), (1, 0), (1, 1), (1, 2)]), (10, [(0, 0), (1, 0), (1, 1), (2, 0)]),
        (9, [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2)]),
    ],
    # Legends Thrillz 8x8: 193 three-piece trays logged 12-09..12-11. It deals from 8 fixed
    # shapes, about equally often (the rare ones may be misreads from before the 12-11 tray fix)
    "thrillz": [
        (75, [(0, 0)]), (75, [(0, 0), (1, 0)]), (75, [(0, 0), (0, 1), (1, 1), (2, 1)]),
        (74, [(0, 0), (0, 1), (0, 2), (1, 1)]), (72, [(0, 0), (0, 1), (0, 2)]),
        (71, [(0, 0), (1, 0), (2, 0)]), (70, [(0, 0), (0, 1), (1, 0), (1, 1)]),
        (61, [(0, 1), (1, 0), (1, 1), (2, 0)]), (2, [(0, 0), (0, 1)]),
        (2, [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]),
    ],
    # Legends space 6x6: 76 two-piece trays logged 12-09
    "space6": [
        (24, [(0, 0), (0, 1), (1, 0), (1, 1)]), (22, [(0, 0), (0, 1), (1, 1)]),
        (17, [(0, 1), (1, 0), (1, 1)]), (13, [(0, 0), (0, 1), (1, 0)]), (11, [(0, 0), (0, 1), (0, 2)]),
        (10, [(0, 0), (0, 1)]), (9, [(0, 0), (1, 0), (1, 1)]), (7, [(0, 0), (1, 0)]),
        (7, [(0, 0), (1, 0), (2, 0)]), (5, [(0, 1), (1, 1), (2, 0), (2, 1)]), (5, [(0, 0)]),
        (5, [(0, 0), (1, 1)]), (5, [(0, 0), (0, 1), (1, 1), (1, 2)]),
        (2, [(0, 0), (0, 1), (1, 0), (2, 0)]), (2, [(0, 0), (1, 0), (1, 1), (2, 1)]),
        (2, [(0, 1), (1, 0), (1, 1), (2, 0)]), (1, [(0, 0), (0, 1), (0, 2), (1, 1)]),
        (1, [(0, 0), (1, 0), (1, 1), (1, 2)]), (1, [(0, 2), (1, 0), (1, 1), (1, 2)]),
        (1, [(0, 0), (0, 1), (0, 2), (1, 2)]),
    ],
}
# Triumph: no trays logged yet - Blitz's Block Party mix stands in (only "triumph_practice"
# uses a piece mix; the plain "triumph" rules don't look at one)
DIST["triumph"] = DIST["blue8"]
_DIST_NOW = None


def set_rules(name: str, misses: int = 0) -> None:
    """misses: moves without a clear that end the streak (the app's game switch);
    0 = this board's default."""
    global STREAK_DOTS, POINTS, _DIST_NOW
    STREAK_DOTS, POINTS = RULES.get(name, RULES["triumph"])
    # Triumph reads its own streak dots; the space 6x6 shows 2 lights = the streak ends after
    # 2 moves with no clear, whatever the app's mode switch says
    if misses and name not in ("triumph", "space6", "sky8", "thrillz"):
        STREAK_DOTS = misses
    base = name.split("+")[0].split("_")[0]
    _DIST_NOW = DIST.get(base)


def _cap(streak: int) -> int:
    """Streak level as far as points go: games with "streak_cap" stop paying more past it."""
    return min(streak, POINTS.get("streak_cap", 1 << 30))


def clear_points(n: int, streak: int) -> float:
    """Points for a move that clears n lines while the streak reaches `streak`
    (plus the combo bonus for each line past the first)."""
    k = _cap(streak) - 1
    return (n * (POINTS["base"] + POINTS["per_streak"] * k + POINTS.get("sq", 0.0) * k * k)
            + POINTS["combo"] * (n - 1) * n / 2 * (n > 1))


def _setups(b: int) -> int:
    """Lines that are one small piece away from clearing (all but 1-2 cells filled)."""
    s = 0
    for L in LINES:
        if _popcount(b & L) >= N - 2:
            s += 1
    return s


def _leaf(b: int, dots: int, streak: int) -> float:
    """Board quality plus how likely the streak survives the next tray."""
    v = evaluate(b) * POINTS.get("board", 1.0)
    if streak > 0 and dots > 0:
        # chance the streak survives the next tray: needs lines close to full,
        # and the fewer dots left the sooner one must be finished
        alive = min(1.0, 0.3 * _setups(b) + 0.25 * (dots - 1))
        cs = _cap(streak)
        v += POINTS.get("keep", 1.0) * (alive * (clear_points(1, streak + 1) * 1.5 + 20 * cs)
                                        - (1 - alive) * 10 * cs)
    return v


def _fit_test(cells) -> tuple:
    """(valid origins, cell offsets) for a fast "does this piece fit anywhere" bitboard test."""
    h = max(r for r, _ in cells) + 1
    w = max(c for _, c in cells) + 1
    valid = 0
    for R in range(N + 1 - h):
        for C in range(N + 1 - w):
            valid |= 1 << (N * R + C)
    return valid, tuple(N * r + c for r, c in cells)


def _no_room(b: int, tests) -> int:
    """How many of these pieces have no spot at all on board b."""
    empty = FULL & ~b
    k = 0
    for valid, offs in tests:
        f = valid
        for o in offs:
            f &= empty >> o
            if not f:
                break
        if not f:
            k += 1
    return k


def _feasible(b: int, tests) -> bool:
    """Can all these pieces ((valid, offsets, mask) each) go down, in some order, line
    clears included? Depth-first with bitboard fit tests; stops at the first way found."""
    empty = FULL & ~b
    for i, (valid, offs, pm) in enumerate(tests):
        f = valid
        for o in offs:
            f &= empty >> o
            if not f:
                break
        if not f:
            continue                     # may still fit after another piece clears a line
        if len(tests) == 1:
            return True
        rest = tests[:i] + tests[i + 1:]
        while f:
            low = f & -f
            nb, _ = place(b, pm << (low.bit_length() - 1))
            if _feasible(nb, rest):
                return True
            f ^= low
    return False


_LOOK_CACHE = {}


def _look_trays(seed: int, k: int) -> list:
    """k next trays drawn from this game's piece mix (the same draw for every plan
    compared in one decision, so they're judged on the same trays)."""
    key = (id(_DIST_NOW), N)
    if key not in _LOOK_CACHE:
        shapes = []
        for w, cells in _DIST_NOW:
            valid, offs = _fit_test(cells)
            shapes.append((valid, offs, piece_mask(cells, 0, 0)))
        _LOOK_CACHE[key] = (shapes, [w for w, _ in _DIST_NOW])
    shapes, weights = _LOOK_CACHE[key]
    import random
    rng = random.Random(seed)
    return [[shapes[j] for j in rng.choices(range(len(shapes)), weights, k=3)] for _ in range(k)]


def best_move(board_bits: int, pieces: list, dots: int = 0, streak: int = 0, beam: int = 40,
              avoid: set = frozenset()):
    if POINTS.get("look2") and _DIST_NOW:
        return _best_move_look2(board_bits, pieces, dots, streak, beam, avoid)
    if POINTS.get("look_streak") and _DIST_NOW:
        return _best_move_streak(board_bits, pieces, dots, streak, beam, avoid)
    look = POINTS.get("look", 0.0)
    if look and _DIST_NOW:
        return _best_move_look(board_bits, pieces, dots, streak, beam, avoid, look)
    return _best_move(board_bits, pieces, dots, streak, beam, avoid)


_SHAPE_MASKS = {}


def _greedy_tray(b: int, tray: list):
    """Quick play-out of one tray (lists of (mask, pos)): biggest piece first, each to its
    best spot; other orders only if that gets stuck. Returns clear points + end-board value,
    or None when the tray can't all go down."""
    order0 = sorted(range(len(tray)), key=lambda i: -bin(tray[i][0][0]).count("1"))
    bw = POINTS.get("board", 1.0)
    for order in [order0] + [list(o) for o in permutations(range(len(tray))) if list(o) != order0]:
        bb, pts, ok = b, 0.0, True
        for i in order:
            best = None
            for m, _ in tray[i]:
                if m & bb:
                    continue
                nb, n = place(bb, m)
                v = (POINTS["base"] * n) + evaluate(nb) * bw
                if best is None or v > best[0]:
                    best = (v, nb, n)
            if best is None:
                ok = False
                break
            bb = best[1]
            pts += POINTS["base"] * best[2]
        if ok:
            return pts + evaluate(bb) * bw
    return None


def _best_move_look2(board_bits, pieces, dots, streak, beam, avoid):
    """Plan as usual, then try the best few plans against a sample of likely next trays
    (drawn from this game's piece mix) and keep the plan whose end board does best on
    average. In simulation a planner that knew the real next tray lived 2-3x longer: most
    losses come from an end board the next tray can't be played on well."""
    finals = []
    mv = _best_move(board_bits, pieces, dots, streak, beam, avoid, finals)
    if mv is None or len(mv[3]) < len(pieces) or len(finals) < 2:
        return mv
    finals.sort(key=lambda t: t[0], reverse=True)
    k = int(POINTS.get("look2_k", 10))
    # "look2_safe": first check a wider set of plans (look2_k1) for safety - the share of
    # look2_s likely next trays that could still all go down on the end board - and play
    # out the k best by value + safety. (Its top 10 alone sometimes left an 83% board when
    # a 99% one was there: 19:44:35, two trays before a lost game.)
    safe = POINTS.get("look2_safe", 0.0)
    k1 = max(k, int(POINTS.get("look2_k1", k))) if safe else k
    # "look2_streak": points per streak level still alive at the end of the plan, added at
    # full weight in the final pick. Without it the streak only counted through 0.3 x v and
    # equally safe boards were picked on tidiness: 10 of 12 streak resets in the 20:11 and
    # 20:21 games had a streak-keeping plan just as safe (the 20:21 game cleared as many lines
    # as the 20:11 one but scored 2995 vs 4001 - shorter streaks).
    lstreak = POINTS.get("look2_streak", 0.0)
    top, seen, send = [], set(), {}
    for v, b, path, s_end, *_ in finals:
        if b not in seen:
            seen.add(b)
            send[b] = _cap(s_end)
            top.append((v, b, path))
            if len(top) >= k1:
                break
        else:
            send[b] = max(send[b], _cap(s_end))
    import random
    key = (id(_DIST_NOW), N)
    if key not in _SHAPE_MASKS:
        tests = []
        for _, c in _DIST_NOW:
            valid, offs = _fit_test(c)
            tests.append((valid, offs, piece_mask(c, 0, 0)))
        _SHAPE_MASKS[key] = ([masks_for(c) for _, c in _DIST_NOW], [w for w, _ in _DIST_NOW], tests)
    shapes, weights, tests = _SHAPE_MASKS[key]
    rng = random.Random(board_bits * 2654435761 % (1 << 61))
    m = int(POINTS.get("look2_m", 8))
    tn = int(POINTS.get("tray_n", 3))           # pieces a tray (space6 deals 2)
    trays = [[shapes[j] for j in rng.choices(range(len(shapes)), weights, k=tn)] for _ in range(m)]
    rate = {}
    if safe:
        s = int(POINTS.get("look2_s", 24))
        st = [[tests[j] for j in rng.choices(range(len(tests)), weights, k=tn)] for _ in range(s)]
        for v, b, path in top:
            rate[b] = sum(1 for t in st if _feasible(b, t)) / s
        top.sort(key=lambda t: t[0] + safe * rate[t[1]] + lstreak * send[t[1]], reverse=True)
        top = top[:k]
    fail = POINTS.get("look2_fail", 3000.0)
    alpha = POINTS.get("look2_now", 0.3)
    best = None
    for v, b, path in top:
        tot = 0.0
        for t in trays:
            r = _greedy_tray(b, t)
            tot += -fail if r is None else r
        score = tot / m + alpha * v + safe * rate.get(b, 0.0) + lstreak * send[b]
        if best is None or score > best[2]:
            best = (path[0][0], path[0][1], score, path)
    return best


_CLEARTAB = {}
# Gem mode (Blitz): set by the player each tray, None otherwise -
# (needed-gem cells on the board as a mask, [needed-gem cells of each tray piece], points a gem)
GEMS = None


def _clear_share(b: int) -> float:
    """Share of the game's piece mix (by weight) that could clear a line on board b in one
    placement - how likely a next piece is to keep a streak going straight away."""
    key = (id(_DIST_NOW), N)
    if key not in _CLEARTAB:
        tab = [(w, [m for m, _ in masks_for(cells)]) for w, cells in _DIST_NOW]
        _CLEARTAB[key] = (tab, float(sum(w for w, _ in tab)))
    tab, tot = _CLEARTAB[key]
    # empty cells of lines one piece could finish (no Blitz piece covers more than 5 of a line)
    miss = [x for x in (L & ~b for L in LINES) if x and _popcount(x) <= 5]
    if not miss:
        return 0.0
    s = 0.0
    for w, masks in tab:
        for m in masks:
            if m & b:
                continue
            if any(x & ~m == 0 for x in miss):
                s += w
                break
    return s / tot


def _best_move_streak(board_bits, pieces, dots, streak, beam, avoid):
    """Plan as usual, then among the best plans prefer the end board whose streak is most
    likely to survive the next tray. In Blitz (streak over after 2 moves with no clear)
    every streak lost in the 22:44 and 22:51 games died at the start of a tray: one move
    left and no piece that could clear. With the next tray known, 11 of those 13 could have
    been kept by leaving a different board, so leave boards a random next piece can clear."""
    finals = []
    mv = _best_move(board_bits, pieces, dots, streak, beam, avoid, finals)
    if mv is None or len(mv[3]) < len(pieces) or len(finals) < 2:
        return mv
    finals.sort(key=lambda t: t[0], reverse=True)
    w = POINTS["look_streak"]
    k = int(POINTS.get("look_streak_k", 30))
    best, seen, share = None, set(), {}
    for v, b, path, s_end, d_end in finals:
        if (b, s_end, d_end) in seen:
            continue
        seen.add((b, s_end, d_end))
        if b not in share:
            share[b] = _clear_share(b)
        p = 1.0 - (1.0 - share[b]) ** 3            # some piece of the next tray can clear at once
        if d_end >= 2:
            p += 0.5 * (1.0 - p)                   # a spare move: one piece can set up the clear
        score = v + w * p * (clear_points(1, s_end + 1) + 20 * _cap(s_end) * POINTS.get("keep", 1.0))
        if best is None or score > best[2]:
            best = (path[0][0], path[0][1], score, path)
        if len(seen) >= k:
            break
    return best


def _best_move_look(board_bits, pieces, dots, streak, beam, avoid, look):
    """Plan as usual, then among the best few plans that place every piece, prefer the one
    whose end board can take the most of a sample of likely next trays: the game is lost
    the moment a whole tray can't go down, so that's what to keep possible."""
    finals = []
    mv = _best_move(board_bits, pieces, dots, streak, beam, avoid, finals)
    if mv is None or len(mv[3]) < len(pieces) or len(finals) < 2:
        return mv
    finals.sort(key=lambda t: t[0], reverse=True)
    top, seen = [], set()
    for v, b, path, *_ in finals:
        if b not in seen:
            seen.add(b)
            top.append((v, b, path))
            if len(top) >= int(POINTS.get("look_k", 8)):
                break
    trays = _look_trays(board_bits * 2654435761 % (1 << 61), int(POINTS.get("look_n", 24)))
    best = None
    for v, b, path in top:
        ok = sum(1 for t in trays if _feasible(b, t))
        score = v + look * ok / len(trays)
        if best is None or score > best[2]:
            best = (path[0][0], path[0][1], score, path)
    return best


def _best_move(board_bits: int, pieces: list, dots: int = 0, streak: int = 0, beam: int = 40,
               avoid: set = frozenset(), finals: list = None):
    """pieces: list of cell tuples. Returns (piece_index, (R, C), value, plan) or None,
    plan = ((piece_index, (R, C)), ...) for as many pieces as fit, in order.
    `avoid`: first moves {(piece_index, (R, C))} that already failed to go down."""
    pm = [masks_for(p) for p in pieces]
    mult, mline = POINTS.get("mult", 0.0), POINTS.get("mult_line", 200.0)
    # A plan that leaves a tray piece with nowhere to go ends the game. Games that set
    # "unplaced" (Outskill) make that cost more than anything a plan can gain, so any plan
    # that places every piece wins; the beam also drops states that already leave a
    # remaining piece no spot, and if no full plan turns up a wider search is tried.
    # (The flat 400 below was worth only 10 cells once Outskill's open space was weighted
    # 40x: leaving a 3x3 off the board scored better, and that ended two games early.)
    unplaced = POINTS.get("unplaced", 400.0)
    strict = "unplaced" in POINTS
    fitt = [_fit_test(p) for p in pieces] if strict else None
    # gem mode: needed gems on the board / in each piece; a clear that takes them scores extra
    gems = GEMS if GEMS is not None and len(GEMS[1]) == len(pieces) else None
    if gems is not None:
        g0, pgem, gval = gems
        g0 &= board_bits                     # (a gem can only sit on a filled cell)
        pgm = [{pos: (piece_mask(pgem[i], *pos) if pgem[i] else 0) for _, pos in pm[i]}
               for i in range(len(pieces))]
    else:
        g0 = 0
    best = None
    for order in permutations(range(len(pieces))):
        # states: (board, dots, streak, points, first_move, needed gems still on the board)
        states = [(board_bits, dots, streak, 0.0, (), g0)]
        for depth, i in enumerate(order):
            nxt = []
            for b, d, s, pts, path, g in states:
                for m, pos in pm[i]:
                    if m & b:
                        continue
                    if not path and (i, pos) in avoid:
                        continue
                    nb, n = place(b, m)
                    if n:
                        ns = s + 1 if d > 0 else 1        # at 0 dots the old streak is already over
                        nd = STREAK_DOTS
                        npts = pts + clear_points(n, ns)
                    elif d > 1:
                        ns, nd, npts = s, d - 1, pts
                    else:
                        # last dot used up: the streak ends (losing a long one costs a lot)
                        ns, nd = 0, 0
                        npts = pts - (POINTS.get("keep", 1.0) * (clear_points(1, s + 1) * 1.5 + 20 * _cap(s))
                                      if s > 0 and d > 0 else 0)
                    if mult:
                        # games that pay every move (100 + cells + 200 a line) x the streak level
                        npts += max(1, _cap(ns)) * (mult + _popcount(m) + mline * n) - (clear_points(n, ns) if n else 0)
                    ng = g
                    if gems is not None:
                        ng = g | pgm[i][pos]
                        if n:
                            npts += gval * _popcount(ng & ~nb)     # needed gems in the cleared lines
                            ng &= nb
                    nxt.append((nb, nd, ns, npts, path + ((i, pos),), ng))
            if not nxt:
                break
            if depth < len(order) - 1 and len(nxt) > beam:
                if strict:
                    rest = [fitt[j] for j in order[depth + 1:]]
                    nxt.sort(key=lambda t: t[3] + _leaf(t[0], t[1], t[2]) - unplaced * _no_room(t[0], rest),
                             reverse=True)
                else:
                    nxt.sort(key=lambda t: t[3] + _leaf(t[0], t[1], t[2]), reverse=True)
                nxt = nxt[:beam]
            states = nxt
        else:
            for b, d, s, pts, path, g in states:
                v = pts + _leaf(b, d, s)
                if finals is not None:
                    finals.append((v, b, path, s, d))
                if best is None or v > best[2]:
                    best = (path[0][0], path[0][1], v, path)
            continue
        # this order couldn't place every piece; still better than nothing
        for b, d, s, pts, path, g in states:
            if not path:
                continue
            v = pts + _leaf(b, d, s) - (unplaced * (len(order) - len(path)) if strict else 400)
            if best is None or v > best[2]:
                best = (path[0][0], path[0][1], v, path)
    if strict and beam < 150 and best is not None and len(best[3]) < len(pieces):
        wide = _best_move(board_bits, pieces, dots, streak, beam=150, avoid=avoid, finals=finals)
        if wide is not None and len(wide[3]) > len(best[3]):
            return wide
    return best
