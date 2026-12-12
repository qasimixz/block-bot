# Block puzzle bot (Block Blast, Triumph Block Party, look-alikes)

Finds the 8x8 board by itself (Triumph's layout is built in; any other game's empty
board is found by flood fill). On the first move in a new game it measures how the
game drags pieces and saves that to `dragmaps.json`, so later games start right away.

Plays Block Party practice games on your iPhone from the PC. It uses the same phone
link as the Space Man bot (pymobiledevice3 11.65.0, admin tunnel, `screen_server.py`)
and shares that bot's Python environment, so no extra install is needed on this PC.

## Download (no Python needed)
**[Download BlockBot-windows.zip](https://github.com/qasimixz/block-bot/releases/latest/download/BlockBot-windows.zip)** (about 150 MB). It has its own Python and libraries inside, so there is nothing else to install except Apple's driver.

1. Install **Apple Devices** from the Microsoft Store (the iPhone USB driver).
2. Unzip the download (right-click > Extract All). Don't run it from inside the zip.
3. Double-click **Start Block Bot.bat**. If Windows says "Windows protected your PC", click **More info > Run anyway**.
4. The first time, it shows your **Machine ID**. Send it to whoever gave you the bot to get a `BB1-...` key and paste it in.
5. Plug in the iPhone (unlocked, Trust tapped, Developer Mode on, iOS 27+), press **Begin** and approve the Windows admin prompt (it starts the iPhone link).

Words mode needs your own word list at `bot\words\sowpods.txt` (see below). The zip is built with `tools\build_portable.ps1`.

## Play (from source, with the Python install)
1. Plug in the iPhone, unlock it, and set Auto-Lock to Never (a locked phone drops the screen link).
2. Double-click `start.bat` (accept the admin prompt if it shows one).
3. Press **Begin**, then open a game. It plays whatever board is on screen. From the Triumph lobby's Practice tab it starts the game for you.

## License keys
The bot needs a key (`BB1-...`) for the PC it runs on. On open it shows the Machine ID if no valid key is saved, and it checks the key again every time you press Start. Saved at `%LOCALAPPDATA%\blockbot\license.key`.

To make a key (on your PC only; the private key is at `%USERPROFILE%\BlockBot_keys\private_key.pem`, never put it in this folder):

    "%LOCALAPPDATA%\spacebot\venv\Scripts\python.exe" tools\make_key.py <MACHINE-ID> 7day

Durations: `1day`, `3day`, `7day`, `30day`, `lifetime`. Block Bot uses its own keypair, so Space Man keys don't work here.

## How it works
| File | Job |
|---|---|
| `bp_vision.py` | Reads the 8x8 board (a cell is filled when it's fully lit; half-lit means a clear animation is playing) and the 3 tray pieces (28 px mini cells). Also detects the lobby with Practice selected, and GAME OVER. |
| `solver.py` | Bitboard search: every order of the tray pieces and every legal spot, with line clears. Scores line clears, streaks, empty space, roughness, holes, and whether a 3x3 or 1x5 still fits. |
| `player.py` | Waits for a settled board (unchanged for 0.3 s), plays the best first move, checks the result, and repeats. Triumph **Practice** games (the Practice lobby was on screen within 4 s before the board; no setting) play whole trays back to back with the `triumph_practice` solver rules instead. If pieces stop landing right, it steps down to 0.12 s between pieces, then to waiting for every drop. Every other Triumph game plays one move at a time as before. |
| `dragmap.json` | Drag calibration. Once lifted, the piece is drawn 120 px above the finger and moves faster than the finger: a finger move of d px moves it d + 0.00049·d·abs(d) px. `player.finger_for` inverts this. |
| `calib.py` | Re-measures that calibration (hold a piece over a grid of positions). |
| `app.py` / `start.bat` | The window app. |

## Modes
Pick one above Start (you can switch while it plays):
- **Blitz**: the streak ends after 2 moves with no clear.
- **Outskill**: the streak ends after 3 moves with no clear.

- **Words**: the 5x5 letter game (swipe touching letters into words, 2:00 timer).

(The Match 3 bot was removed from the app; its `m3_*.py` files are unused.)

## Words game
| File | Job |
|---|---|
| `words_vision.py` | Finds the 25 cream tiles by colour and reads each letter + point number against `words/templates.npz`. |
| `words_templates.py` | Builds those templates from the recording's boards (`words/video/`). Letters not seen yet (B C F K M P Q T Z, joker `*`) are drawn in Segoe UI Bold, which read all 172 real tiles right on its own. The bot saves real pictures of those letters to `words/learned/` when the game accepts a word using them, and rebuilds after the game. |
| `words_solver.py` | Every word along touching tiles (diagonals count). Score = letter points × length bonus (3 letters ×1, 4 letters ×2 seen; longer assumed +1 per letter). Word list: `words/sowpods.txt` (Collins) + `words/extra.txt`; words the game refused twice go to `words/rejected.txt`. The Collins list is not in the GitHub copy (it's copyrighted): put your own one-word-per-line list at `words/sowpods.txt`. |
| `words_player.py` | Waits for a still board, swipes the best word (finger through each tile centre), checks the board changed. Shuffle (bottom-left) when the best word is under 8 points; joker (bottom-right: tap it, then a tile) when it adds 15+ points or after 85 s. Each assumed once per game. |

`words_check.py` tests the reader on every labelled board (`words/video/`, `words/phone/`), each read with templates built from the *other* boards. After the 2026-12-07 fix: 0 of 347 letters and 0 of 347 point numbers wrong. (Before: C read as G, K as X, D as B; and a misread point number could overrule a clear letter.) Only Q, Z and the joker still use font-drawn pictures.

A word counts as taken only when the board settles into a different one; settling back to the same board = turned down. Pressing Stop mid-word no longer counts as a refusal.

Not yet checked on the phone: how the joker is applied (tap button then tile is a guess), whether 5+ letter words score as assumed, whether a word can be played twice.

First clean test game: score 7,868, 196 blocks, 88 lines, longest streak 20.
