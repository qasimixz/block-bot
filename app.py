"""Block Party bot - window app (Practice games only).

    python app.py       (or double-click start.bat)

Left: the phone's screen, live. Right: Begin / Stop, number of games, log.
"""
from __future__ import annotations

import os
import queue
import threading
import time

import customtkinter as ctk
import cv2
from PIL import Image

import license
import phone
import player as PL

phone.crop_padding = PL.fixed_crop
from phone import Phone  # noqa: E402

import bp_vision as V  # noqa: E402
import words_player as WP  # noqa: E402
import words_vision as WV  # noqa: E402


class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Block Party bot")
        self.geometry("1000x860")
        self.minsize(900, 700)

        self.logq: queue.Queue[str] = queue.Queue()
        self.phone: Phone | None = None
        self.player: PL.Player | None = None
        self._tick = 0
        self.bot_thread: threading.Thread | None = None
        self._view_h = 780
        self._overlay = ctk.BooleanVar(value=False)
        self._games = ctk.StringVar(value="1")

        left = ctk.CTkFrame(self)
        left.pack(side="left", fill="both", padx=10, pady=10)
        self.view = ctk.CTkLabel(left, text="Phone screen shows here", width=int(self._view_h * V.FW / V.FH),
                                 height=self._view_h)
        self.view.pack(padx=8, pady=(8, 4))
        # You control the phone through the view: click = tap, drag = swipe, wheel = scroll.
        self.view.bind("<ButtonPress-1>", self._m_down)
        self.view.bind("<B1-Motion>", self._m_move)
        self.view.bind("<ButtonRelease-1>", self._m_up)
        self.view.bind("<MouseWheel>", self._m_wheel)
        self.bind("<KeyPress>", self._key)
        self.view.configure(cursor="hand2")
        self._touchq: queue.Queue = queue.Queue()
        self._last_move = 0.0
        threading.Thread(target=self._touch_worker, daemon=True).start()
        btns = ctk.CTkFrame(left, fg_color="transparent")
        btns.pack(fill="x", padx=8, pady=(0, 4))
        for label, name in (("Home", "home"), ("Lock", "lock"), ("Vol −", "volume-down"), ("Vol +", "volume-up")):
            ctk.CTkButton(btns, text=label, width=70, height=28, fg_color="gray30",
                          command=lambda n=name: self._touchq.put(("button", n))).pack(side="left", padx=(0, 6))
        row = ctk.CTkFrame(left, fg_color="transparent")
        row.pack(fill="x", padx=8, pady=(0, 8))
        self.stats = ctk.CTkLabel(row, text="", font=("Consolas", 12))
        self.stats.pack(side="left")
        ctk.CTkCheckBox(row, text="Show what the bot sees", variable=self._overlay).pack(side="right")

        right = ctk.CTkFrame(self)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)
        self.status = ctk.CTkLabel(right, text="Not connected", font=("Segoe UI", 15, "bold"), text_color="#e0a030")
        self.status.pack(anchor="w", padx=12, pady=(12, 6))
        lrow = ctk.CTkFrame(right, fg_color="transparent")
        lrow.pack(fill="x", padx=12, pady=(0, 4))
        self.license_lbl = ctk.CTkLabel(lrow, text="", text_color="gray70")
        self.license_lbl.pack(side="left")
        ctk.CTkButton(lrow, text="Enter key…", width=90, fg_color="gray30",
                      command=self.activate_dialog).pack(side="right")
        self.connect_btn = ctk.CTkButton(right, text="Connect iPhone", height=36, command=self.connect)
        self.connect_btn.pack(fill="x", padx=12, pady=4)

        try:                                       # the mode picked last time
            last = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mode.txt")).read().strip()
        except OSError:
            last = ""
        self._game = ctk.StringVar(value=last if last in self.MISSES or last == "Words" else "Blitz")
        # Blitz: the streak ends after 2 moves with no clear. Outskill: after 3.
        # Legends: the space-themed 6x6 game (streak ends after 2 misses).
        # Words: the 5x5 letter game (swipe touching letters into words)
        ctk.CTkSegmentedButton(right, values=["Blitz", "Outskill", "Legends", "Words"],
                               variable=self._game, command=self._game_changed).pack(fill="x", padx=12, pady=(14, 0))
        brow = ctk.CTkFrame(right, fg_color="transparent")
        brow.pack(fill="x", padx=12, pady=(14, 4))
        ctk.CTkButton(brow, text="▶  Start", height=48, font=("Segoe UI", 16, "bold"), fg_color="#1f8f4e",
                      hover_color="#187040", command=self.begin).pack(side="left", fill="x", expand=True, padx=(0, 6))
        ctk.CTkButton(brow, text="■  Stop", height=48, font=("Segoe UI", 16, "bold"), fg_color="#a83232",
                      hover_color="#882828", command=self.stop).pack(side="left", fill="x", expand=True)
        srow = ctk.CTkFrame(right, fg_color="transparent")
        srow.pack(fill="x", padx=12, pady=(4, 6))
        ctk.CTkLabel(srow, text="Speed").pack(side="left", padx=(0, 8))
        self.speed_lbl = ctk.CTkLabel(srow, text="10 (max)", width=70)
        self.speed_lbl.pack(side="right")
        self.speed = ctk.CTkSlider(srow, from_=1, to=10, number_of_steps=9, command=self._set_speed)
        self.speed.set(10)
        self.speed.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(right, justify="left", text_color="gray70",
                     text="Start: plays every block game (or, in Words, every letter\n"
                          "board) that's on screen until Stop.\n"
                          "You can always control the phone on the left: click = tap,\n"
                          "drag = swipe, wheel = scroll, type to type.").pack(anchor="w", padx=12)

        ctk.CTkLabel(right, text="Log", font=("Segoe UI", 14, "bold")).pack(anchor="w", padx=12, pady=(14, 2))
        self.logbox = ctk.CTkTextbox(right, font=("Consolas", 11))
        self.logbox.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        here = os.path.dirname(os.path.abspath(__file__))
        logpath = os.path.join(here, "app_log.txt")
        # keep the last run's log (it used to be wiped on every start): frames/logs, newest 30
        try:
            if os.path.getsize(logpath) > 0:
                keep = os.path.join(here, "frames", "logs")
                os.makedirs(keep, exist_ok=True)
                stamp = time.strftime("%m%d_%H%M%S", time.localtime(os.path.getmtime(logpath)))
                os.replace(logpath, os.path.join(keep, f"app_log_{stamp}.txt"))
                for f in sorted(os.listdir(keep))[:-30]:
                    os.remove(os.path.join(keep, f))
        except OSError:
            pass
        self._logfile = open(logpath, "w", encoding="utf-8", buffering=1)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(33, self._ui_tick)
        self.after(300, self.connect)
        if not self.licensed(quiet=True):
            self.after(500, self.activate_dialog)

    # ------------------------------------------------------------------
    def licensed(self, quiet: bool = False) -> bool:
        """True if a valid key for this PC is saved. Checked again on every Start."""
        try:
            data = license.check(license.load_saved())
            self.license_lbl.configure(text=license.describe(data), text_color="#3cc46a")
            return True
        except license.LicenseError as e:
            saved = bool(license.load_saved())
            self.license_lbl.configure(text=str(e) if saved else "Not activated", text_color="#e05050")
            if not quiet:
                self.log(f"license: {e if saved else 'enter a key to use the bot'}")
            return False

    def activate_dialog(self):
        win = ctk.CTkToplevel(self)
        win.title("Activate Block Bot")
        win.geometry("560x260")
        win.transient(self)
        win.after(100, win.grab_set)
        mid = license.machine_id()
        ctk.CTkLabel(win, text="Send this Machine ID to get a key:", anchor="w").pack(fill="x", padx=16, pady=(16, 2))
        r = ctk.CTkFrame(win, fg_color="transparent")
        r.pack(fill="x", padx=16)
        e_mid = ctk.CTkEntry(r, font=("Consolas", 15))
        e_mid.insert(0, mid)
        e_mid.configure(state="readonly")
        e_mid.pack(side="left", fill="x", expand=True)

        def copy():
            self.clipboard_clear()
            self.clipboard_append(mid)
        ctk.CTkButton(r, text="Copy", width=70, command=copy).pack(side="left", padx=(6, 0))
        ctk.CTkLabel(win, text="Paste your key:", anchor="w").pack(fill="x", padx=16, pady=(14, 2))
        e_key = ctk.CTkEntry(win, font=("Consolas", 11))
        e_key.pack(fill="x", padx=16)
        msg = ctk.CTkLabel(win, text="", text_color="#e05050")
        msg.pack(fill="x", padx=16, pady=4)

        def activate():
            key = e_key.get().strip()
            try:
                data = license.check(key, mid)
            except license.LicenseError as err:
                msg.configure(text=str(err))
                return
            license.save(key)
            self.licensed()
            self.log(f"activated - {license.describe(data)}")
            win.destroy()
        ctk.CTkButton(win, text="Activate", command=activate).pack(pady=(4, 12))

    # ------------------------------------------------------------------
    def log(self, msg: str) -> None:
        self.logq.put(time.strftime("%H:%M:%S ") + msg)

    def connect(self) -> None:
        if self.phone is not None and self.phone.live():
            self.log("already connected")
            return
        if self.phone is not None:
            self.phone.stop()
        self.phone = Phone(log=self.log)
        self.status.configure(text="Connecting…", text_color="#e0a030")
        self.connect_btn.configure(state="disabled")

        def go():
            try:
                self.phone.connect()
                self.after(0, lambda: self.status.configure(text="Connected", text_color="#3cc46a"))
                import sys
                if "--autostart" in sys.argv:          # start playing as soon as the phone is connected
                    self.after(2000, self.begin)
            except Exception as e:  # noqa: BLE001
                if "not plugged in" in str(e):
                    # keep checking quietly; connects by itself once the phone is back
                    if not getattr(self, "_said_unplugged", False):
                        self.log("phone not plugged in - plug it in and it connects by itself")
                        self._said_unplugged = True
                    self.after(0, lambda: self.status.configure(text="Waiting for phone…", text_color="#e0a030"))
                    self.after(3000, self.connect)
                    return
                self.log(f"connect failed: {e}")
                self.after(0, lambda: self.status.configure(text="Connect failed - see log", text_color="#e05050"))
            finally:
                self.after(0, lambda: self.connect_btn.configure(state="normal"))
        threading.Thread(target=go, daemon=True).start()

    def begin(self) -> None:
        if not self.licensed():
            self.activate_dialog()
            return
        if self.phone is None or self.phone.frame()[1] is None:
            self.log("not connected to the phone yet - press Connect iPhone")
            return
        if self.bot_thread and self.bot_thread.is_alive():
            if self.player and not self.player.running:
                self.bot_thread.join(timeout=3)          # previous run still finishing its move
            if self.bot_thread.is_alive():
                return
        game = self._game.get()
        if game == "Words":
            self.player = WP.WordPlayer(self.phone.frame, log=self.log, post=self.phone._post)
            self._set_speed(self.speed.get())
            self.log("Started (Words): plays every letter board (5x5 or 4x4) that shows up - open a game on the phone")
            self.bot_thread = threading.Thread(target=self.player.run, daemon=True)
            self.bot_thread.start()
            return
        self.player = PL.Player(self.phone.frame, log=self.log)
        self.player.misses = self.MISSES[game]
        V.ONLY = self.ONLY.get(game)
        self._set_speed(self.speed.get())
        v = int(round(float(self.speed.get())))
        self.log(f"Started ({game}): "
                 + ({"Outskill": "playing Outskill boards only", "Legends": "playing Legends boards only"}
                    .get(game, "playing every block game that shows up"))
                 + f" - streak ends after {self.MISSES[game]} moves with no clear"
                 + ("" if v == 10 else f" (speed {v} of 10 - slide to 10 for full speed)"))
        self.bot_thread = threading.Thread(target=self.player.run, daemon=True)
        self.bot_thread.start()

    MISSES = {"Blitz": 2, "Outskill": 3, "Legends": 2}
    # Outskill mode plays only Outskill's boards, Legends mode only the space 6x6 board
    # (anything else on screen is left alone); Blitz mode is unchanged: every block game
    ONLY = {"Outskill": {"dark8", "purple6"},            # purple6: the purple 6x6 board (12-07)
            "Legends": {"space6", "sky8", "thrillz"}}               # Legends' space 6x6 and light-blue 8x8 games (12-09)

    def _game_changed(self, game) -> None:
        """Switching modes while the bot runs takes effect at once (and is remembered)."""
        try:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mode.txt"), "w") as f:
                f.write(game)
        except OSError:
            pass
        V.ONLY = self.ONLY.get(game)
        p = self.player
        if p is not None and p.running and game in self.MISSES:
            p.misses = self.MISSES[game]
            self.log(f"{game}: streak ends after {p.misses} moves with no clear")

    def _set_speed(self, v) -> None:
        """Speed slider: 10 = full speed, 1 = slowest. Works while the bot is playing."""
        v = int(round(float(v)))
        self.speed_lbl.configure(text=f"{v} (max)" if v == 10 else str(v))
        if self.player is not None:
            self.player.slow = (10 - v) / 9

    def stop(self) -> None:
        if self.player and self.player.running:
            self.player.running = False
            self.log("Control phone: bot stopped")

    # ------------------------------------------------------------------
    # Controlling the phone with the mouse
    def _norm(self, e) -> tuple:
        """Mouse position on the view -> 0..65535 phone touch coordinates."""
        h = self._view_h
        w = int(h * V.FW / V.FH)
        ox = (e.widget.winfo_width() - w) / 2
        oy = (e.widget.winfo_height() - h) / 2
        nx = min(1.0, max(0.0, (e.x - ox) / w))
        ny = min(1.0, max(0.0, (e.y - oy) / h))
        return round(nx * 65535), round(ny * 65535)

    def _take_over(self) -> None:
        if self.bot_thread and self.bot_thread.is_alive() and self.player and self.player.running:
            if getattr(self.player, "watching", False):
                return      # it's only waiting for a board (no taps of its own): let you open a game
            self.player.running = False
            self.log("you touched the phone - bot stopped (press Start to hand it back)")

    def _key(self, e) -> None:
        import phone_control as PC
        k = e.keysym if e.keysym in PC.KEYS else e.char.lower() if e.char else ""
        if k in PC.KEYS:
            mods = [PC.SHIFT] if (e.char and e.char.isupper()) or e.char in '!@#$%^&*()_+{}|:"<>?~' else []
            self._touchq.put(("key", mods + [PC.KEYS[k]]))

    def _m_down(self, e) -> None:
        self._take_over()
        x, y = self._norm(e)
        self._touchq.put(("touch", {"type": "contact", "x": x, "y": y}))

    def _m_move(self, e) -> None:
        now = time.monotonic()
        if now - self._last_move < 0.016:          # ~60 updates a second is plenty
            return
        self._last_move = now
        x, y = self._norm(e)
        self._touchq.put(("touch", {"type": "contact", "x": x, "y": y}))

    def _m_up(self, e) -> None:
        x, y = self._norm(e)
        self._touchq.put(("touch", {"type": "release", "x": x, "y": y}))

    def _m_wheel(self, e) -> None:
        self._take_over()
        x, y = self._norm(e)
        dy = int(65535 * 0.18) * (1 if e.delta > 0 else -1)   # wheel up = content moves down
        self._touchq.put(("swipe", (x, y, x, max(0, min(65535, y + dy)))))

    def _touch_worker(self) -> None:
        import http.client
        import json as _json

        def post(path, body):
            try:
                c = http.client.HTTPConnection("127.0.0.1", 8080, timeout=3)
                c.request("POST", path, _json.dumps(body), {"Content-Type": "application/json"})
                c.getresponse().read()
                c.close()
            except OSError as ex:
                self.log(f"phone control: {ex}")

        warmed = False
        while True:
            kind, arg = self._touchq.get()
            if not warmed:                              # the phone drops the very first touches
                for _ in range(3):
                    post("/touch", {"type": "release", "x": 0, "y": 0})
                warmed = True
            if kind == "touch":
                # skip stale drag points if the mouse got ahead of us
                if arg["type"] == "contact":
                    while not self._touchq.empty():
                        k2, a2 = self._touchq.queue[0]
                        if k2 == "touch" and a2["type"] == "contact" and arg["type"] == "contact":
                            arg = self._touchq.get()[1]
                        else:
                            break
                post("/touch", arg)
            elif kind == "swipe":
                x0, y0, x1, y1 = arg
                post("/touch", {"type": "contact", "x": x0, "y": y0})
                for i in range(1, 9):
                    t = i / 8
                    post("/touch", {"type": "contact", "x": x0, "y": round(y0 + (y1 - y0) * t)})
                    time.sleep(0.012)
                post("/touch", {"type": "release", "x": x1, "y": y1})
            elif kind == "button":
                post("/button", {"name": arg})
            elif kind == "key":
                post("/key", {"usages": arg})
                time.sleep(0.03)
                post("/key", {"usages": []})

    # ------------------------------------------------------------------
    def _ui_tick(self) -> None:
        while not self.logq.empty():
            line = self.logq.get()
            self.logbox.insert("end", line + "\n")
            self.logbox.see("end")
            try:
                self._logfile.write(line + "\n")
            except OSError:
                pass
        playing = bool(self.bot_thread and self.bot_thread.is_alive())
        if self.phone is not None and (not playing or self._tick % 3 == 0):   # redraw less while the bot plays
            fid, img = self.phone.frame()
            if img is not None:
                img = V.normalize(img)
                words = isinstance(self.player, WP.WordPlayer)
                if self._overlay.get() and self.player and self.player.last_state is not None:
                    if words:
                        img = WV.draw(img, self.player.last_state, self.player.last_plan)
                    else:
                        img = V.draw(img, self.player.last_state, self.player.last_plan)
                h = self._view_h
                w = int(h * V.FW / V.FH)
                rgb = cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB)
                self.view.configure(image=ctk.CTkImage(Image.fromarray(rgb), size=(w, h)), text="")
                playing = bool(self.bot_thread and self.bot_thread.is_alive())
                mv = self.player.moves if self.player else 0
                ln = self.player.lines if self.player else 0
                self.stats.configure(text=f"{'playing' if playing else 'idle'}  |  "
                                          + (f"words {mv}  |  points {ln}  |  " if words else
                                             f"moves {mv}  |  lines {ln}  |  ") +
                                          f"{self.phone.fps:4.1f} fps")
        self._tick += 1
        self.after(50, self._ui_tick)

    def on_close(self) -> None:
        if self.player:
            self.player.running = False
        if self.phone:
            self.phone.stop()
        self.destroy()


if __name__ == "__main__":
    App().mainloop()
