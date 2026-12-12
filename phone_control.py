"""Phone Control - see and use your iPhone from the PC.

Click = tap, drag = swipe, mouse wheel = scroll, type on the PC keyboard = type on the phone.
"""
import http.client
import json
import queue
import threading
import time

import customtkinter as ctk
import cv2
from PIL import Image

import phone
import player as PL

phone.crop_padding = PL.fixed_crop
from phone import Phone  # noqa: E402

FW, FH = 587, 1265
VIEW_H = 860

# PC key -> HID keyboard usage
KEYS = {chr(ord("a") + i): 4 + i for i in range(26)}
KEYS.update({str(d): 30 + (d - 1) % 10 for d in range(1, 10)}); KEYS["0"] = 39
KEYS.update({"Return": 40, "Escape": 41, "BackSpace": 42, "Tab": 43, "space": 44, "minus": 45, "equal": 46,
             "bracketleft": 47, "bracketright": 48, "backslash": 49, "semicolon": 51, "apostrophe": 52,
             "grave": 53, "comma": 54, "period": 55, "slash": 56, "Right": 79, "Left": 80, "Down": 81, "Up": 82})
SHIFT = 225


def post(path, body):
    try:
        c = http.client.HTTPConnection("127.0.0.1", 8080, timeout=3)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        c.getresponse().read()
        c.close()
    except OSError:
        pass


class PhoneControl(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title("Phone Control")
        self.w = int(VIEW_H * FW / FH)
        self.view = ctk.CTkLabel(self, text="Connecting…", width=self.w, height=VIEW_H)
        self.view.pack(padx=8, pady=8)
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(pady=(0, 8))
        for label, name in (("Home", "home"), ("Lock", "lock"), ("Vol −", "volume-down"), ("Vol +", "volume-up")):
            ctk.CTkButton(bar, text=label, width=80, command=lambda n=name: self.q.put(("/button", {"name": n}))
                          ).pack(side="left", padx=4)
        self.q = queue.Queue()
        self.ph = Phone(log=lambda m: None)
        self.last_move = 0.0
        self.view.bind("<ButtonPress-1>", lambda e: self.touch(e, "contact"))
        self.view.bind("<B1-Motion>", self.move)
        self.view.bind("<ButtonRelease-1>", lambda e: self.touch(e, "release"))
        self.view.bind("<MouseWheel>", self.wheel)
        self.bind("<KeyPress>", self.key)
        threading.Thread(target=self.worker, daemon=True).start()
        threading.Thread(target=self.connect, daemon=True).start()
        self.after(50, self.tick)

    def connect(self):
        try:
            self.ph.connect()
        except Exception as e:  # noqa: BLE001
            self.after(0, lambda: self.view.configure(text=f"Couldn't connect:\n{e}"))

    def xy(self, e):
        ox = (e.widget.winfo_width() - self.w) / 2
        oy = (e.widget.winfo_height() - VIEW_H) / 2
        return (round(min(1, max(0, (e.x - ox) / self.w)) * 65535),
                round(min(1, max(0, (e.y - oy) / VIEW_H)) * 65535))

    def touch(self, e, kind):
        x, y = self.xy(e)
        self.q.put(("/touch", {"type": kind, "x": x, "y": y}))

    def move(self, e):
        if time.monotonic() - self.last_move > 0.016:
            self.last_move = time.monotonic()
            self.touch(e, "contact")

    def wheel(self, e):
        x, y = self.xy(e)
        dy = int(65535 * 0.18) * (1 if e.delta > 0 else -1)
        self.q.put(("swipe", (x, y, max(0, min(65535, y + dy)))))

    def key(self, e):
        k = e.keysym if e.keysym in KEYS else e.char.lower() if e.char else ""
        if k in KEYS:
            mods = [SHIFT] if (e.char and e.char.isupper()) or e.char in '!@#$%^&*()_+{}|:"<>?~' else []
            self.q.put(("key", mods + [KEYS[k]]))

    def worker(self):
        for _ in range(3):
            post("/touch", {"type": "release", "x": 0, "y": 0})
        while True:
            kind, arg = self.q.get()
            if kind == "swipe":
                x, y0, y1 = arg
                for i in range(9):
                    post("/touch", {"type": "contact", "x": x, "y": round(y0 + (y1 - y0) * i / 8)})
                    time.sleep(0.012)
                post("/touch", {"type": "release", "x": x, "y": y1})
            elif kind == "key":
                post("/key", {"usages": arg})
                time.sleep(0.03)
                post("/key", {"usages": []})
            else:
                post(kind, arg)

    def tick(self):
        img = self.ph.frame()[1]
        if img is not None:
            rgb = cv2.cvtColor(cv2.resize(img, (self.w, VIEW_H)), cv2.COLOR_BGR2RGB)
            self.view.configure(image=ctk.CTkImage(Image.fromarray(rgb), size=(self.w, VIEW_H)), text="")
        self.after(33, self.tick)


if __name__ == "__main__":
    PhoneControl().mainloop()
