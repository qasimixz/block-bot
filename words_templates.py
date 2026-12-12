"""Builds words/templates.npz: what each letter and point number looks like.

    python words_templates.py

Real tiles come from labelled screenshots (LABELLED below, plus any png saved in
words/learned/ named like  <anything>_<LETTER>.png  or  <anything>_joker.png
holding one tile face; the bot saves those itself once the game accepts a word
that used the tile).
Letters never seen yet (and the joker "*") are drawn with the Windows font that
best matches the game's real letters, so they can still be told apart.
"""
from __future__ import annotations

import glob
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import words_vision as WV

HERE = os.path.dirname(os.path.abspath(__file__))
VID = os.path.join(HERE, "words", "video")
LEARNED = os.path.join(HERE, "words", "learned")

# board screenshots (rows top to bottom): video/ from the first screen recording,
# phone/ from the bot's own phone frames on 2026-12-07 (checked by eye)
LABELLED = {
    "video/b08.png": "AHHXH IEORA OVMIE LEEEL DWUSN",
    "video/b25.png": "AOGSH IEOHA OVYIE LEEEL DWUSN",
    "video/b33.png": "INASH AUGHA IOOIE OEEEL DWUSN",
    "video/b66.png": "OIRSH AEHHA IRGIE ANEEL IUUSN",
    "video/b93.png": "OIRAH AEHLI IRGHJ ANEEE IUUSN",
    "video/b100.png": "OGOSW AIRAH IEHLI ANGHJ IUUSE",
    "video/b108.png": "ORURW AIRIH IEHSI ANGHJ IUUSE",
    "phone/p1.png": "GTEXS NNMRR TTNNE NOIMI OOCAX",
    "phone/p2.png": "TETRV TOELL HMEIU DFNLO RARWC",
    "phone/p3.png": "IEDMH EOAAT GAUGE IVEEA BEMIP",
    "phone/p4.png": "SEUTI ENACE NLMLK LSLEA OOOUL",
    "phone/p5.png": "STITT EENSI NNLCK LLPLA OOUEL",
    "phone/p6.png": "SESET ETTTI NNACK LLRLA OOUEL",
    "phone/p7.png": "IAOTY TIIYP BFOCL ANMND TFTLH",
}
FONTS = ["arialbd.ttf", "segoeuib.ttf", "seguisb.ttf", "verdanab.ttf", "tahomabd.ttf", "calibrib.ttf",
         "bahnschrift.ttf"]


def real_samples(exclude=()):
    L, D = {}, {}
    for name, rows in LABELLED.items():
        if name in exclude:
            continue
        img = cv2.imread(os.path.join(HERE, "words", name))
        grid, pitch = WV.find_tiles(img, need=20)
        assert grid is not None, name
        rows = rows.split()
        for r in range(WV.N):
            for c in range(WV.N):
                if grid[r, c] is None:
                    continue
                lg, dg = WV.glyphs(img, grid[r, c])
                ch = rows[r][c]
                if lg is not None:
                    L.setdefault(ch, []).append(lg)
                if dg is not None:
                    D.setdefault(WV.VALUES[ch], []).append(dg)
    for p in glob.glob(os.path.join(LEARNED, "*_*.png")):
        tag = os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[1]
        ch = "*" if tag.lower() == "joker" else tag.upper()
        if len(ch) != 1:
            continue
        face = cv2.imread(p)
        lg, dg = WV.glyphs(face, (0, 0, face.shape[1], face.shape[0]))
        if lg is not None:
            L.setdefault(ch, []).append(lg)
        if dg is not None and ch in WV.VALUES and ch != "*":
            D.setdefault(WV.VALUES[ch], []).append(dg)
    return L, D


def font_glyph(font: str, ch: str, gw=WV.GW, gh=WV.GH):
    f = ImageFont.truetype(os.path.join(r"C:\Windows\Fonts", font), 120)
    im = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(im).text((30, 20), ch, font=f, fill=255)
    a = (np.array(im) > 128).astype(np.uint8)
    return WV._norm_glyph(a, gw, gh)


def build(L: dict, D: dict, quiet: bool = False) -> dict:
    """Template bank from real samples (letters never seen are drawn with a font)."""
    say = (lambda *a: None) if quiet else print
    mean = {ch: np.mean(v, axis=0) for ch, v in L.items()}
    say("real letters:", "".join(sorted(mean)), " digits:", sorted(D))
    # which font reads the game's real tiles best on its own? (font-only templates;
    # Segoe UI Bold read all 172 tiles of the first recording right, Arial Bold 165)
    best = None
    for f in FONTS:
        try:
            fb = np.array([font_glyph(f, ch) for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ*"])
        except OSError:
            continue
        ok = sum("ABCDEFGHIJKLMNOPQRSTUVWXYZ*"[int(WV._match(g, fb).argmax())] == ch
                 for ch, gs in L.items() for g in gs)
        say(f"  {f:16s} {ok}/{sum(len(v) for v in L.values())}")
        if best is None or ok > best[1]:
            best = (f, ok)
    font = best[0]
    say("closest font:", font)
    letters, bank = [], []
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ*":
        if ch in mean:
            letters.append(ch)
            bank.append(mean[ch])
        else:
            letters.append(ch)
            bank.append(font_glyph(font, ch))
    digits, dbank = [], []
    for v in (1, 2, 3, 4, 5, 8, 10):
        digits.append(v)
        dbank.append(np.mean(D[v], axis=0) if v in D else font_glyph(font, str(v), 24, 24))
    return {"letters": letters, "L": np.array(bank, np.float32), "digits": digits,
            "D": np.array(dbank, np.float32), "made": [ch for ch in letters if ch not in mean],
            "dmade": [v for v in digits if v not in D]}


def main():
    t = build(*real_samples())
    np.savez(WV.TEMPLATES, letters=np.array(t["letters"]), L=t["L"], digits=np.array(t["digits"]), D=t["D"],
             made=np.array(t["made"]))
    WV._T = None
    print("saved", WV.TEMPLATES, "- font-made:", "".join(t["made"]), "digits", t["dmade"])


if __name__ == "__main__":
    main()
