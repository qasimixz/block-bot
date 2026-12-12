"""Checks how well the letter reader does on every labelled board.

    python words_check.py          # leave-one-out: each board is read with templates
                                   # built from all the *other* boards (honest test)
    python words_check.py --saved  # read with the saved words/templates.npz as is
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

import words_templates as WT
import words_vision as WV


def read_errors(name: str, rows: str) -> tuple:
    img = cv2.imread(os.path.join(WT.HERE, "words", name))
    b = WV.read_board(img, need=20)
    rows = rows.split()
    errs, dig_bad, n = [], 0, 0
    for r in range(WV.N):
        for c in range(WV.N):
            if b.boxes[r, c] is None:
                continue
            n += 1
            want, got = rows[r][c], b.letters[r][c]
            if want != got:
                errs.append(f"{want}->{got}@{r}{c}({b.conf[r, c]:.2f},d{b.digits[r][c]})")
            if b.digits[r][c] != WV.VALUES[want]:
                dig_bad += 1
    return errs, dig_bad, n


def main():
    saved = "--saved" in sys.argv
    tot_e = tot_d = tot_n = 0
    for name, rows in WT.LABELLED.items():
        if not saved:
            t = WT.build(*WT.real_samples(exclude=(name,)), quiet=True)
            WV._T = t
        errs, dbad, n = read_errors(name, rows)
        tot_e += len(errs)
        tot_d += dbad
        tot_n += n
        print(f"{name:16s} letters wrong {len(errs):2d}/{n}  numbers wrong {dbad:2d}  {' '.join(errs)}")
    print(f"TOTAL letters wrong {tot_e}/{tot_n}, point numbers wrong {tot_d}/{tot_n}")
    WV._T = None


if __name__ == "__main__":
    main()
