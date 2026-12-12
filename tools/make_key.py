"""Make Block Bot license keys. Keep the private key OFF GitHub and out of this folder.

First time only (creates the signing keypair and prints the public key to paste
into license.py):
    python tools/make_key.py --init

Make a key:
    python tools/make_key.py 2C06-6CB8-FF53-EE44 3day

The private key lives at %USERPROFILE%\\BlockBot_keys\\private_key.pem unless
you set BLOCKBOT_PRIVATE_KEY to another path.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import license  # noqa: E402

KEY_PATH = os.environ.get("BLOCKBOT_PRIVATE_KEY") or os.path.join(
    os.path.expanduser("~"), "BlockBot_keys", "private_key.pem")


def init():
    if os.path.exists(KEY_PATH):
        sys.exit(f"{KEY_PATH} already exists; not overwriting it.")
    priv = Ed25519PrivateKey.generate()
    os.makedirs(os.path.dirname(KEY_PATH), exist_ok=True)
    with open(KEY_PATH, "wb") as f:
        f.write(priv.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                   serialization.NoEncryption()))
    pub = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    print(f"Private key saved to {KEY_PATH} (back it up, never share it)")
    print(f'PUBLIC_KEY_B64 = "{license._b64e(pub)}"')


def make(mid: str, duration: str) -> str:
    mid = mid.strip().upper()
    if not re.fullmatch(r"[0-9A-F]{4}(-[0-9A-F]{4}){3}", mid):
        sys.exit("Machine ID should look like 2C06-6CB8-FF53-EE44")
    if duration not in license.DURATIONS:
        sys.exit(f"Duration must be one of: {', '.join(license.DURATIONS)}")
    with open(KEY_PATH, "rb") as f:
        priv = serialization.load_pem_private_key(f.read(), password=None)
    now = int(time.time())
    secs = license.DURATIONS[duration]
    data = {"m": mid, "d": duration, "iat": now, "exp": None if secs is None else now + secs}
    payload = license._b64e(json.dumps(data, separators=(",", ":")).encode())
    sig = license._b64e(priv.sign(payload.encode()))
    key = f"{license.PREFIX}-{payload}-{sig}"
    license.check(key, mid=mid)  # sanity check against the public key in license.py
    return key


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true")
    ap.add_argument("machine_id", nargs="?")
    ap.add_argument("duration", nargs="?", default="7day")
    a = ap.parse_args()
    if a.init:
        init()
    elif a.machine_id:
        print(make(a.machine_id, a.duration))
    else:
        ap.print_help()
