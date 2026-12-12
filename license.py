"""License keys for the Block Party bot.

A key looks like  BB1-<payload>-<signature>  where payload is base64url JSON
{"m": machine id, "d": duration name, "iat": issued, "exp": expires} and the
signature is Ed25519 over the payload text. The bot only holds the PUBLIC key,
so it can check keys but not make them. Keys are made with tools/make_key.py
and the private key, which never goes in this folder.

Block Bot has its own keypair (not Space Man's), so a Space Man key can't be
turned into a Block Bot key.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

PREFIX = "BB1"

# Public half of the signing key (from tools/make_key.py --init).
PUBLIC_KEY_B64 = "RFdtAAB7GK00mCngkNiJAECavnrcXOFfJ1T1ILbPsOw"

DURATIONS = {  # name -> seconds (None = never expires)
    "1day": 1 * 86400,
    "3day": 3 * 86400,
    "7day": 7 * 86400,
    "30day": 30 * 86400,
    "lifetime": None,
}

KEY_FILE = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~"), "blockbot", "license.key")


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def machine_id() -> str:
    """Stable ID for this PC, shown to the user as XXXX-XXXX-XXXX-XXXX."""
    raw = ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                            0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as k:
            raw = winreg.QueryValueEx(k, "MachineGuid")[0]
    except Exception:
        import uuid
        raw = f"{uuid.getnode():012x}"
    h = hashlib.sha256(raw.strip().lower().encode()).hexdigest()[:16].upper()
    return "-".join(h[i:i + 4] for i in range(0, 16, 4))


class LicenseError(Exception):
    pass


def check(key: str, mid: str | None = None, now: float | None = None) -> dict:
    """Return the payload if `key` is valid for this machine, else raise LicenseError."""
    key = (key or "").strip()
    # base64url can contain "-", so split by position: the signature is always 86 chars.
    head = PREFIX + "-"
    if not key.startswith(head) or len(key) < len(head) + 88 or key[-87] != "-":
        raise LicenseError("That doesn't look like a Block Bot key.")
    payload_txt, sig = key[len(head):-87], key[-86:]
    try:
        pub = Ed25519PublicKey.from_public_bytes(_b64d(PUBLIC_KEY_B64))
        pub.verify(_b64d(sig), payload_txt.encode())
        data = json.loads(_b64d(payload_txt))
    except (InvalidSignature, ValueError):
        raise LicenseError("This key isn't valid.")
    if data.get("m") != (mid or machine_id()):
        raise LicenseError("This key is for a different PC.")
    exp = data.get("exp")
    if exp is not None and (now or time.time()) >= exp:
        raise LicenseError("This key has expired.")
    return data


def load_saved() -> str:
    try:
        with open(KEY_FILE, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return ""


def save(key: str) -> None:
    os.makedirs(os.path.dirname(KEY_FILE), exist_ok=True)
    with open(KEY_FILE, "w", encoding="utf-8") as f:
        f.write(key.strip())


def describe(data: dict) -> str:
    exp = data.get("exp")
    if exp is None:
        return "Licensed (lifetime)"
    left = exp - time.time()
    if left > 86400:
        return f"Licensed: {left / 86400:.1f} days left"
    return f"Licensed: {max(0, left) / 3600:.1f} hours left"
