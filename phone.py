"""iPhone link: mirror the screen and send taps.

Uses pymobiledevice3's built-in screen server (iOS 27+, no jailbreak):

    pymobiledevice3 developer core-device display serve-web

That server streams the screen as HEVC on /stream.bin and accepts taps on
POST /touch. This module starts it, decodes the stream with PyAV, keeps the
newest frame, and sends taps.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

import av
import numpy as np

import vision

HOST = "127.0.0.1"
PORT = 8080


# ----------------------------------------------------------------------
# Stream decoding
# ----------------------------------------------------------------------
def hvcc_to_annexb(hvcc: bytes) -> bytes:
    """Pull VPS/SPS/PPS out of an hvcC record as Annex-B (start-code) NALs."""
    out = bytearray()
    pos = 22
    num_arrays = hvcc[pos]
    pos += 1
    for _ in range(num_arrays):
        pos += 1  # array_completeness + NAL type
        count = int.from_bytes(hvcc[pos:pos + 2], "big")
        pos += 2
        for _ in range(count):
            n = int.from_bytes(hvcc[pos:pos + 2], "big")
            pos += 2
            out += b"\x00\x00\x00\x01" + hvcc[pos:pos + n]
            pos += n
    return bytes(out)


def lp_to_annexb(data: bytes) -> bytes:
    """4-byte length-prefixed NALs -> Annex-B."""
    out = bytearray()
    pos = 0
    while pos + 4 <= len(data):
        n = int.from_bytes(data[pos:pos + 4], "big")
        pos += 4
        out += b"\x00\x00\x00\x01" + data[pos:pos + n]
        pos += n
    return bytes(out)


class StreamDecoder:
    """Feed it /stream.bin messages; it calls on_frame(bgr ndarray)."""

    def __init__(self, on_frame: Callable[[np.ndarray], None]):
        self.on_frame = on_frame
        self.params = b""
        self.ctx = None
        self.got_key = False
        self.buf = bytearray()

    def set_config(self, description_b64: str) -> None:
        self.params = hvcc_to_annexb(base64.b64decode(description_b64))
        self._reset()

    def _reset(self) -> None:
        self.ctx = av.CodecContext.create("hevc", "r")
        self.ctx.thread_type = "NONE"   # lowest latency
        self.got_key = False

    def feed(self, chunk: bytes) -> None:
        self.buf += chunk
        while len(self.buf) >= 5:
            n = int.from_bytes(self.buf[:4], "big")
            if len(self.buf) < 4 + n:
                return
            mtype = self.buf[4]
            data = bytes(self.buf[5:4 + n])
            del self.buf[:4 + n]
            self._message(mtype, data)

    def _message(self, mtype: int, data: bytes) -> None:
        if mtype == 3:  # new decoder config (display switched)
            info = json.loads(data)
            self.set_config(info["description"])
            return
        if mtype in (4, 5):  # rotation / online state
            return
        if mtype == 2 or self.ctx is None:
            self._reset()
        key = mtype in (0, 2)
        if key:
            self.got_key = True
        if not self.got_key:
            return
        payload = (self.params if key else b"") + lp_to_annexb(data)
        try:
            frames = self.ctx.decode(av.Packet(payload))
        except av.error.FFmpegError:
            self.got_key = False   # wait for the next keyframe
            return
        # Hand over the raw decoded frame; converting it to pixels is done
        # later, only for the frame the bot actually looks at. Decoding must
        # keep up with the stream or a backlog (= delay) builds up.
        for f in frames:
            self.on_frame(f)


def crop_padding(img: np.ndarray) -> np.ndarray:
    """Under fast motion the phone can shrink the picture into the top-left
    corner with flat padding; cut that padding off."""
    h, w = img.shape[:2]
    gray = img.mean(axis=2)
    col_std = gray.std(axis=0)
    row_std = gray.std(axis=1)
    x1 = w
    while x1 > w // 3 and col_std[x1 - 1] < 1.5:
        x1 -= 1
    y1 = h
    while y1 > h // 3 and row_std[y1 - 1] < 1.5:
        y1 -= 1
    if x1 < w - 4 or y1 < h - 4:
        return img[:y1, :x1]
    return img


# ----------------------------------------------------------------------
# Phone connection
# ----------------------------------------------------------------------
class Phone:
    def __init__(self, log: Callable[[str], None] = print, port: int = PORT):
        self.log = log
        self.port = port
        self.server: Optional[subprocess.Popen] = None
        self.latest: Optional[np.ndarray] = None
        self._raw = None
        self._conv_id = -1
        self.frame_time = 0.0
        self.frame_id = 0
        self.fps = 0.0
        self._stop = threading.Event()
        self._reader: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._conv_lock = threading.Lock()
        self.connecting = False      # connect() handles restarts itself while this is set
        self._touch_conn: Optional[http.client.HTTPConnection] = None

    # -- server --------------------------------------------------------
    @staticmethod
    def tunnel_udids() -> list:
        """UDIDs that the admin tunnel (tunneld) currently has a tunnel for."""
        try:
            conn = http.client.HTTPConnection("127.0.0.1", 49151, timeout=2)
            conn.request("GET", "/")
            data = json.loads(conn.getresponse().read())
            conn.close()
            return list(data.keys())
        except (OSError, ValueError, http.client.HTTPException):
            return []

    @staticmethod
    def tunneld_running() -> bool:
        """Is the admin tunnel program itself up (even with no phone plugged in)?"""
        try:
            conn = http.client.HTTPConnection("127.0.0.1", 49151, timeout=2)
            conn.request("GET", "/")
            conn.getresponse().read()
            conn.close()
            return True
        except (OSError, http.client.HTTPException):
            return False

    def ensure_tunnel(self, timeout: float = 40) -> str:
        """Start the admin tunnel if it isn't running (Windows asks for admin
        once) and return the phone's UDID."""
        udids = self.tunnel_udids()
        if not udids and self.tunneld_running():
            # the tunnel program is up but sees no phone: it's unplugged. Wait for it
            # instead of launching another admin tunnel (that pops up a prompt).
            t0 = time.monotonic()
            while not udids and time.monotonic() - t0 < timeout:
                time.sleep(1)
                udids = self.tunnel_udids()
            if not udids:
                raise RuntimeError("phone not plugged in - waiting for it")
        if not udids:
            # run it as `python.exe -m pymobiledevice3`: python.exe is signed (Smart App
            # Control blocks the unsigned pymobiledevice3.exe launcher) and it also works
            # in the no-install download, which has no pymobiledevice3.exe at all.
            exe = sys.executable
            if exe.lower().endswith("pythonw.exe"):
                exe = exe[:-len("pythonw.exe")] + "python.exe"
            self.log("starting the admin tunnel - approve the Windows admin prompt")
            import ctypes
            ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, "-m pymobiledevice3 remote tunneld", None, 7)
            t0 = time.monotonic()
            while not udids and time.monotonic() - t0 < timeout:
                time.sleep(1)
                udids = self.tunnel_udids()
        if not udids:
            raise RuntimeError("no iPhone tunnel - is the phone plugged in, unlocked and trusted?")
        self.log(f"tunnel ready for {udids[0]}")
        return udids[0]

    def reset_tunnel(self) -> None:
        """Ask the admin tunnel to drop and rebuild the phone's tunnel (a stale
        tunnel shows up as 'the device is unreachable')."""
        for udid in self.tunnel_udids():
            for path in (f"/cancel?udid={udid}", f"/start-tunnel?udid={udid}&connection_type=usbmux"):
                try:
                    conn = http.client.HTTPConnection("127.0.0.1", 49151, timeout=30)
                    conn.request("GET", path)
                    conn.getresponse().read()
                    conn.close()
                except (OSError, http.client.HTTPException):
                    pass
            self.log("phone tunnel rebuilt")

    # -- firewall -------------------------------------------------------
    FW_RULE = "Block Bot phone video"

    @staticmethod
    def _listener_exe() -> str:
        """The python.exe that actually opens the video socket (in a venv the
        Scripts\\python.exe launcher hands over to the base python.exe)."""
        exe = getattr(sys, "_base_executable", "") or sys.executable
        if exe.lower().endswith("pythonw.exe"):
            exe = exe[:-len("pythonw.exe")] + "python.exe"
        return os.path.abspath(exe)

    @staticmethod
    def _ps(script: str, timeout: float = 60):
        return subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True,
                              text=True, errors="replace", timeout=timeout,
                              creationflags=subprocess.CREATE_NO_WINDOW)

    def firewall_ok(self) -> bool:
        """Does our firewall rule exist for this python.exe?"""
        try:
            r = self._ps(f"(Get-NetFirewallRule -DisplayName '{self.FW_RULE}' -ErrorAction SilentlyContinue "
                         "| Get-NetFirewallApplicationFilter).Program", timeout=30)
        except (OSError, subprocess.SubprocessError):
            return True        # can't tell - don't nag
        exe = self._listener_exe().lower()
        return any(line.strip().lower() == exe for line in r.stdout.splitlines())

    def ensure_firewall(self) -> None:
        """The phone sends its screen as UDP packets over the USB link. Windows
        Firewall drops those unless python.exe is allowed in: on a new PC (or a new
        unzip folder) the 'allow access' pop-up was never answered, or was
        cancelled, which even adds a Block rule. Add one narrow Allow rule (UDP,
        this python.exe, only from the phone link's fd00::/8 addresses) and drop
        Block rules for this exact python.exe. Asks for admin once."""
        if os.name != "nt" or self.firewall_ok():
            return
        exe = self._listener_exe().replace("'", "''")
        script = (
            f"$p = '{exe}'\n"
            f"Get-NetFirewallRule -DisplayName '{self.FW_RULE}' -ErrorAction SilentlyContinue | Remove-NetFirewallRule\n"
            "Get-NetFirewallApplicationFilter | Where-Object { $_.Program -ieq $p } | Get-NetFirewallRule "
            "| Where-Object { $_.Direction -eq 'Inbound' -and $_.Action -eq 'Block' } | Remove-NetFirewallRule\n"
            f"New-NetFirewallRule -DisplayName '{self.FW_RULE}' -Direction Inbound -Action Allow -Program $p "
            "-Protocol UDP -RemoteAddress fd00::/8 -Profile Any "
            "-Description 'Lets the iPhone screen picture (USB link) reach Block Bot.' | Out-Null\n"
        )
        enc = base64.b64encode(script.encode("utf-16-le")).decode()
        self.log("letting the phone picture through Windows Firewall - approve the Windows admin prompt")
        import ctypes
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", "powershell.exe",
                                                 f"-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden "
                                                 f"-EncodedCommand {enc}", None, 0)
        if rc <= 32:          # prompt declined or failed
            self.log("firewall not changed - if no picture shows, allow Python in Windows Firewall")
            return
        t0 = time.monotonic()
        while time.monotonic() - t0 < 60:
            time.sleep(2)
            if self.firewall_ok():
                self.log("firewall ready")
                return
        self.log("firewall not changed - if no picture shows, allow Python in Windows Firewall")

    def start_server(self, udid: str = "") -> None:
        """Video-only screen server over the admin tunnel (see screen_server.py)."""
        here = os.path.dirname(os.path.abspath(__file__))
        exe = sys.executable
        if exe.lower().endswith("pythonw.exe"):          # the screen server gets no video under pythonw
            exe = exe[:-len("pythonw.exe")] + "python.exe"
        cmd = [exe, "-u", os.path.join(here, "screen_server.py"), "--port", str(self.port)]
        if udid:
            cmd += ["--udid", udid]
        self.log("starting screen server")
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.server = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace", creationflags=flags)
        threading.Thread(target=self._pipe_server_log, daemon=True).start()

    def _pipe_server_log(self) -> None:
        assert self.server and self.server.stdout
        for line in self.server.stdout:
            line = line.rstrip()
            if line:
                self.log("[phone] " + line)
        self.log(f"[phone] screen server exited (code {self.server.poll()})")

    def _kill_servers(self) -> None:
        """Stop our screen server and any other one holding port 8080."""
        if self.server is not None and self.server.poll() is None:
            self.server.kill()
        if os.name == "nt":
            subprocess.run(["powershell", "-NoProfile", "-Command",
                            "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'screen_server.py' } "
                            "| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }"],
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)

    def server_alive(self) -> bool:
        return self.server is not None and self.server.poll() is None

    def server_reachable(self) -> bool:
        """Is a screen server already answering on our port?"""
        try:
            conn = http.client.HTTPConnection(HOST, self.port, timeout=2)
            conn.request("GET", "/codec")
            conn.getresponse().read()
            conn.close()
            return True
        except (OSError, http.client.HTTPException):
            return False

    def connect(self) -> None:
        """Everything needed to see and tap the phone: admin tunnel, screen
        server (reusing one that's already running), stream, tap warm-up."""
        self.connecting = True
        try:
            self._connect()
        finally:
            self.connecting = False

    def _connect(self) -> None:
        try:
            self.ensure_firewall()
        except Exception as e:  # noqa: BLE001 - never block connecting on this
            self.log(f"firewall check skipped ({e})")
        if self.server_reachable():
            self.log("screen server already running - using it")
        else:
            udid = self.ensure_tunnel()
            self.start_server(udid)
        self.start_stream()
        for attempt in range(3):
            t0 = time.monotonic()
            while self.frame()[1] is None and time.monotonic() - t0 < 25:
                time.sleep(0.1)
            if self.frame()[1] is not None:
                break
            # The phone sometimes won't start a new screen session right after
            # the last one closed: restart the screen server after a pause.
            self.log(f"no picture yet - restarting the screen server (try {attempt + 2}/4)")
            self._kill_servers()
            if attempt:
                self.reset_tunnel()
            time.sleep(6)
            self.start_server(self.ensure_tunnel())
        if self.frame()[1] is None:
            self.stop()
            raise RuntimeError("still no picture from the phone - unplug it, plug it back in, and press Connect "
                               "(and stop any AirPlay / screen mirroring on the phone)")
        self.warm_up()
        self.log("connected - ready")

    # -- stream --------------------------------------------------------
    def _get(self, path: str, timeout: float = 5.0):
        conn = http.client.HTTPConnection(HOST, self.port, timeout=timeout)
        conn.request("GET", path)
        return conn, conn.getresponse()

    def start_stream(self) -> None:
        self._stop.clear()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _store(self, frame) -> None:
        with self._lock:
            self._raw = frame
            self.frame_id += 1
            self.frame_time = time.monotonic()

    def _revive(self) -> None:
        """The screen server is gone (phone hiccup, crash): start a fresh one."""
        if not self.tunnel_udids() and self.tunneld_running():
            if not getattr(self, "_said_unplugged", False):
                self.log("phone unplugged - waiting for it to come back")
                self._said_unplugged = True
            return
        self._said_unplugged = False
        self.log("screen server is down - restarting it")
        try:
            self._kill_servers()
            self.reset_tunnel()
            time.sleep(3)
            if self._stop.is_set():          # Connect was pressed meanwhile; it starts its own
                return
            self.start_server(self.ensure_tunnel())
            self.warmed = False
        except Exception as e:  # noqa: BLE001
            self.log(f"restart failed ({e}) - check the phone is plugged in and unlocked")

    def live(self) -> bool:
        """Is a fresh picture coming in right now?"""
        return self._raw is not None and time.monotonic() - self.frame_time < 3

    def _read_loop(self) -> None:
        count, t0 = 0, time.monotonic()
        down_since = None
        while not self._stop.is_set():
            try:
                conn, r = self._get("/codec")
                if r.status != 200:
                    r.read()
                    conn.close()
                    time.sleep(1)
                    continue
                codec = json.loads(r.read())
                conn.close()

                def got(img):
                    nonlocal count, t0
                    self._store(img)
                    count += 1
                    now = time.monotonic()
                    if now - t0 >= 1.0:
                        self.fps = count / (now - t0)
                        count, t0 = 0, now

                dec = StreamDecoder(got)
                dec.set_config(codec["description"])
                conn, r = self._get("/stream.bin", timeout=10)
                if r.status != 200:
                    self.log(f"stream not ready ({r.status}), retrying")
                    r.read()
                    conn.close()
                    time.sleep(1)
                    continue
                self.log("screen stream connected")
                down_since = None
                while not self._stop.is_set():
                    chunk = r.read1(65536)
                    if not chunk:
                        break
                    dec.feed(chunk)
                conn.close()
                if not self._stop.is_set():
                    self.log("screen stream ended, reconnecting")
            except (OSError, http.client.HTTPException, ValueError, KeyError) as e:
                if not self._stop.is_set():
                    now = time.monotonic()
                    down_since = down_since or now
                    if now - down_since > 6 and not self.connecting and not self.server_reachable():
                        self._revive()
                        down_since = time.monotonic() + 20   # give the new server time to start
                    else:
                        self.log(f"waiting for screen server ({type(e).__name__})")
                    time.sleep(1.5)

    def frame(self):
        """Newest frame as a small BGR image (vision's 590x1280), converted
        only once per new frame."""
        with self._lock:
            fid, raw = self.frame_id, self._raw
        if raw is None:
            return fid, None
        # the window and the bot both ask for frames: convert one at a time
        with self._conv_lock:
            if fid != self._conv_id:
                img = raw.reformat(width=vision.REF_W, height=vision.REF_H, format="bgr24").to_ndarray()
                img = crop_padding(img)
                self.latest = img
                self._conv_id = fid
            return fid, self.latest

    # -- input ---------------------------------------------------------
    def _post(self, body: str) -> bool:
        for attempt in range(2):
            try:
                if self._touch_conn is None:
                    self._touch_conn = http.client.HTTPConnection(HOST, self.port, timeout=2)
                    self._touch_conn.connect()
                    # no Nagle: send each tap immediately
                    import socket
                    self._touch_conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._touch_conn.request("POST", "/touch", body, {"Content-Type": "application/json"})
                self._touch_conn.getresponse().read()
                return True
            except (OSError, http.client.HTTPException):
                self._touch_conn = None
        return False

    def warm_up(self) -> None:
        """The phone drops the first touches while it authorises the touch
        surface. Send finger-lift reports (they press nothing) until that's
        done, so the first real tap lands."""
        for _ in range(3):
            self._post(json.dumps({"type": "release", "x": 32768, "y": 1000}))
            time.sleep(0.4)
        self.warmed = True

    def tap_norm(self, nx: float, ny: float) -> None:
        if not getattr(self, "warmed", False):
            self.warm_up()
        body = json.dumps({"type": "tap",
                           "x": max(0, min(65535, round(nx * 65535))),
                           "y": max(0, min(65535, round(ny * 65535)))})
        if not self._post(body):
            self.log("tap failed")
        return
        for attempt in range(2):
            try:
                if self._touch_conn is None:
                    self._touch_conn = http.client.HTTPConnection(HOST, self.port, timeout=2)
                self._touch_conn.request("POST", "/touch", body, {"Content-Type": "application/json"})
                self._touch_conn.getresponse().read()
                return
            except (OSError, http.client.HTTPException):
                self._touch_conn = None
        self.log("tap failed")

    def tap_button(self, which: str) -> None:
        x, y = vision.LEFT_BTN if which == "left" else vision.RIGHT_BTN
        self.tap_norm(x / vision.REF_W, y / vision.REF_H)

    # -- shutdown ------------------------------------------------------
    def stop(self) -> None:
        self._stop.set()
        if self.server_alive():
            self.server.terminate()
            try:
                self.server.wait(5)
            except subprocess.TimeoutExpired:
                self.server.kill()
        self.server = None
