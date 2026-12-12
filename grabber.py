"""Save frames from the running screen server.  python grabber.py <count> <interval_s> [prefix]"""
import sys, time, cv2
from phone import Phone
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
gap = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
pre = sys.argv[3] if len(sys.argv) > 3 else "f"
p = Phone(log=lambda m: None); p.start_stream()
t0 = time.monotonic()
while p.frame()[1] is None and time.monotonic() - t0 < 25: time.sleep(0.1)
if p.frame()[1] is None: print("no frames"); sys.exit(1)
for i in range(n):
    fid, img = p.frame()
    cv2.imwrite(f"frames/{pre}{i:03d}.png", img); print(f"frames/{pre}{i:03d}.png", img.shape, f"{p.fps:.0f}fps", flush=True)
    time.sleep(gap)
p.stop()
