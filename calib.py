import time, cv2, numpy as np, json, sys
from phone import Phone
from touch import post, P, warm
ph = Phone(log=lambda m: None); ph.start_stream()
while ph.frame()[1] is None: time.sleep(0.1)
W, H = 587, 1265
grab = tuple(map(int, sys.argv[1:3])) if len(sys.argv) > 2 else (293, 957)
hue = tuple(map(int, sys.argv[3:5])) if len(sys.argv) > 4 else (9, 22)
def mv(x, y, t="contact"):
    a, b = P(x / W, y / H); post({"type": t, "x": a, "y": b})
def glide(a, b, n=12):
    for i in range(1, n + 1):
        t = i / n; mv(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t); time.sleep(0.016)
def bbox(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= hue[0]) & (hsv[..., 0] <= hue[1]) & (hsv[..., 1] > 150) & (hsv[..., 2] > 170)
    m[:, :40] = 0; m[:, 547:] = 0; m[:150] = 0; m[1120:] = 0
    ys, xs = np.where(m)
    if len(xs) < 50: return None
    return [int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())]
warm(); mv(*grab); time.sleep(0.3); cur = grab; out = []
for y in (1000, 900, 800, 700, 600, 500):
    for x in (80, 190, 293, 400, 510):
        glide(cur, (x, y)); cur = (x, y); time.sleep(0.45)
        b = bbox(ph.frame()[1]); out.append([x, y, b]); print(x, y, b, flush=True)
glide(cur, grab); time.sleep(0.3); mv(*grab, "release"); ph.stop()
json.dump(out, open(sys.argv[5] if len(sys.argv) > 5 else "calib.json", "w"))
