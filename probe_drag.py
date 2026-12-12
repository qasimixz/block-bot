import time, cv2, numpy as np, json
from phone import Phone
from touch import post, P, warm
ph = Phone(log=lambda m: None); ph.start_stream()
while ph.frame()[1] is None: time.sleep(0.1)
W, H = 587, 1265
def mv(x, y, t="contact"):
    a, b = P(x / W, y / H); post({"type": t, "x": a, "y": b})
def glide(a, b, n=20):
    for i in range(1, n + 1):
        t = i / n; mv(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t); time.sleep(0.016)
warm()
start = (293, 957); mv(*start); time.sleep(0.3)
cur = start
for k, pt in enumerate([(293, 957), (293, 800), (293, 650), (150, 650), (450, 500), (300, 1000)]):
    glide(cur, pt); cur = pt; time.sleep(0.6)
    img = ph.frame()[1]; cv2.imwrite(f"frames/probe{k}.png", img)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] > 5) & (hsv[..., 0] < 22) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)
    ys, xs = np.where(m)
    print(k, "finger", pt, "orange bbox x", xs.min(), xs.max(), "y", ys.min(), ys.max(), "center", (xs.min()+xs.max())//2, (ys.min()+ys.max())//2, flush=True)
glide(cur, start); time.sleep(0.2); mv(*start, "release"); ph.stop()
