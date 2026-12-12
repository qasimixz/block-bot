"""Touch helpers over the screen server.  python touch.py tap <nx> <ny>"""
import json, sys, time, http.client
def post(body):
    c = http.client.HTTPConnection("127.0.0.1", 8080, timeout=3)
    c.request("POST", "/touch", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse(); r.read(); c.close(); return r.status
def P(nx, ny): return max(0, min(65535, round(nx * 65535))), max(0, min(65535, round(ny * 65535)))
def tap(nx, ny):
    x, y = P(nx, ny); post({"type": "contact", "x": x, "y": y}); time.sleep(0.05); post({"type": "release", "x": x, "y": y})
def warm():
    for _ in range(3): post({"type": "release", "x": 0, "y": 0}); time.sleep(0.1)
def drag(ax, ay, bx, by, steps=14, dt=0.016, hold=0.06):
    x, y = P(ax, ay); post({"type": "contact", "x": x, "y": y}); time.sleep(hold)
    for i in range(1, steps + 1):
        t = i / steps; x, y = P(ax + (bx - ax) * t, ay + (by - ay) * t); post({"type": "contact", "x": x, "y": y}); time.sleep(dt)
    time.sleep(hold); post({"type": "release", "x": x, "y": y})
if __name__ == "__main__":
    warm()
    if sys.argv[1] == "tap": tap(float(sys.argv[2]), float(sys.argv[3]))
    elif sys.argv[1] == "drag": drag(*map(float, sys.argv[2:6]))
