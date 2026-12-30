"""Background memory: once the camera has seen the wall behind a person, the real wall must come back, also when the camera moves."""
import sys, os, cv2, numpy as np; sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from vanish import Eraser
r = np.random.RandomState(0); wall = cv2.resize(r.randint(40, 215, (45, 80, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST)
def run(pan):
    e = Eraser(fill=lambda im, known: np.zeros_like(im))             # the network is stubbed out: black = invented pixel
    for n in range(40):
        bg = np.roll(wall, -pan*n, 1)[:, :960]; f = bg.copy(); x = 100+15*n; f[200:600, x:x+120] = (0, 0, 255); m = np.zeros((360, 480), np.float32); m[100:300, x//2:x//2+60] = 1
        cov = np.zeros((720, 960), np.float32); o = e.step(f, f.copy(), cov, m, m, m*0, 1.)
    d = np.abs(o[210:590, x+10:x+110].astype(int)-bg[210:590, x+10:x+110]).mean(); red = np.abs(f[210:590, x+10:x+110].astype(int)-bg[210:590, x+10:x+110]).mean()
    assert cov[400, x+60] > .9 and cov[50, 50] == 0; return d, red
for pan in (0, 2):
    d, red = run(pan); print(f'pan {pan}px/frame: error {d:.1f} (person still there would be {red:.0f})'); assert d < (1 if pan == 0 else 15)
print('vanish ok')
