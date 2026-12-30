"""python src/run.py media/x.mp4 -o out/x.mp4 [--start S --end S] [--still N,N out.jpg]   |   python src/run.py cam"""
import argparse, cv2, numpy as np, subprocess, shutil, time, os
from lens import Lens, boxes
A = argparse.ArgumentParser(); A.add_argument('src'); A.add_argument('-o', default='out/demo.mp4'); A.add_argument('--start', type=int, default=0)
A.add_argument('--end', type=int, default=10**9); A.add_argument('--stills', default=''); A.add_argument('--height', type=int, default=720); A.add_argument('--look', default='sleeves', choices=['sleeves', 'hijab', 'none'])
A.add_argument('--vanish', action='append', default=[], metavar='X,Y', help='remove whoever stands at this point (0..1); may repeat. In cam mode: click a person'); a = A.parse_args()
cam = a.src == 'cam'; c = cv2.VideoCapture(0 if cam else a.src); fps = c.get(5) or 30
if a.start: c.set(1, a.start)
L = Lens(a.look, [tuple(map(float, v.split(','))) for v in a.vanish]); T = []; n = a.start; want = {int(x) for x in a.stills.split(',') if x}; pipe = None
FF = os.environ.get('FFMPEG') or shutil.which('ffmpeg') or os.path.expanduser('~/miniforge3/envs/dlc/bin/ffmpeg')
def grab():
    ok, f = c.read()
    if ok and f.shape[0] != a.height: f = cv2.resize(f, (round(f.shape[1]*a.height/f.shape[0]/2)*2, a.height), interpolation=cv2.INTER_AREA)
    return f if ok else None
nxt = grab()
while n < a.end and nxt is not None:
    f = nxt; nxt = grab()
    o, cov = L.step(f, nxt); T.append(dict(L.t)); ms = np.median([t['total'] for t in T[-15:]])
    b = boxes(f, L.live); r = o.copy()
    cv2.rectangle(r, (0, r.shape[0]-34), (225, r.shape[0]), (25, 25, 25), -1)
    cv2.putText(r, (f'{ms:.0f} ms  {1000/ms:.0f} fps' if cov.max() > 0 else 'scanning'), (12, r.shape[0]-11), 0, .6, (255, 255, 255), 1, cv2.LINE_AA)
    s = np.hstack([b, r])
    if cam:
        cv2.imshow('ModestLens  (q = quit)', s); w = f.shape[1]
        cv2.setMouseCallback('ModestLens  (q = quit)', lambda e, x, y, *_: e == cv2.EVENT_LBUTTONDOWN and L.pick.append((x % w/w, y/a.height)))
        if cv2.waitKey(1) & 255 == ord('q'): break
    elif want:
        if n in want: cv2.imwrite(f'{a.o}_{n}.jpg', s)
    else:
        if pipe is None: pipe = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{s.shape[1]}x{s.shape[0]}', '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', a.o], stdin=subprocess.PIPE)
        pipe.stdin.write(s.tobytes())
    n += 1
if pipe: pipe.stdin.close(); pipe.wait()
W = T[5:] or T; print(f'{len(T)} frames', {k: round(float(np.median([t[k] for t in W])), 1) for k in W[0]}, 'p95', round(float(np.percentile([t['total'] for t in W], 95)), 1))
for q in L.tr: print('track', q.id, q.status, 'female', round(float(np.median(q.f)), 2) if q.f else None, 'age median', round(float(np.median(q.a))) if q.a else None, 'p20', round(float(np.percentile(q.a, 20))) if q.a else None, 'n', len(q.a))
