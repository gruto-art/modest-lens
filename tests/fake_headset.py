"""Plays a clip through the server exactly as the headset would, reports round trip. usage: fake_headset.py clip.mp4 out.jpg [frames]"""
import socket, struct, sys, time, cv2, numpy as np
c = socket.create_connection(('127.0.0.1', 8799)); v = cv2.VideoCapture(sys.argv[1]); T = []; drawn = 0; N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
def rd(n):
    b = b''
    while len(b) < n: d = c.recv(n-len(b)); assert d, 'server closed'; b += d
    return b
for _ in range(N):
    ok, f = v.read()
    if not ok: break
    f = cv2.resize(f, (1280, 720)); t = time.perf_counter(); j = cv2.imencode('.jpg', f, [1, 85])[1].tobytes(); c.sendall(struct.pack('<I', len(j))+j)
    n = struct.unpack('<I', rd(4))[0]; col = rd(n) if n else None; m = struct.unpack('<I', rd(4))[0]; al = rd(m) if m else None
    T.append(time.perf_counter()-t)
    if col:
        drawn += 1; a = cv2.imdecode(np.frombuffer(al, np.uint8), 0)[..., None]/255.; f = (f*(1-a)+cv2.imdecode(np.frombuffer(col, np.uint8), 1)*a).astype(np.uint8)
cv2.imwrite(sys.argv[2], f); print(f'{len(T)} frames, garment drawn on {drawn}, round trip median {np.median(T)*1e3:.0f} ms, p95 {np.percentile(T, 95)*1e3:.0f} ms'); assert drawn
