"""Headset bridge. Quest sends camera JPEGs, gets back only the garment layer (colour + alpha) to draw over passthrough.
Protocol, little endian:  -> u32 len, jpeg    <- u32 len_color, jpeg, u32 len_alpha, jpeg   (len_color 0 = nothing to draw)
Listens on localhost only: use `adb reverse tcp:8799 tcp:8799` over USB. Frames are never stored."""
import socket, struct, sys, cv2, numpy as np
from lens import Lens
def rd(c, n):
    b = b''
    while len(b) < n:
        d = c.recv(n-len(b))
        if not d: raise ConnectionError
        b += d
    return b
def serve(port=8799, look='sleeves', vanish=()):
    s = socket.create_server(('127.0.0.1', port)); print('ready on 127.0.0.1:%d' % port, flush=True); J = cv2.IMWRITE_JPEG_QUALITY
    while True:
        c, _ = s.accept(); c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1); L = Lens(look, vanish)
        try:
            while True:
                n = struct.unpack('<I', rd(c, 4))[0]
                if not 0 < n < 8 << 20: break
                f = cv2.imdecode(np.frombuffer(rd(c, n), np.uint8), 1)
                if f is None: break
                o, a = L.step(f)
                if a.max() < .02: c.sendall(struct.pack('<II', 0, 0)); continue
                # spread garment colour past the edge so JPEG blur never mixes the background in
                col = cv2.imencode('.jpg', o, [J, 88])[1].tobytes(); al = cv2.imencode('.jpg', (a*255).astype(np.uint8), [J, 88])[1].tobytes()
                c.sendall(struct.pack('<I', len(col))+col+struct.pack('<I', len(al))+al)
        except (ConnectionError, OSError): pass
        finally: c.close()
if __name__ == '__main__': 
    import argparse; A = argparse.ArgumentParser(); A.add_argument('--port', type=int, default=8799); A.add_argument('--look', default='sleeves', choices=['sleeves', 'hijab', 'none'])
    A.add_argument('--vanish', action='append', default=[], metavar='X,Y'); a = A.parse_args(); serve(a.port, a.look, [tuple(map(float, v.split(','))) for v in a.vanish])
