"""Takes a person out of the picture. Real background first: whatever the camera has already seen behind them is remembered
and moved along with the camera. MI-GAN only invents what was never seen, in the background, so it never holds up a frame."""
import cv2, numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor
from perception import M
N = 512
def ell(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))

class Fill:
    def __init__(s):
        f = str(M/'migan_core.onnx'); p = [('CoreMLExecutionProvider', {'ModelFormat': 'MLProgram', 'MLComputeUnits': 'CPUAndGPU'}), 'CPUExecutionProvider']
        try: s.o = ort.InferenceSession(f, providers=p)
        except Exception: s.o = ort.InferenceSession(f, providers=p[1:])
    def __call__(s, bgr, known):
        """known: 1 where the picture may be trusted"""
        h, w = known.shape; im = cv2.resize(bgr, (N, N), interpolation=cv2.INTER_AREA); k = (cv2.resize(known, (N, N), interpolation=cv2.INTER_AREA) > .99).astype(np.float32)
        x = np.concatenate([(k-.5)[None], (im[..., ::-1]/127.5-1).transpose(2, 0, 1)*k])[None].astype(np.float32)
        y = s.o.run(None, {'x': x})[0][0].transpose(1, 2, 0)[..., ::-1]
        return cv2.resize(np.clip((y+1)*127.5, 0, 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)

class Eraser:
    def __init__(s, fill=None): s.fill = fill or Fill(); s.pool = ThreadPoolExecutor(1); s.gray = None; s.reset()
    def reset(s): s.plate = s.seen = s.guess = s.has = None; s.fu = None; s.G = np.eye(3); s.age = 0
    def camera(s, gray, free):
        """homography previous frame -> this frame, from background corners only"""
        I = np.eye(3)
        if s.gray is None: return I
        p = cv2.goodFeaturesToTrack(s.gray, 300, .01, 8, mask=s.free)
        if p is None or len(p) < 12: return I
        q, st, _ = cv2.calcOpticalFlowPyrLK(s.gray, gray, p, None, winSize=(21, 21), maxLevel=3); ok = st.ravel() == 1
        if ok.sum() < 12: return I
        A, inl = cv2.findHomography(p[ok], q[ok], cv2.RANSAC, 1.5)
        if A is None or inl.sum() < 12 or abs(np.linalg.det(A[:2, :2])-1) > .2: return I
        return A
    def step(s, img, out, cov, people, gone, keep, fade):
        """img: camera frame, out: frame to draw on, cov: map of changed pixels. Masks at half size. people: everybody, gone: who disappears, keep: who stays"""
        H, W = img.shape[:2]; h, w = people.shape; I = np.eye(3); S = np.diag([w/W, h/H, 1.]); Si = np.linalg.inv(S)
        near = cv2.dilate((people > .2).astype(np.uint8), ell(max(2, round(.04*h))))
        gray = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); free = (1-near)*255
        A = s.camera(gray, free); s.gray, s.free = gray, free; bg = (1-near).astype(np.float32); hole = gone > .15          # A lives at half size
        if s.plate is None: s.plate = img.copy(); s.seen = bg; s.guess = np.zeros((h, w, 3), np.uint8); s.has = np.zeros((h, w), np.float32)
        else:
            if not np.allclose(A, I, atol=1e-3):
                s.plate = cv2.warpPerspective(s.plate, Si@A@S, (W, H), borderMode=cv2.BORDER_REPLICATE); s.seen, s.has = [cv2.warpPerspective(m, A, (w, h)) for m in (s.seen, s.has)]; s.guess = cv2.warpPerspective(s.guess, A, (w, h), borderMode=cv2.BORDER_REPLICATE)
            s.G = A@s.G; cv2.copyTo(img, cv2.resize(free, (W, H), interpolation=cv2.INTER_NEAREST), s.plate); s.seen = np.maximum(s.seen*.999, bg)      # memory slowly fades, light changes
        if s.fu and (s.fu.done() or not s.has.any()):               # a finished guess is moved to where the camera is now
            g = cv2.warpPerspective(s.fu.result(), s.G, (w, h)); d = cv2.warpPerspective(np.ones((h, w), np.float32), s.G, (w, h)); s.fu = None
            a = np.where(s.has > .5, .10, 1.)*(d > .99); s.guess = (s.guess*(1-a[..., None])+g*a[..., None]).astype(np.uint8); s.has = np.maximum(s.has, d); s.age = 0
        s.age += 1
        if s.fu is None and (s.age > 12 or not s.has.any() or (hole.any() and s.has[hole].min() < .5)):
            s.G = I; s.fu = s.pool.submit(s.fill, cv2.resize(s.plate, (w, h), interpolation=cv2.INTER_AREA), (s.seen > .5).astype(np.float32))
        if not hole.any() or fade <= 0 or not s.has.any(): return out
        # --- blend, only around the hole
        a = cv2.dilate((gone > .3).astype(np.float32), ell(max(2, round(.02*h)))); a = cv2.GaussianBlur(np.where(keep > .5, 0, a), (0, 0), .004*h); ys, xs = np.where(a > .01)
        y0, y1, x0, x1 = ys.min(), ys.max()+1, xs.min(), xs.max()+1; sl = np.s_[y0:y1, x0:x1]; X0, Y0, X1, Y1 = 2*x0, 2*y0, min(W, 2*x1), min(H, 2*y1); z = (X1-X0, Y1-Y0); F = np.s_[Y0:Y1, X0:X1]
        t = cv2.GaussianBlur(cv2.erode((s.seen[sl] > .5).astype(np.float32), ell(2)), (0, 0), 2)
        up = lambda m: cv2.merge([cv2.resize(m, z)]*3); t, a = up(t), up(a[sl]*fade); f32 = lambda m: m.astype(np.float32)
        back = cv2.add(cv2.multiply(f32(s.plate[F]), t), cv2.multiply(f32(cv2.resize(s.guess[sl], z, interpolation=cv2.INTER_CUBIC)), 1-t))
        out[F] = np.clip(cv2.add(cv2.multiply(back, a), cv2.multiply(f32(out[F]), 1-a)), 0, 255).astype(np.uint8); cov[F] = np.maximum(cov[F], a[..., 0]); return out
