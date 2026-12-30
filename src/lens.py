"""ModestLens engine: detect -> track -> adult check -> parse -> dress."""
import cv2, numpy as np, time
from concurrent.futures import ThreadPoolExecutor
from perception import People, Faces, Parser, Pose, Mesh, iou
from garment import dress
from scarf import scarf, COLORS

ADULT_AGE = 25      # estimated age must clear 18 by a wide margin, the estimator is off by several years
MIN_VOTES = 5       # face readings needed before a person may be dressed

class Track:
    n = 0
    def __init__(s, box): Track.n += 1; s.id = Track.n; s.box = box; s.miss = 0; s.f = []; s.a = []; s.kp = None; s.C = None; s.roi = None; s.fade = 0.; s.on = False; s.mem = {}; s.arm = None; s.gone = False; s.out = 0.; s.lm = None; s.lost = 0
    @property
    def status(s):
        if s.gone: return 'gone'
        if len(s.a) < MIN_VOTES: return 'unknown'
        s.on = np.median(s.f) > (-1.5 if s.on else 0)      # hysteresis: a borderline reading must not make the garment blink
        if not s.on: return 'man'
        # fail closed: both the median and the low readings must look clearly adult
        return 'covered' if np.median(s.a) >= ADULT_AGE and np.percentile(s.a, 20) >= 21 else 'unsure-age'

class Lens:
    def __init__(s, look='sleeves', vanish=()):
        """look: 'sleeves', 'hijab' or 'none'. vanish: points (x, y in 0..1); whoever stands there is removed"""
        s.people, s.faces = People(), Faces(); s.par = [Parser() for _ in range(3)]; s.pose = [Pose() for _ in range(3)]; s.mesh = [Mesh() for _ in range(3)] if look == 'hijab' else None
        s.pool = ThreadPoolExecutor(8); s.tr = []; s.look = look; s.pick = list(vanish); s.er = None; s.gpar = Parser(); s.gpose = Pose(); s.one = ThreadPoolExecutor(1); s.det = (0, None); s.t = {}; s.k = 0; s.fd = None; s.fd_k = 0; s.pre = (0, {})
    def _parse(s, i, tr, img, roi):
        x0, y0, x1, y1 = roi; c = img[y0:y1, x0:x1]
        a = s.pool.submit(s.pose[i], c); m = s.pool.submit(s._face, i, tr, img, roi) if s.mesh else None
        C = s.par[i](c); return C, a.result(), m.result() if m else None
    def _face(s, i, tr, img, roi):
        """face points on a tight crop around the last known head; on the upper body when there is none"""
        H, W = img.shape[:2]; x0, y0, x1, y1 = roi; y1 = y0+int(.6*(y1-y0))
        if tr.lm is not None and tr.lost < 3: c = (tr.lm.min(0)+tr.lm.max(0))/2; r = 1.1*np.ptp(tr.lm, 0).max(); x0, y0, x1, y1 = max(0, int(c[0]-r)), max(0, int(c[1]-r)), min(W, int(c[0]+r)), min(H, int(c[1]+r))
        if x1-x0 < 24 or y1-y0 < 24: return None
        m = s.mesh[i](img[y0:y1, x0:x1].copy()); return None if m is None else m+np.float32([x0, y0])
    def _silhouette(s, q, m, sil):
        """the detector's mask has ragged edges and drops arms and hair: the parser's person-vs-background map fills them in"""
        if q.id not in sil: return m
        r, fu = sil[q.id]; (C, kp) = fu.result(); x0, y0, x1, y1 = [v//2 for v in r]; fg = cv2.resize(1-C[0], (x1-x0, y1-y0)); o = m.copy(); near = cv2.dilate((m[y0:y1, x0:x1] > .4).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        o[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], fg*near)
        if kp is not None:                                       # an arm reaching in front of a neighbour is his, whatever the detector says
            k = kp[:, :2]/2+[x0, y0]; sw = max(np.hypot(*(k[11]-k[12])), .16*(y1-y0)); arm = np.zeros(m.shape, np.uint8)
            for e, r, i, sh in ((13, 15, 19, 11), (14, 16, 20, 12)):
                if min(kp[e, 2], kp[r, 2]) < .5: continue
                pt = lambda v: tuple(int(a) for a in v); tip = k[r]+(k[i]-k[r])*1.6
                cv2.line(arm, pt(k[sh]), pt(k[e]), 1, int(.26*sw)); cv2.line(arm, pt(k[e]), pt(k[r]), 1, int(.36*sw)); cv2.line(arm, pt(k[r]), pt(tip), 1, int(.6*sw))
            a = np.zeros_like(o); a[y0:y1, x0:x1] = fg; q.arm = arm*a
            o = np.maximum(o, q.arm)
        return o
    @staticmethod
    def clip(r, W, H):
        """region for the networks: at most 1.35 : 1, a standing person squeezed into a square input parses badly"""
        cx, cy, w, h = (r[0]+r[2])/2, (r[1]+r[3])/2, r[2]-r[0], r[3]-r[1]; w = max(w, h/1.35); h = max(h, w/1.35)
        return max(0, int(cx-w/2)), max(0, int(cy-h/2)), min(W, int(cx+w/2)), min(H, int(cy+h/2))
    def prefetch(s, img):
        """start the networks on a frame, on the regions known from the previous one"""
        H, W = img.shape[:2]; pre = {}
        for i, q in enumerate([q for q in s.tr if q.miss == 0 and q.roi is not None and q.status == 'covered' and s.look != 'none'][:3]):
            r = s.clip(q.roi, W, H); pre[q.id] = (r, s.pool.submit(s._parse, i, q, img, r))
        s.pre = (id(img), pre)
    def step(s, img, nxt=None):
        H, W = img.shape[:2]; t0 = time.perf_counter(); s.k += 1
        fa = s.pool.submit(s.faces, img) if s.k % 3 == 1 else None
        # people dressed in the last frame are parsed right away on their previous region, in parallel with detection
        if s.pre[0] != id(img): s.prefetch(img)
        pre = s.pre[1]; s.pre = (0, {})
        # detection runs in the background; its result is used at most 2 frames late. Exact edges come from the parser.
        det = None; van = s.pick or any(q.gone for q in s.tr)
        if van:                                            # a removed person needs an exact mask: detect this very frame, prefetched
            det = s.det[1].result() if s.det[0] == id(img) else s.people(img); s.det = (id(nxt), s.pool.submit(s.people, nxt)) if nxt is not None else (0, None)
        elif s.fd is None and not any(q.miss == 0 for q in s.tr): det = s.people(img)
        else:
            if s.fd and (s.fd.done() or s.k-s.fd_k >= 3): det = s.fd.result(); s.fd = None
            if s.fd is None: s.fd = s.pool.submit(s.people, img); s.fd_k = s.k
        t1 = time.perf_counter()
        # --- tracking
        free = list(range(len(det or [])))
        for tr in s.tr if det is not None else []:
            j = max(free, key=lambda q: iou(tr.box, det[q][0]), default=None)
            if j is not None and iou(tr.box, det[j][0]) > .3: free.remove(j); tr.box = det[j][0]; tr.m = det[j][2]; tr.miss = 0
            else: tr.miss += 1
        for j in free: n = Track(det[j][0]); n.m = det[j][2]; s.tr.append(n)
        s.tr = [q for q in s.tr if q.miss < 8]; live = [q for q in s.tr if q.miss == 0]
        for p in list(s.pick):                             # who stands at the picked point
            hit = [q for q in live if q.box[0] <= p[0]*W <= q.box[2] and q.box[1] <= p[1]*H <= q.box[3]]
            if hit: max(hit, key=lambda q: q.m[min(q.m.shape[0]-1, int(p[1]*q.m.shape[0])), min(q.m.shape[1]-1, int(p[0]*q.m.shape[1]))]).gone = True; s.pick.remove(p)
        sil = {}
        if s.er or any(q.gone for q in live):
            sil[0] = (None, s.one.submit(s.gpar, img))             # whole frame: bags and straps count as people too, or the fill copies them.
                                                                   # runs in the background while clothes are drawn
            for q in live:
                if q.gone: b = q.box; p = .06*(b[3]-b[1]); r = s.clip((b[0]-p, b[1]-p, b[2]+p, b[3]+p), W, H); sil[q.id] = (r, s.one.submit(lambda c: (s.gpar(c), s.gpose(c)), img[r[1]:r[3], r[0]:r[2]]))
        # --- face votes: a face belongs to the person whose mask it sits on, near the top of the box
        for b, fem, age in (fa.result() if fa else []):
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2; best = None
            for q in live:
                m = q.m; v = m[min(m.shape[0]-1, int(cy/H*m.shape[0])), min(m.shape[1]-1, int(cx/W*m.shape[1]))]
                if q.box[0] <= cx <= q.box[2] and q.box[1] <= cy <= q.box[1]+.5*(q.box[3]-q.box[1]) and v > 0 and (best is None or v > best[0]): best = (v, q)
            if best: q = best[1]; q.f = (q.f+[fem])[-40:]; q.a = (q.a+[age])[-40:]
        t2 = time.perf_counter(); tp = 0.
        # --- parse + dress
        for _, fu in pre.values(): fu.result()             # a parser instance is never used twice at once
        go = sorted([q for q in live if q.status == 'covered' and s.look != 'none'], key=lambda q: -(q.box[3]-q.box[1]))[:3]; jobs = []
        for i, q in enumerate(go):
            b = q.box; p = .08*max(b[2]-b[0], b[3]-b[1]); r = np.array([b[0]-p, b[1]-p, b[2]+p, b[3]+p])
            q.roi = r if q.roi is None or np.abs(q.roi-r).max() > .25*(b[3]-b[1]) else q.roi*.4+r*.6
            roi, fu = pre.get(q.id, (None, None))
            if fu is None or q.box[0] < roi[0]-4 or q.box[1] < roi[1]-4 or q.box[2] > roi[2]+4 or q.box[3] > roi[3]+4: roi, fu = s.clip(q.roi, W, H), None
            jobs.append((q, roi, fu, i))
        t = time.perf_counter(); jobs = [(q, roi, fu.result() if fu else s._parse(i, q, img, roi)) for q, roi, fu, i in jobs]; tp += time.perf_counter()-t
        if nxt is not None: s.prefetch(nxt)                # networks work on the next frame while this one is drawn
        out = img.copy(); cov = np.zeros((H, W), np.float32)
        for q, roi, (C, kp, lm) in jobs:
            x0, y0, x1, y1 = roi
            if kp is None: continue
            g = kp.copy(); g[:, 0] += x0; g[:, 1] += y0
            if q.kp is not None:                                  # adaptive smoothing: still -> steady, fast -> no lag
                v = np.hypot(*(g-q.kp)[:, :2].T)/max(20, .1*(q.box[3]-q.box[1])); a = np.clip(.35+v, 0, 1)[:, None]; g = q.kp*(1-a)+g*a
            q.kp = g; kp = g.copy(); kp[:, 0] -= x0; kp[:, 1] -= y0
            if q.C is not None and q.C.shape == C.shape: C = q.C*.3+C*.7
            q.C = C; sz = (x1-x0, y1-y0)
            rs = 320/max(sz); sz = (max(8, round(sz[0]*rs)), max(8, round(sz[1]*rs)))
            def up(m):                                             # crop straight out of the low-res mask logits
                kx, ky = m.shape[1]/W, m.shape[0]/H; A = np.float32([[(x1-x0)*kx/sz[0], 0, x0*kx], [0, (y1-y0)*ky/sz[1], y0*ky]])
                return cv2.warpAffine(m, A, sz, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            mine = up(q.m); oth = np.max([up(o.m) for o in live if o is not q] or [np.full(mine.shape, -9., np.float32)], 0)
            person = np.clip((mine+3)/2, 0, 1)*np.clip((mine-oth)/2+.3, 0, 1)*np.where(oth > -2, np.clip((mine+1)/1.5, 0, 1), 1); others = np.clip((oth-mine)/2+1, 0, 1)*(oth > -1)
            res, a = dress(img[y0:y1, x0:x1], person.astype(np.float32), C, kp, others.astype(np.float32), q.mem)
            if lm is not None:                                     # the face must sit on this person's own nose, otherwise look again on the whole upper body
                hs = np.hypot(*(lm[10]-lm[152])); lm = lm if hs > 12 and np.hypot(*(lm[1]-g[0, :2])) < .5*hs else None
                if lm is None: q.lost = 3
            if s.mesh:                                             # a short miss keeps the last outline
                q.lost = 0 if lm is not None else q.lost+1; q.lm = lm if lm is not None else q.lm
                if q.lm is not None and q.lost < 8:
                    res, b = scarf(res, C, person.astype(np.float32), kp, q.lm-np.float32([x0, y0]), q.mem, COLORS[q.id % len(COLORS)], (x0, y0))
                    if b is not None: a = np.maximum(a, b)
            q.fade = min(1, q.fade+.2); d = out[y0:y1, x0:x1]
            out[y0:y1, x0:x1] = cv2.addWeighted(res, q.fade, d, 1-q.fade, 0); cov[y0:y1, x0:x1] = np.maximum(cov[y0:y1, x0:x1], a)
        tv = time.perf_counter(); gone = [q for q in live if q.gone]
        if gone or s.er:                                         # background memory starts with the first removal and keeps learning
            if s.er is None: from vanish import Eraser; s.er = Eraser()
            h, w = H//2, W//2; big = lambda m: cv2.resize(np.clip((m+2)/3, 0, 1).astype(np.float32), (w, h)); none = np.zeros((h, w), np.float32)      # masks at half size
            ms = [(q, s._silhouette(q, big(q.m), sil) if q.gone else big(q.m)) for q in live]; ev = np.max([m for _, m in ms] or [none], 0)
            keep = np.max([m for q, m in ms if not q.gone] or [none], 0); g = np.max([m for q, m in ms if q.gone] or [none], 0)
            for q in gone:
                if q.arm is not None and q.arm.shape == keep.shape: keep = keep*(1-np.clip(q.arm*1.5, 0, 1))
            if 0 in sil: ev = np.maximum(ev, cv2.resize(1-sil[0][1].result()[0], (w, h)))
            c = max(2, h//30)                                      # masks fade out at the bottom edge of the picture and leave shoes behind
            for m in (ev, g): m[-c:] = np.maximum(m[-c:], m[-c-1])
            for q in gone: q.out = min(1, q.out+.07)
            out = s.er.step(img, out, cov, ev, np.where(keep > .55, 0, g), keep, max([q.out for q in gone] or [0]))
        t3 = time.perf_counter(); s.t = dict(detect=(t1-t0)*1e3, faces=(t2-t1)*1e3, parse=tp*1e3, dress=(tv-t2-tp)*1e3, vanish=(t3-tv)*1e3, total=(t3-t0)*1e3)
        s.live = live; return out, cov

LAB = {'gone': ('REMOVED', (90, 90, 240)), 'covered': ('WOMAN - COVERED', (120, 220, 60)), 'man': ('MAN - UNCHANGED', (230, 170, 60)),
       'unsure-age': ('AGE UNSURE - UNCHANGED', (60, 180, 255)), 'unknown': ('CHECKING', (170, 170, 170))}
def boxes(img, live):
    o = img.copy(); k = img.shape[0]/720
    for q in live:
        n, c = LAB[q.status]; x0, y0, x1, y1 = [int(v) for v in q.box]; cv2.rectangle(o, (x0, y0), (x1-1, y1-1), c, max(1, round(2*k)))
        t = f'#{q.id} {n}'; (w, h), _ = cv2.getTextSize(t, 0, .55*k, 1); y = max(y0, h+10); cv2.rectangle(o, (x0, y-h-9), (x0+w+8, y), c, -1)
        cv2.putText(o, t, (x0+4, y-5), 0, .55*k, (20, 20, 20), max(1, round(1.4*k)), cv2.LINE_AA)
    return o
