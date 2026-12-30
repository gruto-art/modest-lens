"""Continues the garment the person already wears over bare skin: same colour, same fabric, real light, 3D folds.
Original cloth pixels are left alone, only skin is replaced."""
import cv2, numpy as np
cv2.setNumThreads(2)      # more threads is slower here: OpenCV fights the model threads
WORK = 256                # height of the low-res geometry pass

def blur(a, s):
    k = max(1, int(s / 4)); h, w = a.shape[:2]      # big blurs are done small: same look, much faster
    b = cv2.resize(a, (max(2, w//k), max(2, h//k)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(b, (0, 0), max(.6, s/k)), (w, h))
def sstep(a, b, x): t = np.clip((x-a)/(b-a+1e-6), 0, 1); return t*t*(3-2*t)
def ell(k): return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))

def limb(xx, yy, a, b):
    """along (px), across (px), distance (px), length of segment a->b"""
    d = b-a; n = max(1., float(np.hypot(*d))); d = d/n
    t = (xx-a[0])*d[0]+(yy-a[1])*d[1]; u = -(xx-a[0])*d[1]+(yy-a[1])*d[0]
    return t, u, np.hypot(u, np.maximum(np.maximum(-t, t-n), 0)), n

def _ridges(seed):
    """folds of one sleeve: (position along arm 0..2 with the elbow at 1, tilt, curve, width, height, centre across, reach across)"""
    r = np.random.RandomState(seed); L = []
    for c, spread, n, amp in ((1., .20, 6, 1.), (.18, .14, 3, .6), (1.80, .13, 4, .7), (.6, .15, 2, .45), (1.42, .12, 2, .5)):
        for _ in range(n): L.append((c+r.uniform(-spread, spread), r.uniform(-.16, .16), r.uniform(-.10, .10), r.uniform(.05, .09), amp*r.uniform(.6, 1.1), r.uniform(-.6, .6), r.uniform(.45, 1.)))
    return L
RIDGES = [_ridges(3), _ridges(8)]

def shape(img, person, C, kp, others, mem):
    h, w = img.shape[:2]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); kp = kp.astype(np.float32); P = kp[:, :2]; vis = kp[:, 2]
    LS, RS, LH, RH = P[11], P[12], P[23], P[24]; sm = (LS+RS)/2; hm = (LH+RH)/2; tl = max(1., float(np.hypot(*(sm-hm))))
    sw = float(max(np.hypot(*(LS-RS)), .35*tl, 12.)); up = (sm-hm)/tl; side = np.array([-up[1], up[0]], np.float32)
    skin = C[2]*person; cloth = np.clip(C[4], 0, 1)*person; hair = C[1]
    mouth = (P[9]+P[10])/2; collar = sm+(mouth-sm)*.30
    du = (xx-collar[0])*side[0]+(yy-collar[1])*side[1]; dv = (xx-collar[0])*up[0]+(yy-collar[1])*up[1]
    line = dv-.55*(du/sw)**2*sw; near = sstep(.75*sw, .5*sw, np.abs(du)); neck = sstep(-1.2, 1.2, line)*near
    # fabric coordinates (px): torso by default, along the arm on sleeves
    U, Vv = du.copy(), -dv; hands = np.zeros((h, w), np.float32); arm = np.zeros_like(hands); H = np.zeros_like(hands); HW = np.full_like(hands, .25); cuff = np.zeros_like(hands); best = np.full_like(hands, 1e9)
    for j, (s, e, r, i) in enumerate(((11, 13, 15, 19), (12, 14, 16, 20))):
        fore = P[r]-P[e]; L = float(np.hypot(*fore))
        if vis[r] > .5 and L > 4:
            f = fore/L; ahead = (xx-P[r][0])*f[0]+(yy-P[r][1])*f[1]; _, _, dist, _ = limb(xx, yy, P[r], P[r]+(P[i]-P[r])*1.5)
            hands = np.maximum(hands, sstep(-1.2, 1.2, ahead)*sstep(.20*sw, .15*sw, dist))
            cuff = np.maximum(cuff, np.exp(-((ahead+.07*sw)/(.014*sw+.4))**2)*sstep(.2*sw, .15*sw, dist))
        base = 0.
        for part, (a, b) in enumerate(((P[s], P[e]), (P[e], P[r]))):
            t, u, dist, n = limb(xx, yy, a, b); arm = np.maximum(arm, sstep(.30*sw, .12*sw, dist))
            m = (dist < best) & (dist < .34*sw); best = np.where(m, dist, best); U = np.where(m, u, U); Vv = np.where(m, base+t, Vv)
            m = dist < .34*sw                                       # folds of both arm halves are blended, a hard switch would cut them
            tt, v = part+t[m]/n, u[m]/(.15*sw); acc = np.zeros_like(tt)
            for c, tilt, cur, wd, am, v0, ext in RIDGES[j]:
                if abs(c-part-.5) > .75: continue
                d = (tt-c-tilt*v-cur*v*v)/wd; acc += am*np.exp(-np.where(d > 0, d*d*2.2, d*d*.55))*np.exp(-((v-v0)/ext)**2)      # steep on one side, like cloth
            g = np.exp(-(dist[m]/(.16*sw))**2); H[m] += acc*g; HW[m] += g; base += n
    # an arm held against an object is often parsed as part of it: recover it by the person's own face tone
    face = C[3] > .7; lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    if face.sum() > 25:
        tone = np.median(lab[face], 0).astype(np.float32); mem['tone'] = tone = mem.get('tone', tone)*.95+tone*.05
        d = (lab-tone)*np.float32([.22, 1, 1]); like = sstep(17, 9, np.sqrt((d*d).sum(2)))*sstep(.17*sw, .12*sw, best)*sstep(.5, .25, cloth+hair)
        skin = np.maximum(skin, like*np.clip(person*1.5, 0, 1))
    # only skin that lies on this body: along the arms, on the torso, or below the hips. A neighbour's arm is none of these
    body = np.maximum(sstep(.27*sw, .21*sw, best), np.maximum(sstep(.62*sw, .5*sw, np.abs(du))*sstep(-.25*tl, -.15*tl, -dv), sstep(1.0*tl, 1.1*tl, -dv)))
    if others.mean() < .01: body = 1.                               # nobody else close by: all skin here is this person's
    c0 = skin*(1-neck)*(1-hands)*body; kc = max(1, round(.07*sw))
    # sun spots and tattoos leave holes in the skin map: close them
    c0 = np.minimum(c0, cv2.dilate(cv2.erode(c0, ell(max(1, round(.028*sw)))), ell(max(1, round(.05*sw)))))      # slivers are never an arm
    cover = np.maximum(c0, cv2.morphologyEx(c0, cv2.MORPH_CLOSE, ell(kc))*np.clip(person*2-.6, 0, 1)*(1-np.clip(hair+C[3]+cloth, 0, 1))*(1-hands)*(1-neck))
    # sleeve hangs slightly off the arm, a little more where there are folds
    k = max(1, round(.035*sw)); free = 1-np.clip(hair+C[3]+others+cloth, 0, 1)
    loose = np.maximum(cover, cv2.dilate(cover, ell(k))*arm*(1-hands)*(1-neck)*free)
    a = loose*(1-np.clip(hair*1.2, 0, 1))*(1-sstep(.35, .6, C[3]))
    # step a few px under the original edge, so its hem and shadow line melt into the new fabric
    core = sstep(.35, .6, a); a = np.maximum(core, cv2.GaussianBlur(cv2.dilate(core, ell(max(1, round(.03*sw)))), (0, 0), .012*sw+.5)*np.clip(cloth*1.3, 0, 1))
    a = cv2.GaussianBlur(a, (0, 0), max(.6, .005*sw))
    # --- which pixels are the top (not trousers): upper torso, then anything below that has its colour
    im = img.astype(np.float32); down = -dv/tl
    solid = cv2.erode((cloth > .6).astype(np.uint8), np.ones((3, 3))) > 0
    chest = solid & (down < .62) & (down > 0) & (np.abs(du) < .75*sw)
    if chest.sum() < 25: chest = solid & (down < .9)
    if chest.sum() >= 25:
        med = np.median(im[chest], 0); ref = np.median(lab[chest], 0); mem['med'] = med if 'med' not in mem else mem['med']*.9+med*.1
        d = (lab-ref)*np.float32([.5, 1.6, 1.6]); same = np.sqrt((d*d).sum(2)) < 20
        top = (solid & ((down < .62) | (same & (down < 1.4)))).astype(np.float32)
    else: top = np.zeros((h, w), np.float32)
    if 'med' not in mem: return None
    # --- fabric colour: nearest real cloth first, then wider, then the overall colour
    col = np.broadcast_to(mem['med'].astype(np.float32), im.shape).copy()
    for s in (.45, .14):
        q = blur(top, s*sw)[..., None]; c = blur(im*top[..., None], s*sw)/(q+1e-4); g = sstep(.03, .22, q); col = col*(1-g)+c*g
    # --- light: the arm itself already shows how light falls on it
    lum = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); ws = cover+1e-4
    sl = blur(lum*ws, .055*sw)/blur(ws, .055*sw); on = cover > .5
    ref = float(np.median(sl[on])) if on.sum() > 20 else 128.; mem['ref'] = ref = mem.get('ref', ref)*.9+ref*.1
    bright = float(np.clip(mem['med'].mean()/200, 0, 1))              # white cloth scatters light, its shadows are much weaker than on skin
    onarm = sstep(.30*sw, .16*sw, best); light = np.clip(sl/max(ref, 8.), .45, 1.45)**((.80-.42*bright)*(.35+.65*onarm))
    if on.sum() > 60:                                              # side the light comes from, read off the skin
        gx, gy = cv2.Sobel(sl, cv2.CV_32F, 1, 0), cv2.Sobel(sl, cv2.CV_32F, 0, 1); v = np.array([gx[on].mean(), gy[on].mean()-.4*np.abs(gy[on]).mean()-.05]); v /= np.hypot(*v)+1e-6
        mem['l'] = mem.get('l', v)*.93+v*.07
    lx, ly = mem.get('l', (-.5, -.8)); hp = cv2.GaussianBlur(H/HW, (0, 0), .010*sw+.5)*.030*sw
    slope = cv2.Sobel(hp, cv2.CV_32F, 1, 0, scale=1/8)*lx+cv2.Sobel(hp, cv2.CV_32F, 0, 1, scale=1/8)*ly
    relief = 1-(.80-.25*bright)*np.clip(slope, -.75, .75); cav = blur(hp, .08*sw)-hp; relief *= 1-.4*np.clip(cav/(.04*sw), 0, .5)           # valleys get less light
    body_all = np.maximum(core, np.clip(cloth*1.3, 0, 1)); rnd = sstep(0, 1, np.clip(blur(body_all, .05*sw)*2-1, 0, 1)); light *= 1-(.20-.08*bright)*(1-rnd); relief *= 1-.25*cuff
    sheen = np.clip(-slope, 0, .7)*16*np.clip(light, .5, 1.3)                                                                  # keeps folds visible on black
    nsh = np.exp(-np.maximum(line, 0)/(.05*sw))*near*(1-a)*skin*sstep(.02, .3, blur(core, .06*sw))
    return a, col, (light*relief).astype(np.float32), sheen.astype(np.float32), nsh.astype(np.float32), U.astype(np.float32), Vv.astype(np.float32), top, sw

def patch(img, top, k, sw, mem):
    """a clean square of the real fabric, kept as contrast around its own mean; refreshed only when a better one appears"""
    n = max(6, int(.42*sw)); best = 0
    if min(top.shape) > n:
        f = cv2.boxFilter(top, -1, (n, n), borderType=cv2.BORDER_CONSTANT); f = f[n//2:-(n//2) or None, n//2:-(n//2) or None]
        if f.size: _, best, _, (x, y) = cv2.minMaxLoc(f)
    if best > .85 and ('p' not in mem or best > mem['pq']+.04):
        s = int(n/k); p = img[int(y/k):int(y/k)+s, int(x/k):int(x/k)+s].astype(np.float32)
        if min(p.shape[:2]) > 8:
            low = cv2.GaussianBlur(p, (0, 0), s*.30, borderType=cv2.BORDER_REFLECT); d = (p+14)/(low+14)
            gain = 1.; odd = float((np.abs(d-1) > .16).mean())
            if odd < .22:                                           # plain cloth: drop a necklace, a button, a strand of hair, keep the weave
                d = np.where(cv2.dilate((np.abs(d-1) > .10).astype(np.uint8), ell(3)).astype(bool), 1., d); gain = .5
            mem['p'] = np.clip(1+(d-1)*gain, .25, 2.6).astype(np.float32); mem['pq'] = best; mem['ps'] = s/sw*k
    return mem.get('p')

def dress(img, person, C, kp, others, mem):
    """All masks may be any size, they are resampled. mem: per-person dict that keeps fabric and light steady over time."""
    H, W = img.shape[:2]; k = min(1., WORK/max(H, W)); z = (max(8, round(W*k)), max(8, round(H*k)))
    q = kp.copy(); q[:, :2] *= (z[0]/W, z[1]/H); rs = lambda m, i=cv2.INTER_LINEAR: cv2.resize(m, z, interpolation=i)
    R = shape(rs(img, cv2.INTER_AREA), rs(person), np.stack([rs(c) for c in C]), q, rs(others), mem); none = np.zeros((H, W), np.float32)
    if R is None: return img, none
    a, col, light, sheen, nsh, U, Vv, top, sw = R; ys, xs = np.where((a > .02) | (nsh > .05))
    if not len(ys): return img, none
    y0, y1, x0, x1 = int(max(0, ys.min()-4)/k), min(H, int((ys.max()+5)/k)), int(max(0, xs.min()-4)/k), min(W, int((xs.max()+5)/k))
    def up(m, i=cv2.INTER_LINEAR):
        A = np.float32([[z[0]/W, 0, x0*z[0]/W], [0, z[1]/H, y0*z[1]/H]])
        return cv2.warpAffine(m, A, (x1-x0, y1-y0), flags=i | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    a, col, light, sheen, nsh = up(a, cv2.INTER_CUBIC), up(col), up(light, cv2.INTER_CUBIC), up(sheen), up(nsh); a = np.clip((a-.5)*1.4+.5, 0, 1)
    fab = cv2.multiply(col, cv2.merge([light]*3)); p = patch(img, top, k, sw, mem)
    if p is not None:                                               # lay the real fabric along the sleeve, mirrored tiles
        s = p.shape[0]/(mem['ps']*sw); fab = cv2.multiply(fab, cv2.remap(p, up(U)*s+p.shape[1]/2, up(Vv)*s, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    fab = cv2.add(fab, cv2.merge([sheen]*3)); A3 = cv2.merge([a]*3); base = cv2.multiply(img[y0:y1, x0:x1].astype(np.float32), cv2.merge([1-.28*nsh]*3))
    out = img.copy(); out[y0:y1, x0:x1] = np.clip(cv2.add(cv2.multiply(fab, A3), cv2.multiply(base, 1-A3)), 0, 255).astype(np.uint8)
    none[y0:y1, x0:x1] = a; return out, none
