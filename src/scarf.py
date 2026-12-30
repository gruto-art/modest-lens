"""Headscarf: follows the face outline, covers hair, ears and neck, and drapes over the chest. Drawn as a height map with real shading."""
import cv2, numpy as np
from garment import sstep, ell, blur
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
COLORS = [(128, 142, 168), (92, 66, 52), (112, 98, 150), (96, 112, 84)]           # BGR: sand, navy, dusty rose, sage

def _tex(seed=5, n=512, R=2.4):
    """folds in head units (1 = face height), x right, y up. Warped with the head, so they never swim"""
    y, x = np.mgrid[0:n, 0:n].astype(np.float32); x = (x/n*2-1)*R; y = -(y/n*2-1)*R; r = np.random.RandomState(seed); h = np.zeros((n, n), np.float32)
    def ridge(d, w, a): return a*np.exp(-np.where(d > 0, d*d*2., d*d*.5)/(w*w))
    for i in range(9):                                            # swags under the chin, hung from both shoulders
        c = -.60-.135*i+r.uniform(-.03, .03); tilt = r.uniform(-.16, .16)+(-.10 if i % 2 else .10); cur = r.uniform(.30, .55); w = r.uniform(.035, .06)
        d = y-(c+tilt*x+cur*x*x); h += ridge(d, w, r.uniform(.6, 1.))*np.exp(-((x-r.uniform(-.25, .25))/r.uniform(.45, .8))**2)
    a = np.arctan2(x, y-.05); q = np.hypot(x/.80, (y-.05)/1.0)        # folds that run around the face
    for i in range(7):
        c = .60+.055*i; d = q-(c+.03*np.sin(a*2+r.uniform(0, 6))+.02*np.sin(a*5+r.uniform(0, 6))); h += ridge(d, .016+.004*i, r.uniform(.25, .55))*np.exp(-((np.abs(a)-r.uniform(.8, 2.2))/r.uniform(.5, .9))**2)
    return h
TEX, R = _tex(), 2.4
WEAVE = cv2.GaussianBlur(np.random.RandomState(1).normal(0, 1, (720, 1280)).astype(np.float32), (0, 0), .7)

HS = 100                                                             # head height in px at which the cloth is computed
def scarf(img, C, person, kp, lm, mem, color, org=(0, 0)):
    """C and person may be any size. The cloth is computed small and blended at full size"""
    H, W = img.shape[:2]; z = min(1., HS/max(8., float(np.hypot(*(lm[10]-lm[152]))))); d = (max(8, round(W*z)), max(8, round(H*z))); f = np.float32([d[0]/W, d[1]/H])
    k = kp.copy(); k[:, :2] *= f; rs = lambda m: cv2.resize(m, d); sm = cv2.resize(img, d, interpolation=cv2.INTER_AREA)
    r = _scarf(sm, {1: rs(C[1]), 3: rs(C[3])}, rs(person), k, lm*f, mem, color, np.float32(org)*z, z)
    if r is None: return img, None
    a, fab, mul, (x0, y0, x1, y1) = r; X0, Y0, X1, Y1 = int(x0/f[0]), int(y0/f[1]), min(W, int(np.ceil(x1/f[0]))), min(H, int(np.ceil(y1/f[1])))
    A = np.float32([[f[0], 0, X0*f[0]-x0], [0, f[1], Y0*f[1]-y0]]); up = lambda m, i=cv2.INTER_LINEAR: cv2.warpAffine(m, A, (X1-X0, Y1-Y0), flags=i | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    a = np.clip((np.clip(up(a, cv2.INTER_CUBIC), 0, 1)-.5)*1.35+.5, 0, 1); fab, mul = up(fab, cv2.INTER_CUBIC), up(mul); out = img.copy(); sl = np.s_[Y0:Y1, X0:X1]
    if fab.shape[0] <= 720 and fab.shape[1] <= 1280: fab = cv2.multiply(fab, cv2.merge([1+.022*WEAVE[:fab.shape[0], :fab.shape[1]]]*3))
    A3 = cv2.merge([a]*3); out[sl] = np.clip(cv2.add(cv2.multiply(fab, A3), cv2.multiply(cv2.multiply(img[sl].astype(np.float32), cv2.merge([mul]*3)), 1-A3)), 0, 255).astype(np.uint8)
    full = np.zeros((H, W), np.float32); full[sl] = a; return out, full

def _scarf(img, C, person, kp, lm, mem, color, org, z0):
    """img, C (parser masks), person: same size. lm: 478 face points in px, kp: pose points in px"""
    H, W = img.shape[:2]; L = lm[:, :2]; top, chin = L[10], L[152]; up = top-chin; s = float(np.hypot(*up)); up = up/s; rt = np.array([-up[1], up[0]], np.float32)
    lft, rgt = L[234], L[454]; yaw = float(np.clip((np.hypot(*(L[1]-lft))-np.hypot(*(rgt-L[1])))/max(1, np.hypot(*(rgt-lft))), -.8, .8))      # >0: looks to image right
    o = (top+chin)/2; tr = np.array([(o[0]+org[0])/z0, (o[1]+org[1])/z0, s/z0, *up, yaw], np.float32)
    if 'hd' in mem: v = np.hypot(*(tr[:2]-mem['hd'][:2]))/tr[2]; b = np.clip(.4+v*8, 0, 1); tr = mem['hd']*(1-b)+tr*b
    mem['hd'] = tr; o, s, up, yaw = tr[:2]*z0-org, float(tr[2]*z0), tr[3:5]/np.hypot(*tr[3:5]), float(tr[5]); rt = np.array([-up[1], up[0]], np.float32)
    if rt[0] < 0: rt = -rt
    c = o-rt*yaw*.16*s; sh = (kp[11, :2]+kp[12, :2])/2; sw = max(float(np.hypot(*(kp[11, :2]-kp[12, :2]))), 1.15*s)
    x0, x1 = int(max(0, min(c[0]-1.9*s, sh[0]-.7*sw))), int(min(W, max(c[0]+1.9*s, sh[0]+.7*sw))); y0, y1 = int(max(0, c[1]-1.2*s)), int(min(H, c[1]+3.*s))
    if x1-x0 < 16 or y1-y0 < 16: return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); u = ((xx-c[0])*rt[0]+(yy-c[1])*rt[1])/s; v = ((xx-c[0])*up[0]+(yy-c[1])*up[1])/s
    sl = np.s_[y0:y1, x0:x1]; hair, pers = np.clip(C[1][sl], 0, 1), person[sl]; e = 1.5/s
    # --- outline
    head = sstep(1+e, 1-e, np.hypot(u/.56, (v-.08)/np.where(v > .08, .66, .80)))
    un = (sh-c)@np.array([[rt[0], up[0]], [rt[1], up[1]]]); un = un/s; top_v = un[1]; hw = .50*sw/s                   # shoulders in head units
    t = np.clip((-.18-v)/max(.2, -.18-top_v), 0, 1.6); cx = un[0]*np.clip(t, 0, 1); half = .50+(hw*.92-.50)*sstep(.35, 1.05, t)
    x = u-cx; bottom = top_v-.62+.55*(x/hw)**2                        # hem: a soft curve across the chest
    drape = sstep(e, -e, np.abs(x)-half)*sstep(-e, e, v-bottom)*(v < -.10)*sstep(.15, .5, cv2.dilate(pers, ell(max(1, round(.035*s)))))
    long = blur(np.clip(cv2.morphologyEx(hair, cv2.MORPH_CLOSE, ell(max(1, round(.06*s))))*1.3, 0, 1), .05*s); long = sstep(.32, .45, cv2.dilate(long, ell(max(1, round(.05*s)))))*sstep(1.8, 1.7, np.abs(u))
    a = np.maximum(np.maximum(head, drape), long)
    z = .2; lo = cv2.resize(a, None, fx=z, fy=z, interpolation=cv2.INTER_AREA); lo = cv2.copyMakeBorder(lo, 40, 40, 40, 40, cv2.BORDER_CONSTANT)     # long hair becomes one wide shawl, not separate tails
    lo = cv2.morphologyEx(lo, cv2.MORPH_CLOSE, ell(max(1, round(.45*s*z))))[40:-40, 40:-40]; lo = cv2.resize(cv2.GaussianBlur(lo, (0, 0), max(.6, .05*s*z)), a.shape[::-1])
    a = np.maximum(a, sstep(.4, .6, lo)*(v < -.35)*sstep(.3, .6, cv2.dilate(pers, ell(max(1, round(.03*s))))))
    a = sstep(.42, .58, cv2.GaussianBlur(a, (0, 0), max(.8, .035*s)))
    # --- opening: the face outline, a little lower on the forehead
    P = L[OVAL].copy(); d = (P-o)@up/s; P -= np.outer(np.clip(d-.34, 0, 1)*.45*s, up); pc = P.mean(0); P = pc+(P-pc)*np.float32([.97, .985])
    hole = np.zeros(a.shape, np.uint8); cv2.fillPoly(hole, [np.round((P-[x0, y0])*16).astype(np.int32)], 255, cv2.LINE_AA, 4); hole = cv2.GaussianBlur(hole.astype(np.float32)/255, (0, 0), max(.7, .012*s)); hole = sstep(.3, .7, hole)
    for w, i in ((15, 19), (16, 20)):                               # a hand in front of the chest stays in front
        if kp[w, 2] > .5: hc = kp[w, :2]*.4+kp[i, :2]*.6; a *= sstep(.30*s, .36*s, np.hypot(xx-hc[0], yy-hc[1]))
    a = a*(1-hole)
    # --- height: round head, neck hollow, folds
    n = TEX.shape[0]; q = n/(2*R); M = np.float32([[rt[0]*q/s, rt[1]*q/s, 0], [-up[0]*q/s, -up[1]*q/s, 0]]); M[:, 2] = [n/2-(M[0, 0]*(c[0]-x0)+M[0, 1]*(c[1]-y0)), n/2-(M[1, 0]*(c[0]-x0)+M[1, 1]*(c[1]-y0))]
    fold = cv2.warpAffine(TEX, M, (x1-x0, y1-y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    dist = cv2.distanceTransform((hole < .5).astype(np.uint8), cv2.DIST_L2, 5)/s; dist = cv2.GaussianBlur(dist, (0, 0), max(1., .012*s)); body = np.maximum(a, hole)
    ball = np.sqrt(np.clip(1-(u/.62)**2-((v-.08)/.76)**2, 0, 1))*.42; torso = np.sqrt(np.clip(1-(x/(hw*1.25))**2, 0, 1))*.34*sstep(-.35, -.8, v)
    h = np.maximum(ball, torso); h = blur(h, .05*s)+fold*.030*sstep(0, .06, dist)+.020*np.exp(-((dist-.04)/.035)**2)              # rolled edge around the face
    h = h*s; gx, gy = cv2.Sobel(h, cv2.CV_32F, 1, 0, scale=1/8), cv2.Sobel(h, cv2.CV_32F, 0, 1, scale=1/8); nz = 1/np.sqrt(1+gx*gx+gy*gy)
    # --- light side, read off the face
    face = C[3][sl] > .6; g = cv2.cvtColor(img[sl], cv2.COLOR_BGR2GRAY).astype(np.float32)
    if face.sum() > 60:
        r = face & (g > 25); fx = np.polyfit(u[r], g[r], 1)[0]/max(20., g[r].mean()); lv = float(np.clip(np.percentile(g[r], 60)/150, .35, 1.25))
        mem['fl'] = mem.get('fl', fx)*.92+fx*.08; mem['lv'] = mem.get('lv', lv)*.92+lv*.08
    lx = float(np.clip(mem.get('fl', 0)*1.2, -.7, .7)); l = np.array([lx, -.62, .75]); l /= np.linalg.norm(l)
    dif = np.clip((-gx*l[0]-gy*l[1]+l[2])*nz, 0, 1.2); cav = np.clip(blur(h, .06*s)-h, 0, None)/(.03*s)
    shade = (.34+.86*dif)*(1-.38*np.clip(cav, 0, 1))*(1-.40*np.exp(-((v+.62)/.13)**2)*sstep(.42, .1, np.abs(u)))        # shadow under the chin
    edge = blur(np.maximum(body, 0), .04*s); shade *= 1-.22*(1-sstep(.45, 1., edge)); shade *= .55+.45*mem.get('lv', 1.)
    k = np.float32(color)[None, None]; fab = k*shade[..., None]; fab += (np.clip(dif-.86, 0, 1)*55*mem.get('lv', 1.))[..., None]
    # --- soft shadow the cloth throws on the face
    inn = cv2.distanceTransform((hole > .5).astype(np.uint8), cv2.DIST_L2, 5)/s; mul = 1-.34*np.exp(-(inn/.035)**2)*hole
    mul = mul*(1-.35*blur(a, .05*s)*(1-a)*pers*(v < -.5)); return a.astype(np.float32), fab.astype(np.float32), mul.astype(np.float32), (x0, y0, x1, y1)
