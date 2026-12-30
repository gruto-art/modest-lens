"""Who is in the frame, and which pixels are skin / clothes / hair."""
import os, cv2, numpy as np, onnxruntime as ort, mediapipe as mp
from mediapipe.tasks import python as T
from mediapipe.tasks.python import vision as V
from pathlib import Path
M = Path(__file__).resolve().parent.parent / 'models'
ort.set_default_logger_severity(3)

def make(cls, opt, model, **kw):
    """GPU when available (20x faster here), CPU otherwise"""
    for d in (T.BaseOptions.Delegate.GPU, T.BaseOptions.Delegate.CPU):
        try: return cls.create_from_options(opt(base_options=T.BaseOptions(str(M/model), delegate=d), **kw))
        except Exception as e: err = e
    raise err
def rgba(bgr): return mp.Image(image_format=mp.ImageFormat.SRGBA, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA))

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0: return 0.
    i = w * h
    return i / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i)

class People:
    """YOLO11n-seg, persons only -> [(box, score, mask logits at 1/4 letterbox scale)]"""
    def __init__(s):
        p = [('CoreMLExecutionProvider', {'ModelFormat': 'MLProgram', 'MLComputeUnits': os.environ.get('YOLO_UNITS', 'CPUAndGPU')}), 'CPUExecutionProvider']
        try: s.o = ort.InferenceSession(str(M/'yolo11n_seg_b1.onnx'), providers=p)
        except Exception: s.o = ort.InferenceSession(str(M/'yolo11n_seg_b1.onnx'), providers=p[1:])
        s.i = s.o.get_inputs()[0].name
    def __call__(s, bgr, conf=.45):
        H, W = bgr.shape[:2]; r = 640 / max(H, W); h, w = round(H*r), round(W*r)
        x = np.full((640, 640, 3), 114, np.uint8); x[:h, :w] = cv2.resize(bgr, (w, h))
        d, proto = s.o.run(None, {s.i: (x[..., ::-1].transpose(2, 0, 1)[None] / 255).astype(np.float32)})
        d = d[0].T; d = d[(d[:, 4] > conf) & (d[:, 4:84].argmax(1) == 0)]
        if not len(d): return []
        b = np.stack([d[:, 0]-d[:, 2]/2, d[:, 1]-d[:, 3]/2, d[:, 2], d[:, 3]], 1)
        out = []
        for k in np.array(cv2.dnn.NMSBoxes(b.tolist(), d[:, 4].tolist(), conf, .6)).flatten():
            m = (d[k, 84:] @ proto[0].reshape(32, -1)).reshape(160, 160)[:max(1, round(h/4)), :max(1, round(w/4))]
            x0, y0, bw, bh = b[k] / r
            # mask logits mean nothing outside the person's own box: there they light up on neighbours too
            q = 4/r; X0, Y0, X1, Y1 = int(x0/q), int(y0/q), int(np.ceil((x0+bw)/q))+1, int(np.ceil((y0+bh)/q))+1
            z = np.full_like(m, -9.); sl = np.s_[max(0, Y0-1):Y1, max(0, X0-1):X1]; z[sl] = m[sl]; m = z
            out.append((np.array([max(0, x0), max(0, y0), min(W, x0+bw), min(H, y0+bh)]), float(d[k, 4]), m))
        return out

class Faces:
    """YuNet face boxes + InsightFace gender/age estimate."""
    def __init__(s):
        s.d = cv2.FaceDetectorYN.create(str(M/'yunet.onnx'), '', (640, 360), .7)
        s.g = ort.InferenceSession(str(M/'genderage.onnx'), providers=['CPUExecutionProvider'])
    def __call__(s, bgr):
        H, W = bgr.shape[:2]; k = min(1, 960 / max(H, W)); im = cv2.resize(bgr, None, fx=k, fy=k)
        s.d.setInputSize((im.shape[1], im.shape[0])); _, f = s.d.detect(im); out = []
        for q in (f if f is not None else []):
            x, y, w, h = q[:4] / k
            if h < 28: continue                       # too small for a usable age estimate
            sc = 96 / (max(w, h) * 1.5); cx, cy = x + w/2, y + h/2
            c = cv2.warpAffine(bgr, np.float32([[sc, 0, 48-cx*sc], [0, sc, 48-cy*sc]]), (96, 96))
            p = s.g.run(None, {s.g.get_inputs()[0].name: c[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
            out.append((np.array([x, y, x+w, y+h]), float(p[0] - p[1]), float(p[2] * 100)))   # box, female score, age
        return out

class Parser:
    """MediaPipe selfie_multiclass: 0 bg, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other"""
    def __init__(s):
        s.s = make(V.ImageSegmenter, V.ImageSegmenterOptions, 'selfie_multiclass.tflite', output_confidence_masks=True, output_category_mask=False)
    def __call__(s, crop):
        r = s.s.segment(rgba(cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)))
        return np.stack([m.numpy_view().squeeze() for m in r.confidence_masks]).astype(np.float32)

class Pose:
    def __init__(s):
        s.p = make(V.PoseLandmarker, V.PoseLandmarkerOptions, 'pose_lite.task', num_poses=1)
    def __call__(s, crop):
        h, w = crop.shape[:2]; k = min(1, 384 / max(h, w)); im = cv2.resize(crop, None, fx=k, fy=k)
        r = s.p.detect(rgba(im))
        return np.array([[p.x*w, p.y*h, p.visibility] for p in r.pose_landmarks[0]], np.float32) if r.pose_landmarks else None

class Mesh:
    """478 face points of the largest face in the crop"""
    def __init__(s): s.f = make(V.FaceLandmarker, V.FaceLandmarkerOptions, 'face_landmarker.task', num_faces=1, min_face_detection_confidence=.4)
    def __call__(s, crop):
        h, w = crop.shape[:2]; r = s.f.detect(rgba(crop))
        return np.array([[p.x*w, p.y*h] for p in r.face_landmarks[0]], np.float32) if r.face_landmarks else None
