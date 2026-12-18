"""Deterministic synthetic occlusion controls in face-local coordinates."""
from pathlib import Path
import cv2
import numpy as np

CONDITIONS = ('clean', 'lower_face', 'lower_rectangle', 'upper_face', 'missing_visual')


class FaceTracker:
    """YuNet pilot detector with short-lived smoothed nearest-face tracking.

    This does not identify the active speaker in multi-face conversations.
    Production experiments require landmark/active-speaker validation.
    """
    def __init__(self, max_misses=2):
        model = Path(__file__).resolve().parents[2] / 'downloads/detectors/face_detection_yunet_2023mar.onnx'
        if not model.is_file(): raise RuntimeError(f'Missing official OpenCV Zoo YuNet model: {model}')
        self.detector = cv2.FaceDetectorYN.create(str(model), '', (320,320), .8, .3, 5000)
        self.previous = None
        self.misses = 0
        self.max_misses = max_misses

    def detect(self, frame):
        # Bound detector cost on high-resolution videos.
        scale = min(1., 640 / max(frame.shape[:2]))
        small = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame
        self.detector.setInputSize((small.shape[1],small.shape[0]))
        _,detections = self.detector.detect(small)
        faces = detections[:,:4] if detections is not None else []
        if len(faces):
            faces = np.asarray(faces, dtype=float) / scale
            if self.previous is None:
                chosen = max(faces, key=lambda r:r[2]*r[3])
            else:
                center = self.previous[:2]+self.previous[2:]/2
                chosen = min(faces, key=lambda r:np.linalg.norm(r[:2]+r[2:]/2-center))
                # Reset on large jumps (cuts), rather than smoothing across scenes.
                if np.linalg.norm(chosen[:2]+chosen[2:]/2-center) < max(chosen[2:]):
                    chosen = .7*chosen+.3*self.previous
            self.previous, self.misses = chosen, 0
            return chosen.astype(int), 'detected'
        self.misses += 1
        if self.previous is not None and self.misses <= self.max_misses:
            return self.previous.astype(int), 'propagated'
        self.previous = None
        return None, 'failed'


def occlude(frame, box, condition):
    out = frame.copy()
    if condition == 'clean': return out
    if condition == 'missing_visual': return np.zeros_like(out)
    x,y,w,h = map(int,box)
    if condition == 'lower_face':
        # Face-local polygon control, not a photorealistic surgical-mask simulation.
        points = np.array([[x,y+int(.48*h)],[x+int(.5*w),y+int(.40*h)],
                           [x+w,y+int(.48*h)],[x+int(.9*w),y+int(.86*h)],
                           [x+int(.5*w),y+h],[x+int(.1*w),y+int(.86*h)]],np.int32)
        cv2.fillPoly(out,[points],(195,170,120))
    elif condition == 'lower_rectangle':
        cv2.rectangle(out,(x,y+int(.45*h)),(x+w,y+h),(128,128,128),-1)
    elif condition == 'upper_face':
        cv2.rectangle(out,(x,y),(x+w,y+int(.45*h)),(128,128,128),-1)
    else: raise ValueError(condition)
    return out


def crop_face(frame,box):
    x,y,w,h = map(int,box)
    height,width = frame.shape[:2]
    pad = int(.1*max(w,h))
    crop = frame[max(0,y-pad):min(height,y+h+pad), max(0,x-pad):min(width,x+w+pad)]
    if not crop.size: raise ValueError('Invalid face crop')
    return crop
