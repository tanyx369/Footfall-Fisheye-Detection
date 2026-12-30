"""
Person detection on an overhead fisheye camera by rotating the frame.

How it works
------------
On an overhead fisheye, people near the TOP of the image look upright (head up,
feet toward the centre), which is what YOLO was trained on. People elsewhere are
sideways or upside down. So:

1. Pad the frame into a square centred on the fisheye centre, so rotating it
   never cuts off the corners.
2. Rotate it by 0, 45, 90, ... 315 degrees. Each rotation brings a different
   slice ("sector") of the room to the top.
3. Run YOLO on all rotations in one batch.
4. From each rotation, keep only the detections inside the sector at the top,
   where people are upright. Everywhere else the model is unreliable for that
   rotation, and another rotation covers that area properly.
   Near the centre there is no "upright" direction, so the centre zone is taken
   from the 0-degree pass only.
5. Rotate each kept box's 4 corners back into the original frame. That gives a
   tilted box (polygon) plus a straight box for NMS and tracking.
6. NMS on the tilted boxes removes duplicates where neighbouring sectors
   overlap.

"""

import argparse

import cv2
import numpy as np
from ultralytics import YOLO


class FisheyeRotator:
    """Pads the frame once and builds one rotation matrix per angle."""

    def __init__(self, frame_shape, center, step_deg=45, overlap_deg=10):
        h, w = frame_shape[:2]
        self.cx, self.cy = center
        # Square canvas whose centre is the fisheye centre, big enough that every
        # corner of the frame stays inside after any rotation
        R = max(np.hypot(px - self.cx, py - self.cy) for px in (0, w) for py in (0, h))
        self.S = int(np.ceil(2 * R / 32) * 32)          # multiple of 32 for YOLO
        self.ox = self.S / 2 - self.cx                  # frame -> canvas offset
        self.oy = self.S / 2 - self.cy
        self.angles = list(np.arange(0, 360, step_deg))
        # Each pass keeps detections within +/- half_sector of straight up.
        # The overlap makes neighbouring sectors share a border, so a person on
        # the border is caught by at least one of them (NMS removes the double).
        self.half_sector = np.deg2rad(step_deg / 2 + overlap_deg)

        c = (self.S / 2, self.S / 2)
        self.M = [cv2.getRotationMatrix2D(c, float(a), 1.0) for a in self.angles]
        self.Minv = [cv2.invertAffineTransform(m) for m in self.M]

    def pad(self, img):
        canvas = np.zeros((self.S, self.S, 3), dtype=img.dtype)
        x0, y0 = int(round(self.ox)), int(round(self.oy))
        canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
        return canvas

    def rotations(self, img):
        canvas = self.pad(img)
        return [cv2.warpAffine(canvas, m, (self.S, self.S)) for m in self.M]

    def in_upright_sector(self, x, y):
        """Is point (x, y) of a ROTATED image near straight-up from the centre?"""
        dx, dy = x - self.S / 2, y - self.S / 2
        diff = np.arctan2(dy, dx) - (-np.pi / 2)        # -90 degrees = up (image y points down)
        diff = (diff + np.pi) % (2 * np.pi) - np.pi     # wrap to [-pi, pi]
        return abs(diff) <= self.half_sector

    def to_frame(self, pts, k):
        """Points in rotated image k -> points in the original frame."""
        back = cv2.transform(pts.reshape(1, -1, 2).astype(np.float32), self.Minv[k])[0]
        return back - [self.ox, self.oy]


def poly_iou(a, b):
    """IoU of two convex polygons (the tilted boxes)."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return inter / union if union > 0 else 0.0


def poly_nms(polys, scores, iou=0.4):
    """NMS on the tilted boxes. Plain NMS on straight boxes misses duplicates here:
    a 45-degree box's straight bounding box is much bigger than the person, so
    two detections of the same person can have low straight-box IoU."""
    order = list(np.argsort(scores)[::-1])
    keep = []
    while order:
        i = order.pop(0)
        keep.append(i)
        order = [j for j in order if poly_iou(polys[i], polys[j]) < iou]
    return keep


def detect_rotated(img, model, rotator, conf=0.25, center_radius=120):
    """Returns a list of dicts: {box: [x1,y1,x2,y2], poly: 4x2, score, source}."""
    h, w = img.shape[:2]
    rotated = rotator.rotations(img)
    # One batched call: much faster on a GPU than 8 separate calls
    results = model(rotated, classes=[0], conf=conf, imgsz=rotator.S, verbose=False)

    dets = []
    for k, res in enumerate(results):
        for (x1, y1, x2, y2), s in zip(res.boxes.xyxy.cpu().numpy(),
                                       res.boxes.conf.cpu().numpy()):
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            r = np.hypot(mx - rotator.S / 2, my - rotator.S / 2)
            if r < center_radius:
                if k != 0:                 # centre zone: only the un-rotated pass
                    continue
            elif not rotator.in_upright_sector(mx, my):
                continue                   # this person isn't upright in this rotation
            corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
            poly = rotator.to_frame(corners, k)          # tilted box in the frame
            bx1, by1 = np.clip(poly.min(0), 0, [w - 1, h - 1])
            bx2, by2 = np.clip(poly.max(0), 0, [w - 1, h - 1])
            dets.append(dict(box=[bx1, by1, bx2, by2], poly=poly, score=float(s),
                             source=f"rot{int(rotator.angles[k])}"))

    keep = poly_nms([d["poly"] for d in dets], [d["score"] for d in dets])
    return [dets[i] for i in keep], rotated, results


def draw(img, dets, rotator, center_radius):
    out = img.copy()
    c = (int(rotator.cx), int(rotator.cy))
    cv2.circle(out, c, int(center_radius), (255, 200, 0), 1, cv2.LINE_AA)
    for d in dets:
        cv2.polylines(out, [d["poly"].astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(out, f"people: {len(dets)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 0, 255), 2, cv2.LINE_AA)
    return out


