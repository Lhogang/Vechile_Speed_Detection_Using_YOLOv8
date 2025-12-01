import numpy as np
from scipy.optimize import linear_sum_assignment

class KalmanBoxTracker:
    count = 0
    def __init__(self, bbox):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        self.x = np.array([cx, cy, 0., 0., w, h])
        self.P = np.eye(6) * 10.
        self.F = np.eye(6)
        self.F[0,2] = self.F[1,3] = 1
        self.Q = np.eye(6) * 1e-2
        self.R = np.eye(4)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 1

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.time_since_update += 1
        return self.to_bbox()

    def update(self, bbox, frame_idx=None):
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2)/2
        cy = (y1 + y2)/2
        w = x2 - x1
        h = y2 - y1
        z = np.array([cx, cy, w, h])
        H = np.zeros((4,6))
        H[0,0] = H[1,1] = H[2,4] = H[3,5] = 1
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        y = z - H @ self.x
        self.x += K @ y
        self.P = (np.eye(6) - K @ H) @ self.P
        if frame_idx is not None:
            self.history.append((frame_idx, (int(self.x[0]), int(self.x[1]))))

    def to_bbox(self):
        cx, cy, _, _, w, h = self.x
        return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]

class SortTracker:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []

    def iou(self, bb1, bb2):
        xx1, yy1 = max(bb1[0], bb2[0]), max(bb1[1], bb2[1])
        xx2, yy2 = min(bb1[2], bb2[2]), min(bb1[3], bb2[3])
        w, h = max(0., xx2-xx1), max(0., yy2-yy1)
        inter = w*h
        area1 = (bb1[2]-bb1[0])*(bb1[3]-bb1[1])
        area2 = (bb2[2]-bb2[0])*(bb2[3]-bb2[1])
        return inter / (area1 + area2 - inter + 1e-6)

    def associate(self, dets, trks):
        if len(trks)==0: return [], list(range(len(dets))), []
        iou_matrix = np.zeros((len(dets), len(trks)))
        for d, det in enumerate(dets):
            for t, trk in enumerate(trks):
                iou_matrix[d,t] = self.iou(det, trk)
        matched_idx = linear_sum_assignment(-iou_matrix)
        matched_idx = np.array(matched_idx).T
        matches, unmatched_dets, unmatched_trks = [], [], []
        for d,t in matched_idx:
            if iou_matrix[d,t]<self.iou_threshold:
                unmatched_dets.append(d)
                unmatched_trks.append(t)
            else:
                matches.append((t,d))
        unmatched_dets += [d for d in range(len(dets)) if d not in matched_idx[:,0]]
        unmatched_trks += [t for t in range(len(trks)) if t not in matched_idx[:,1]]
        return matches, unmatched_dets, unmatched_trks

    def update(self, detections, frame_idx):
        trks_pred = [t.predict() for t in self.trackers]
        det_boxes = [d[:4] for d in detections]
        matches, unmatched_dets, unmatched_trks = self.associate(det_boxes, trks_pred)
        for t_idx, d_idx in matches:
            self.trackers[t_idx].update(det_boxes[d_idx], frame_idx)
        for idx in unmatched_dets:
            trk = KalmanBoxTracker(det_boxes[idx])
            trk.update(det_boxes[idx], frame_idx)
            self.trackers.append(trk)
        ret = []
        for trk in list(self.trackers):
            bbox = list(map(int, trk.to_bbox()))
            cx, cy = int(trk.x[0]), int(trk.x[1])
            ret.append({'id': trk.id, 'bbox': bbox, 'centroid': (cx, cy), 'history': trk.history})
        return ret
