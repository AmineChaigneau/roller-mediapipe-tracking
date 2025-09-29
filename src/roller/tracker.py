from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
from scipy.optimize import linear_sum_assignment


def _bbox_to_z(bbox: np.ndarray) -> np.ndarray:
    # bbox: [x1, y1, x2, y2] → z: [x, y, s, r]
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    s = w * h
    r = w / (h + 1e-6)
    return np.array([x, y, s, r], dtype=np.float32)


def _z_to_bbox(x: np.ndarray) -> np.ndarray:
    # x: [x, y, s, r, vx, vy, vs]
    x_c, y_c, s, r = x[0], x[1], x[2], x[3]
    w = np.sqrt(s * r)
    h = np.maximum(1.0, s / (w + 1e-6))
    x1 = x_c - w / 2.0
    y1 = y_c - h / 2.0
    x2 = x_c + w / 2.0
    y2 = y_c + h / 2.0
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _iou_matrix(tracks: List[np.ndarray], detections: np.ndarray) -> np.ndarray:
    if len(tracks) == 0 or detections.size == 0:
        return np.zeros((len(tracks), len(detections)), dtype=np.float32)
    ious = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    for i, tb in enumerate(tracks):
        tx1, ty1, tx2, ty2 = tb
        t_area = max(0.0, tx2 - tx1) * max(0.0, ty2 - ty1)
        for j, db in enumerate(detections):
            dx1, dy1, dx2, dy2 = db
            inter_x1 = max(tx1, dx1)
            inter_y1 = max(ty1, dy1)
            inter_x2 = min(tx2, dx2)
            inter_y2 = min(ty2, dy2)
            inter = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)
            d_area = max(0.0, dx2 - dx1) * max(0.0, dy2 - dy1)
            union = t_area + d_area - inter + 1e-6
            ious[i, j] = inter / union
    return ious


@dataclass
class _KalmanParams:
    dt: float = 1.0
    std_acc: float = 1.0
    std_meas: float = 1.0


class _KalmanBox:
    def __init__(self, init_bbox: np.ndarray) -> None:
        # State: [x, y, s, r, vx, vy, vs]
        self.x = np.zeros((7, 1), dtype=np.float32)
        z = _bbox_to_z(init_bbox)
        self.x[0:4, 0] = z
        # State covariance
        self.P = np.eye(7, dtype=np.float32) * 10.0
        # Dynamics
        self.F = np.eye(7, dtype=np.float32)
        self.F[0, 4] = 1.0
        self.F[1, 5] = 1.0
        self.F[2, 6] = 1.0
        # Measurement model
        self.H = np.zeros((4, 7), dtype=np.float32)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.H[3, 3] = 1.0
        # Process and measurement noise
        self.Q = np.eye(7, dtype=np.float32)
        self.R = np.eye(4, dtype=np.float32)

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, bbox: np.ndarray) -> None:
        z = _bbox_to_z(bbox).reshape(4, 1)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0], dtype=np.float32)
        self.P = (I - K @ self.H) @ self.P

    def get_bbox(self) -> np.ndarray:
        return _z_to_bbox(self.x.flatten())


class SortTracker:
    def __init__(self, max_age: int = 30, min_hits: int = 1, iou_threshold: float = 0.3) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks: Dict[int, _KalmanBox] = {}
        self.track_ages: Dict[int, int] = {}
        self.track_hits: Dict[int, int] = {}
        self.next_track_id: int = 0

    def _create_track(self, bbox: np.ndarray) -> int:
        tid = self.next_track_id
        self.next_track_id += 1
        self.tracks[tid] = _KalmanBox(bbox)
        self.track_ages[tid] = 0
        self.track_hits[tid] = 1
        return tid

    def update(self, detections: np.ndarray) -> List[int]:
        # Step 1: predict all tracks
        for tid, kf in self.tracks.items():
            kf.predict()
            self.track_ages[tid] += 1

        # Step 2: build IoU matrix (tracks x detections)
        track_ids = list(self.tracks.keys())
        track_bboxes = [self.tracks[tid].get_bbox() for tid in track_ids]
        ious = _iou_matrix(track_bboxes, detections)

        # Step 3: Hungarian assignment with IOU cost
        det_to_track: List[int] = [-1] * len(detections)
        if len(track_ids) > 0 and len(detections) > 0:
            cost = 1.0 - ious
            row_ind, col_ind = linear_sum_assignment(cost)
            assigned_tracks = set()
            assigned_dets = set()
            for r, c in zip(row_ind, col_ind):
                if ious[r, c] >= self.iou_threshold:
                    tid = track_ids[r]
                    self.tracks[tid].update(detections[c])
                    self.track_ages[tid] = 0
                    self.track_hits[tid] += 1
                    det_to_track[c] = tid
                    assigned_tracks.add(tid)
                    assigned_dets.add(c)

            # Unmatched detections → create new tracks
            for det_idx in range(len(detections)):
                if det_idx not in assigned_dets:
                    tid_new = self._create_track(detections[det_idx])
                    det_to_track[det_idx] = tid_new

            # Unmatched tracks: keep but age them; delete if too old
            for tid in track_ids:
                if tid not in assigned_tracks:
                    # already aged; if exceeds max_age, delete
                    if self.track_ages[tid] > self.max_age:
                        self._delete_track(tid)
        else:
            # No existing tracks → initialize for all detections
            for det_idx in range(len(detections)):
                tid_new = self._create_track(detections[det_idx])
                det_to_track[det_idx] = tid_new

        return det_to_track

    def _delete_track(self, tid: int) -> None:
        if tid in self.tracks:
            del self.tracks[tid]
        if tid in self.track_ages:
            del self.track_ages[tid]
        if tid in self.track_hits:
            del self.track_hits[tid]


class LandmarkTracker:
    def __init__(self, iou_weight: float = 0.3, l2_weight: float = 0.7, max_age: int = 30, match_threshold: float = 0.7) -> None:
        # Lower match_threshold is stricter (since cost smaller is better)
        self.iou_weight = iou_weight
        self.l2_weight = l2_weight
        self.max_age = max_age
        self.match_threshold = match_threshold
        self.tracks_landmarks: Dict[int, np.ndarray] = {}
        self.tracks_bboxes: Dict[int, np.ndarray] = {}
        self.track_ages: Dict[int, int] = {}
        self.next_track_id: int = 0

        # Indices to use for distance (shoulders, hips, knees, ankles, elbows, wrists)
        self.key_indices = np.array([11, 12, 23, 24, 25, 26, 27, 28, 13, 14, 15, 16], dtype=np.int32)

    def _norm_factor(self, bbox: np.ndarray) -> float:
        w = max(1.0, bbox[2] - bbox[0])
        h = max(1.0, bbox[3] - bbox[1])
        return np.sqrt(w * w + h * h)

    def _pairwise_l2(self, tracks_lm: List[np.ndarray], dets_lm: List[np.ndarray], tracks_bb: List[np.ndarray], dets_bb: List[np.ndarray]) -> np.ndarray:
        if len(tracks_lm) == 0 or len(dets_lm) == 0:
            return np.zeros((len(tracks_lm), len(dets_lm)), dtype=np.float32)
        D = np.zeros((len(tracks_lm), len(dets_lm)), dtype=np.float32)
        for i, (tlm, tbb) in enumerate(zip(tracks_lm, tracks_bb)):
            t_kp = tlm[self.key_indices, :2]  # (K,2)
            t_norm = self._norm_factor(tbb)
            for j, (dlm, dbb) in enumerate(zip(dets_lm, dets_bb)):
                d_kp = dlm[self.key_indices, :2]
                d_norm = self._norm_factor(dbb)
                # Normalize by average scale to be scale-invariant
                scale = max(1.0, 0.5 * (t_norm + d_norm))
                D[i, j] = float(np.linalg.norm((t_kp - d_kp) / scale))
        # Convert distances to [0,1]-like range by tanh
        return np.tanh(D)

    def _cost_matrix(self, tracks_bb: List[np.ndarray], dets_bb: List[np.ndarray], tracks_lm: List[np.ndarray], dets_lm: List[np.ndarray]) -> np.ndarray:
        iou = _iou_matrix(tracks_bb, np.stack(dets_bb) if len(dets_bb) else np.zeros((0, 4), dtype=np.float32))
        l2 = self._pairwise_l2(tracks_lm, dets_lm, tracks_bb, dets_bb) if tracks_lm and dets_lm else np.zeros_like(iou)
        # Cost is lower for better matches
        return self.iou_weight * (1.0 - iou) + self.l2_weight * l2

    def update(self, detections: np.ndarray, landmarks: List[np.ndarray]) -> List[int]:
        # Age tracks
        for tid in list(self.track_ages.keys()):
            self.track_ages[tid] += 1

        track_ids = list(self.tracks_bboxes.keys())
        track_bboxes = [self.tracks_bboxes[tid] for tid in track_ids]
        track_landmarks = [self.tracks_landmarks[tid] for tid in track_ids]

        det_bboxes = [detections[i] for i in range(len(detections))]
        det_landmarks = landmarks

        det_to_track: List[int] = [-1] * len(det_bboxes)

        if len(track_ids) > 0 and len(det_bboxes) > 0:
            cost = self._cost_matrix(track_bboxes, det_bboxes, track_landmarks, det_landmarks)
            row_ind, col_ind = linear_sum_assignment(cost)
            assigned_tracks = set()
            assigned_dets = set()
            for r, c in zip(row_ind, col_ind):
                if cost[r, c] <= self.match_threshold:
                    tid = track_ids[r]
                    self.tracks_bboxes[tid] = det_bboxes[c].astype(np.float32)
                    self.tracks_landmarks[tid] = det_landmarks[c]
                    self.track_ages[tid] = 0
                    det_to_track[c] = tid
                    assigned_tracks.add(tid)
                    assigned_dets.add(c)

            # Unmatched detections → new tracks
            for det_idx in range(len(det_bboxes)):
                if det_idx not in assigned_dets:
                    tid_new = self._create_track(det_bboxes[det_idx], det_landmarks[det_idx])
                    det_to_track[det_idx] = tid_new

            # Remove aged-out tracks
            for tid in track_ids:
                if tid not in assigned_tracks and self.track_ages[tid] > self.max_age:
                    self._delete_track(tid)
        else:
            for det_idx in range(len(det_bboxes)):
                tid_new = self._create_track(det_bboxes[det_idx], det_landmarks[det_idx])
                det_to_track[det_idx] = tid_new

        return det_to_track

    def _create_track(self, bbox: np.ndarray, landmarks: np.ndarray) -> int:
        tid = self.next_track_id
        self.next_track_id += 1
        self.tracks_bboxes[tid] = bbox.astype(np.float32)
        self.tracks_landmarks[tid] = landmarks
        self.track_ages[tid] = 0
        return tid

    def _delete_track(self, tid: int) -> None:
        if tid in self.tracks_bboxes:
            del self.tracks_bboxes[tid]
        if tid in self.tracks_landmarks:
            del self.tracks_landmarks[tid]
        if tid in self.track_ages:
            del self.track_ages[tid]


