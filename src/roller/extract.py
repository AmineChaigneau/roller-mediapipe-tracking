from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from .tracker import SortTracker, LandmarkTracker


POSE_CONNECTIONS = [
    # A lightweight subset to visualize primary segments: shoulders, hips, knees, ankles, elbows, wrists
    (11, 12),  # shoulders
    (11, 23),  # left torso
    (12, 24),  # right torso
    (23, 24),  # hips
    (23, 25),  # left thigh
    (25, 27),  # left shank
    (27, 31),  # left ankle-foot approx (ankle to left foot index)
    (24, 26),  # right thigh
    (26, 28),  # right shank
    (28, 32),  # right ankle-foot approx (ankle to right foot index)
    (11, 13),  # left upper arm
    (13, 15),  # left forearm
    (12, 14),  # right upper arm
    (14, 16),  # right forearm
]


@dataclass
class PoseDetection:
    frame_index: int
    person_id: int
    landmarks: np.ndarray  # shape (33, 4): x,y,z,visibility in image coordinates for x,y
    score: float


def _create_pose_landmarker(model_path: Path, num_poses: int) -> vision.PoseLandmarker:
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _assign_prev_indices_by_iou(prev_boxes: List[Tuple[int, int, int, int]], curr_boxes: List[Tuple[int, int, int, int]]) -> List[int]:
    # Simple greedy IoU tracker: for each current box, return the matched prev index or -1
    assigned_prev_idx: List[int] = [-1] * len(curr_boxes)

    def iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
        a_area = max(0, ax2 - ax1) * max(0, ay2 - ay1)
        b_area = max(0, bx2 - bx1) * max(0, by2 - by1)
        union = a_area + b_area - inter_area + 1e-6
        return inter_area / union

    # Build IoU matrix
    if prev_boxes:
        iou_matrix = np.zeros((len(prev_boxes), len(curr_boxes)), dtype=np.float32)
        for i, pb in enumerate(prev_boxes):
            for j, cb in enumerate(curr_boxes):
                iou_matrix[i, j] = iou(pb, cb)
        # Greedy assignment
        while True:
            i_prev, j_curr = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            max_iou = iou_matrix[i_prev, j_curr]
            if max_iou < 0.1:
                break
            assigned_prev_idx[j_curr] = i_prev
            iou_matrix[i_prev, :] = -1
            iou_matrix[:, j_curr] = -1

    return assigned_prev_idx


def _landmarks_to_bbox(landmarks: np.ndarray, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    xs = np.clip(landmarks[:, 0] * img_w, 0, img_w - 1)
    ys = np.clip(landmarks[:, 1] * img_h, 0, img_h - 1)
    x1, y1 = int(np.min(xs)), int(np.min(ys))
    x2, y2 = int(np.max(xs)), int(np.max(ys))
    return x1, y1, x2, y2


def _draw_overlay(image_bgr: np.ndarray, detections: List[PoseDetection]) -> np.ndarray:
    out = image_bgr.copy()
    colors = [(0, 255, 0), (0, 200, 255), (255, 128, 0), (255, 0, 255), (0, 128, 255), (128, 0, 255), (0, 255, 128)]
    for det in detections:
        color = colors[det.person_id % len(colors)]
        lm = det.landmarks
        for a, b in POSE_CONNECTIONS:
            ax, ay = int(lm[a, 0]), int(lm[a, 1])
            bx, by = int(lm[b, 0]), int(lm[b, 1])
            cv2.line(out, (ax, ay), (bx, by), color, 2, cv2.LINE_AA)
        for i in range(lm.shape[0]):
            x, y = int(lm[i, 0]), int(lm[i, 1])
            cv2.circle(out, (x, y), 2, color, -1, cv2.LINE_AA)
        cv2.putText(out, f"ID {det.person_id}", (int(lm[0, 0]), int(lm[0, 1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def process_video_with_overlay(
    video_path: Path,
    model_path: Path,
    csv_out_path: Path,
    overlay_out_path: Path,
    max_poses: int = 6,
    frame_stride: int = 1,
    preview: bool = False,
    tracker_name: str = "sort",
) -> None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    pose = _create_pose_landmarker(model_path, num_poses=max_poses)

    # Video writer for overlay
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(overlay_out_path), fourcc, fps / max(1, frame_stride), (width, height))

    # CSV accumulator
    columns: List[str] = ["frame", "person_id", "score"] + [f"lm{i}_{axis}" for i in range(33) for axis in ("x", "y", "z", "v")]
    rows = []

    prev_boxes: List[Tuple[int, int, int, int]] = []
    prev_ids: List[int] = []
    next_id: int = 0
    sort_tracker: Optional[SortTracker] = SortTracker(max_age=15, min_hits=1, iou_threshold=0.2) if tracker_name == "sort" else None
    lm_tracker: Optional[LandmarkTracker] = LandmarkTracker(iou_weight=0.25, l2_weight=0.75, max_age=20, match_threshold=0.6) if tracker_name == "landmark" else None

    for frame_idx in tqdm(range(total_frames), desc=f"{video_path.name}"):
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx % frame_stride != 0:
            # Write original frame to keep timing aligned if previewing/writing every frame
            writer.write(frame_bgr)
            if preview:
                cv2.imshow("overlay", frame_bgr)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            continue

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = pose.detect_for_video(mp_image, frame_idx)

        detections: List[PoseDetection] = []
        curr_boxes: List[Tuple[int, int, int, int]] = []
        if result.pose_landmarks:
            for pose_idx, lms in enumerate(result.pose_landmarks):
                # lms is list of 33 landmarks with x,y in normalized coordinates
                lm_array = np.zeros((33, 4), dtype=np.float32)
                for i, lm in enumerate(lms):
                    lm_array[i, 0] = lm.x * width
                    lm_array[i, 1] = lm.y * height
                    lm_array[i, 2] = lm.z  # in meters-ish relative scale
                    lm_array[i, 3] = getattr(lm, "visibility", 0.0)
                bbox = _landmarks_to_bbox(lm_array, width, height)
                curr_boxes.append(bbox)
            # ID assignment
            if sort_tracker is not None and len(curr_boxes) > 0:
                dets_np = np.array(curr_boxes, dtype=np.float32)
                det_to_track = sort_tracker.update(dets_np)
                curr_ids = det_to_track
            elif lm_tracker is not None and len(curr_boxes) > 0:
                dets_np = np.array(curr_boxes, dtype=np.float32)
                lm_list = []
                for pose_idx, lms in enumerate(result.pose_landmarks):
                    lm_array = np.zeros((33, 4), dtype=np.float32)
                    for i, lm in enumerate(lms):
                        lm_array[i, 0] = lm.x * width
                        lm_array[i, 1] = lm.y * height
                        lm_array[i, 2] = lm.z
                        lm_array[i, 3] = getattr(lm, "visibility", 0.0)
                    lm_list.append(lm_array)
                det_to_track = lm_tracker.update(dets_np, lm_list)
                curr_ids = det_to_track
            else:
                matched_prev_idx = _assign_prev_indices_by_iou(prev_boxes, curr_boxes)
                curr_ids = []
                for j, prev_idx in enumerate(matched_prev_idx):
                    if prev_idx != -1:
                        curr_ids.append(prev_ids[prev_idx])
                    else:
                        curr_ids.append(next_id)
                        next_id += 1
                prev_boxes = curr_boxes
                prev_ids = curr_ids

            for pose_idx, lms in enumerate(result.pose_landmarks):
                lm_array = np.zeros((33, 4), dtype=np.float32)
                for i, lm in enumerate(lms):
                    lm_array[i, 0] = lm.x * width
                    lm_array[i, 1] = lm.y * height
                    lm_array[i, 2] = lm.z
                    lm_array[i, 3] = getattr(lm, "visibility", 0.0)
                score = 1.0 if result.pose_world_landmarks else 0.9
                detections.append(PoseDetection(frame_index=frame_idx, person_id=curr_ids[pose_idx], landmarks=lm_array, score=score))

        overlay = _draw_overlay(frame_bgr, detections)
        writer.write(overlay)

        # CSV rows
        for det in detections:
            row = [det.frame_index, det.person_id, det.score]
            for i in range(33):
                row.extend(det.landmarks[i, :].tolist())
            rows.append(row)

        if preview:
            cv2.imshow("overlay", overlay)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # Save CSV
    df = pd.DataFrame(rows, columns=columns)
    csv_out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out_path, index=False)


