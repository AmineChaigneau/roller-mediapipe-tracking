from pathlib import Path
import urllib.request


POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
)


def ensure_pose_model(dest_path: Path) -> Path:
    """Ensure the MediaPipe pose .task model exists at dest_path; download if missing."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 1024:
        return dest_path
    urllib.request.urlretrieve(POSE_TASK_URL, dest_path)
    return dest_path


