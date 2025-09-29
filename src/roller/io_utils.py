from pathlib import Path
from typing import List


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def find_videos_in_dir(directory: Path) -> List[Path]:
    return sorted([p for p in directory.glob("*.mp4") if p.is_file()])


