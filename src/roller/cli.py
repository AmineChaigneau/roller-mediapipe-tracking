import os
import sys
from pathlib import Path

import click

from .model import ensure_pose_model
from .extract import process_video_with_overlay
from .io_utils import find_videos_in_dir, ensure_directory


@click.group()
def app() -> None:
    """Roller pose extraction CLI."""


@app.command("download-model")
@click.option("--model-path", default="models/pose_landmarker_full.task", show_default=True, help="Destination path for the MediaPipe pose model")
def download_model(model_path: str) -> None:
    """Download MediaPipe Pose Landmarker model to local models folder."""
    model_path_obj = Path(model_path)
    model_path_obj.parent.mkdir(parents=True, exist_ok=True)
    ensure_pose_model(model_path_obj)
    click.echo(f"Model ready at {model_path_obj}")


@app.command("process-all")
@click.option("--data-dir", default="data", show_default=True, help="Directory containing input .mp4 files")
@click.option("--out-dir", default="outputs", show_default=True, help="Directory for CSVs and overlay videos")
@click.option("--model-path", default="models/pose_landmarker_full.task", show_default=True, help="Path to MediaPipe pose model .task file")
@click.option("--max-poses", default=6, show_default=True, help="Maximum number of people to detect per frame")
@click.option("--frame-stride", default=1, show_default=True, help="Process every Nth frame for speed vs accuracy")
@click.option("--show", is_flag=True, default=False, help="Preview overlay in a window while processing")
@click.option("--tracker", type=click.Choice(["none", "sort", "landmark"], case_sensitive=False), default="sort", show_default=True, help="Tracking method for stable IDs")
def process_all(data_dir: str, out_dir: str, model_path: str, max_poses: int, frame_stride: int, show: bool, tracker: str) -> None:
    """Process all .mp4 files in the data directory and produce CSV and overlay MP4 per video."""
    data_dir_p = Path(data_dir)
    out_dir_p = Path(out_dir)
    ensure_directory(out_dir_p)

    videos = find_videos_in_dir(data_dir_p)
    if not videos:
        click.echo(f"No .mp4 files found in {data_dir_p}")
        sys.exit(1)

    ensure_pose_model(Path(model_path))

    for video_path in videos:
        stem = video_path.stem
        video_out_dir = out_dir_p / stem
        ensure_directory(video_out_dir)

        csv_path = video_out_dir / f"{stem}_poses.csv"
        overlay_path = video_out_dir / f"{stem}_overlay.mp4"

        click.echo(f"Processing {video_path} → {csv_path.name}, {overlay_path.name}")
        process_video_with_overlay(
            video_path=video_path,
            model_path=Path(model_path),
            csv_out_path=csv_path,
            overlay_out_path=overlay_path,
            max_poses=max_poses,
            frame_stride=frame_stride,
            preview=show,
            tracker_name=tracker.lower(),
        )


