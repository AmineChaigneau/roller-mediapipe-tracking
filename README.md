Roller Pose Pipeline

## Quickstart

1. Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies (pinned):

```bash
pip install -r requirements.txt
```

3. Install package (editable):

```bash
pip install -e .
```

4. Download pose model:

```bash
roller download-model
```

5. Process all videos in data/ and write outputs/ overlays and CSVs:

```bash
roller process-all --data-dir data --out-dir outputs --max-poses 6
```

## CLI examples

- Download model:

```bash
roller download-model
```

- Process all videos with SORT tracking (recommended):

```bash
roller process-all --data-dir data --out-dir outputs --max-poses 6 --tracker sort
```

- Process with landmark-based tracking (more stable with occlusions):

```bash
roller process-all --data-dir data --out-dir outputs_landmark --max-poses 6 --tracker landmark
```

- Disable tracking (simple IoU IDs):

```bash
roller process-all --data-dir data --out-dir outputs_no_track --tracker none
```

- Faster pass (process every 2nd frame):

```bash
roller process-all --data-dir data --out-dir outputs_fast --frame-stride 2 --tracker sort
```

## Outputs

- CSV per video: `outputs/<video_stem>/<video_stem>_poses.csv`
- Overlay MP4: `outputs/<video_stem>/<video_stem>_overlay.mp4`

Example overlay frame:

![Output example](output-example.png)

## Notes

- Videos should be in data/ as .mp4 files.
- If ffmpeg codecs are missing, OpenCV fallback uses mp4v. On macOS this works with AVFoundation.
- To freeze exact versions after a successful run:

```bash
pip freeze > requirements.lock.txt
```
