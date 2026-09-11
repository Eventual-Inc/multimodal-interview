### Getting Started

Requires [uv](https://docs.astral.sh/uv/) and credentials from the interview organizers.

```bash
# Fill in AWS credentials in .env.template
cp .env.template .env
# Fill in AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY

# Download dataset
uv run scripts/download_dataset.py # Download all → ./data/

# Visualize a local episode / span folder
uv run scripts/visualize.py
```

Check `download_dataset.py` for more options.

### Visualize

After something is in `./data/`, open the local viewer:

```bash
uv run scripts/visualize.py
# or: uv run scripts/visualize.py --data data --port 8765 --no-open
```

The browser UI plays the four cameras, plots force / gripper / pose, and shows a clickable high-level + low-level action timeline (Pick, Insert, Place, …) synced to playback.

Action labels come from [`spans_data.json`](spans_data.json) (keyed by clip folder id under `data/`). Per-episode JSON or HDF5 `segments_info` are used as fallbacks if present.

### Dataset Structure

Located at `s3://reassemble/episodes/`

```
train/
├── <episode_id>/
│   ├── <episode_id>.h5                             # Raw telemetry data
│   ├── <episode_id>.videos.json                    # Metadata (video composition, span labels, etc)
│   ├── <episode_id>_capture_node-camera-image.mp4  # Light-based camera
│   ├── <episode_id>_hama1.mp4                      # Left-mounted camera
│   ├── <episode_id>_hama2.mp4                      # Right-mounted camera
│   ├── <episode_id>_hand.mp4                       # Wrist-mounted camera (on robot)
├── <episode_id>/
│   ├── ...
├── ...
test/
...
```
