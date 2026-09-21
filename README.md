# Eventual Multimodal Practitionr Interview:

You can find the full instructions on Notion [here](https://app.notion.com/p/Public-Multimodal-Practitioners-Question-v2-3d7091bd863480cd8207cc0f4ac77b07?source=copy_link).

### Getting Started

Requires [uv](https://docs.astral.sh/uv/) and credentials from the interview organizers.

```bash
# Fill in AWS credentials in .env.template
cp .env.template .env
# Fill in AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY

# Download dataset
uv run scripts/download_dataset.py               # all splits to `./data/`
uv run scripts/download_dataset.py --split train # or one split at a time

# Visualize a local episode / span folder
uv run scripts/visualize.py
```

The following URL should open in your browser: `http://localhost:8765`, that looks like so:

![Local Viewer](./visualization-screenshot.png)

Check `download_dataset.py` for more options.

### Visualize

After something is in `./data/`, open the local viewer:

```bash
uv run scripts/visualize.py
# or: uv run scripts/visualize.py --data data --port 8765 --no-open
```

The browser UI plays the four cameras, plots force / gripper / pose, and shows a clickable high-level + low-level action timeline (Pick, Insert, Place, …) synced to playback.

Action labels come from [`spans_data.json`](spans_data.json) (keyed by clip folder id). It covers the train and validation clips; test labels are withheld, so test clips show no timeline.

### Visual Embeddings

Each clip folder ships a `<episode_id>_dinov2.h5` with DINOv2 ViT-B/14 (`facebook/dinov2-base`)
CLS features, so you do not need a GPU to get visual features. Frames are sampled at 2 Hz per
camera:

```
<camera>/features     (N, 768) float16  # CLS token
<camera>/frame_index  (N,)     int32    # index into the mp4
<camera>/timestamp    (N,)     float64  # seconds, same clock as timestamps/<camera> in the telemetry h5
```

```python
import h5py
with h5py.File("data/train/<episode_id>/<episode_id>_dinov2.h5") as f:
    feats = f["hand/features"][:]      # (N, 768)
    t = f["hand/timestamp"][:]         # align with robot_state via timestamps/
```

The mp4s remain in each folder, so you can also use your own encoder or sample rate.

### Dataset Structure

Located at `s3://multimodal-interview/reassemble/`, split into `train/`, `validation/` and
`test/`. `splits.json` beside them lists the clip ids of each split. The episodes are divided by date & time from the original source.

```
train/
├── <episode_id>/
│   ├── <episode_id>.h5                             # Raw telemetry data
│   ├──📁 robot_state
│   │   ├──📄 compensated_base_force - N_bf x 3 (x, y, z)
│   │   ├──📄 compenseted_base_torque - N_bt x 3 (x, y, z)
│   │   ├──📄 gripper_positions - N_grip x 2 (left, right)
│   │   ├──📄 joint_efforts - N_je x 7 (one for each joint)
│   │   ├──📄 joint_positions - N_jp x 7 (one for each joint)
│   │   ├──📄 joint_velocities - N_jv x 7 (one for each joint)
│   │   ├──📄 measured_force - N_mf x 3 (x, y, z)
│   │   ├──📄 measured_torque - N_mt x 7 (x, y, z)
│   │   ├──📄 pose - N_poses x 7 (x, y, z, qw, qx, qy, qz)
│   │   └──📄 velocity - N_vels x 7 (x, y, z, ω, γ, θ)
│   ├──📁 timestamps
│   │   ├──📄 hama1 - N_hama1 x 1
│   │   ├──📄 hama2 - N_hama1 x 1
│   │   ├──📄 hand - N_hand x 1
│   │   ├──📄 capture_node - N_capture x 1
│   │   ├──📄 compensated_base_force - N_bf x 1
│   │   ├──📄 compenseted_base_torque - N_bt x 1
│   │   ├──📄 gripper_positions - N_grip x 1
│   │   ├──📄 joint_efforts - N_je x 1
│   │   ├──📄 joint_positions - N_jp x 1
│   │   ├──📄 joint_velocities - N_jv x 1
│   │   ├──📄 measured_force - N_mf x 1
│   │   ├──📄 measured_torque - N_mt x 1
│   │   ├──📄 pose - N_poses x 1
│   │   └──📄 velocity - N_vels x 1
│   ├── <episode_id>_capture_node-camera-image.mp4  # Light-based camera
│   ├── <episode_id>_hama1.mp4                      # Left-mounted camera
│   ├── <episode_id>_hama2.mp4                      # Right-mounted camera
│   ├── <episode_id>_hand.mp4                       # Wrist-mounted camera (on robot)
│   ├── <episode_id>_dinov2.h5                      # Precomputed DINOv2 frame embeddings (2 Hz)
├── <episode_id>/
│   ├── ...
├── ...
validation/
...
test/
...
splits.json                                         # clip ids per split
```
