# Eventual Multimodal Practitioners Interview

Predict the high-level actions in each robot clip: where each action starts and ends, its label
(such as `Pick` or `Insert`), and whether it succeeds. Train on `train/`, check your work on
`validation/`, and generate predictions for the unlabeled `test/` clips. The prediction format is
one JSON object per episode:

```json
[{"episode": "validation/<episode_id>", "segments": [{"start": 0.0, "end": 10.4, "label": "Pick", "success": true}]}]
```

The [full interview instructions on Notion](https://app.notion.com/p/Public-Multimodal-Practitioners-Question-v2-3d7091bd863480cd8207cc0f4ac77b07?source=copy_link)
cover the complete task and submission requirements.

### Getting Started

Pick whichever setup you're most comfortable with. The full dataset (~10 GB) is already on the
Modal volume `reassemble` in our workspace, so on Modal there's nothing to download.

#### Option A: Modal Notebook (no setup)

1. Accept the invite to the `eventual-interview` Modal workspace.
2. Open [modal.com/notebooks](https://modal.com/notebooks), create a notebook, and attach the `reassemble` volume.
   It mounts at `/mnt/reassemble` with `train/`, `validation/`, `test/` inside.
3. Upload `spans_data.json` and `scoring.py` from this repo, or `!git clone` it.

#### Option B: Modal CLI

```bash
pip install modal
modal setup                          # log in via browser
modal profile activate eventual-interview
modal run modal_app.py               # runs baseline.py on the volume, writes predictions.json
```

[`modal_app.py`](modal_app.py) mounts the volume at `/data`. Copy it to run your own code.

#### Option C: Local

Requires [uv](https://docs.astral.sh/uv/). The read-only dataset credentials are in `.env`.
For a first pass:

```bash
uv run scripts/download_dataset.py --sample 5   # 5 clips per split (~250 MB)
uv run scripts/visualize.py                      # inspect in browser, then press Ctrl+C
uv run baseline.py                              # write predictions.json and print validation scores
```

The five-clip sample checks that the workflow runs; its scores can be zero. Download more
training clips before judging model quality.

Edit `baseline.py` to try a model, then run it again. It is a telemetry-only starting point;
the visual embeddings described below are available if you want to use the cameras. Download
more clips with `uv run scripts/download_dataset.py --split train` or the full dataset (~10 GB)
with `uv run scripts/download_dataset.py`.
Once your model is ready, `uv run baseline.py --eval-split test --out test_predictions.json`
writes test predictions without attempting to score them.

### Check your predictions

The score is text printed in the terminal, not a page in the viewer. `baseline.py` prints it
after writing `predictions.json`. To score your own JSON file separately, run:

```bash
uv run scoring.py --pred predictions.json --split validation
```

The exact-sequence score counts clips whose ordered `(label, success)` actions all match.
Average sequence similarity reflects partial agreement and is a diagnostic, not part of the
exact score. Boundary error is shown only for clips with an exact sequence match;
`n/a` means there were none. With a sample download, `gt missing pred` lists the validation
clips you have not downloaded or predicted. Add `--out report.json` to save per-clip results.

### Visualize

```bash
uv run scripts/visualize.py
```

Opens `http://localhost:8765` (use Chrome; Firefox-based browsers show the videos ~3 s late). It plays
the four cameras, plots force / gripper / pose, and shows the action timeline, all on a shared playhead.

![Local Viewer](./visualization-screenshot.png)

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
│   │   ├──📄 compensated_base_torque - N_bt x 3 (x, y, z)
│   │   ├──📄 gripper_positions - N_grip x 2 (left, right)
│   │   ├──📄 joint_efforts - N_je x 7 (one for each joint)
│   │   ├──📄 joint_positions - N_jp x 7 (one for each joint)
│   │   ├──📄 joint_velocities - N_jv x 7 (one for each joint)
│   │   ├──📄 measured_force - N_mf x 3 (x, y, z)
│   │   ├──📄 measured_torque - N_mt x 3 (x, y, z)
│   │   ├──📄 pose - N_poses x 7 (x, y, z, qw, qx, qy, qz)
│   │   └──📄 velocity - N_vels x 6 (x, y, z, ω, γ, θ)
│   ├──📁 timestamps                                # seconds since clip start, one per sample / video frame
│   │   ├──📄 hama1 - N_hama1 x 1
│   │   ├──📄 hama2 - N_hama2 x 1
│   │   ├──📄 hand - N_hand x 1
│   │   ├──📄 capture_node-camera-image - N_capture x 1
│   │   ├──📄 compensated_base_force - N_bf x 1
│   │   ├──📄 compensated_base_torque - N_bt x 1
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

Use `timestamps/<camera>[i]` for frame times, not the video's own clock: the cameras run at different,
slightly irregular rates, but each mp4 is encoded at a nominal fps.
