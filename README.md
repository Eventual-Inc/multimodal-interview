# Eventual Multimodal Practitioners Interview

You can find the full instructions on Notion [here](https://app.notion.com/p/Public-Multimodal-Practitioners-Question-v2-3d7091bd863480cd8207cc0f4ac77b07?source=copy_link).

### Getting Started

Requires [uv](https://docs.astral.sh/uv/). The read-only dataset credentials are in `.env`.

```bash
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

## Solution

Per-frame features at 2 Hz (four DINOv2 CLS streams plus telemetry bin statistics) feed a
dilated temporal CNN with three heads: per-frame verb, per-frame boundary, and per-span
success. A beam decoder then picks the cut set and the token per segment together, under a
trigram grammar and a log-normal duration model fitted on train. The grammar rejects
sequences the per-frame heads like but the task never produces.

```bash
uv run scripts/build_features.py                       # cache 2 Hz features to ./features
uv run scripts/train_heads.py --fold 0 --out runs/cv0  # one fit, ~85 s on one GPU
uv run scripts/decode.py --runs runs/cv0 ... runs/cv4 --split test --out predictions.json
```

### Test result

Five-model ensemble, beam decode: **sequence_exact 0.8217**, boundary MAE **0.112 s**,
within 1 s 0.992, over 129 test clips.

### Measurement

One split gives a number with no error bar. `scripts/protocol.sh` pools train and validation
(735 clips, 129 episodes), holds out one fifth of the episodes, selects the checkpoint and
the threshold on one episode in eight of the rest, and repeats over 5 folds x 3 seeds.

Held-out sequence_exact: mean **76.8**, standard deviation 6.2. Almost all of that spread
comes from the fold (6.3 between fold means), not from the seed (2.5 within a fold). A change
is worth shipping only if it wins a paired comparison over the same 15 runs.

### What did not work

| config | mean | paired gain | sd of pairs |
|---|---|---|---|
| baseline | 76.8 | — | — |
| time crop 70-100% | 74.0 | -2.8 | 3.9 |
| speed 0.8-1.25x | 78.1 | +1.3 | 2.7 |
| camera dropout | 78.6 | +1.8 | 3.5 |
| all three | 77.8 | +1.0 | 3.1 |

Camera dropout and the speed change each gain about two standard errors, and neither clears
one standard deviation of the paired differences. The fit-to-held-out gap does fall, from 25.1
points to 19.0 with all three, so the augmentations do reduce overfit; they just do not buy
much accuracy.

### Where the accuracy is

Episodes, not clips. `--frac` subsamples whole episodes, so correlated clips do not leak
across the curve.

| fit episodes | held-out sequence_exact |
|---|---|
| 22 | 45.7 |
| 45 | 66.8 |
| 67 | 73.7 |
| 90 | 76.8 |

The curve bends. Near the top, 67 to 90 episodes gives +3.1 points, near +7 points per
doubling. More labelled episodes beat more model work by a wide margin.

Raw run output for every number above is in [`results/`](results/).
