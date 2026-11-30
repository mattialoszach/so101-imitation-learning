# SO-101 Imitation Learning

Local ACT and Diffusion Policy baselines for picking up a blue cube and placing it in a fixed bowl.

## Prepare the dataset

Use `uv` with Python 3.12. From this checkout, with GhostPath checked out as a sibling:

```sh
uv sync --locked
HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 uv run --locked python prepare_dataset.py \
  ../ghostpath/data/datasets/pick-and-place-v1 \
  ../ghostpath/data/datasets/pick-and-place-v2 \
  --holdouts 1,7,9 2,6,12
```

The split uses 34 complete episodes for training (17 per export) and 6 for validation (3 per
export). The held-out episodes span different cube placements and angles within the recorded area.
Neither policy trains or computes normalization statistics on them. The exporter checks that the
two recordings share a calibration and action schema. It keeps 0.35 s before the first substantial
command change and 0.5 s after the last substantial movement where available. Both RGB videos are
trimmed on the same 20 Hz indices as state and action, then resized to 320 × 240 without cropping.
The raw exports aren't modified. `data/blue-cube/provenance.json` maps every derived episode to its
source and original frame range.
