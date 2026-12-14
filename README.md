# Sparse augmentation for LiDAR ship detection

Code for the course project report *Sparse-Target Augmentation for Maritime LiDAR 3D Detection*.
It builds the augmented training set used in the report: copies of dense ships and buoys are moved
farther away on the water surface and resampled on the Ouster OS1-64 beam grid, so that the training
set has more few-point objects. Test frames are never changed.

**Teaser video (about 3 minutes):** [Google Drive](https://drive.google.com/file/d/1xdqRDNeQvOhNkasIdxENsIdggLmqoP0A/view?usp=sharing)

## What is here

```
sparse_aug/
  build_bank.py      step 1: source objects (dense, fully visible) and one water plane per sequence
  signal_floor.py    step 2: return-strength threshold (needed by the loader; unused when SIGNAL_MODEL=false)
  make_dataset.py    step 3: places the copies and writes the augmented dataset
  check_dataset.py   step 4: checks the result against the original dataset
  build_infos.py     step 5: mmdetection3d info files for training
  augment.py         the method: move, resample on the beam grid, placement checks, new box
  common.py          paths, data readers, Ouster beam grid
  ext/               three files copied unchanged from the code that built the base dataset
                     (tight box rule, FOV crop, calibration and box helpers)
  ouster_metadata_1024x10.json   OS1-64 beam table
```

The detectors (CenterPoint, TransFusion-L, VoxelNeXt, FSD) and the scoring scripts are not included.

## Requirements

Python 3.9+, `numpy`, `scipy`, `pandas`, `matplotlib` (`pip install -r requirements.txt`).

## Data

The data is not included. Set `SEEPERSEA_ROOT` to a folder with this layout:

```
$SEEPERSEA_ROOT/
  data_r1/SeePerSea_aligned_r1/          base dataset (label_aligned/, calib/, calib_aligned/, ImageSets/,
                                         frames.csv, mmdet3d/seepersea_aligned_r1_infos_train.pkl)
  dataset_audit/release_labels/
    points/<frame>.bin                   SeePerSea release clouds (x, y, z, signal)
    image/, calib/
    aligned/runs/r1_<sequence>/boxes_aligned.csv      boxes per sequence
    aligned/runs/j14_<sequence>/points_dump/*.npz     neighbouring sweeps
    aligned/splits/fixed_s2_240/{train,test}.txt      train / test split
```

## Run

```bash
export SEEPERSEA_ROOT=/path/to/data/root
cd sparse_aug
python build_bank.py
python signal_floor.py
python make_dataset.py --out $SEEPERSEA_ROOT/data_r1/SeePerSea_aligned_r1_sparse --seed 0 --set SIGNAL_MODEL=false
python check_dataset.py --tree $SEEPERSEA_ROOT/data_r1/SeePerSea_aligned_r1_sparse
python build_infos.py --tree $SEEPERSEA_ROOT/data_r1/SeePerSea_aligned_r1_sparse --tag r1sparse
```

Steps 1 and 2 write `bank.pkl`, `water_planes.csv` and `threshold.json` to `work/` (set `SAUG_OUT` to use
another folder). `--set SIGNAL_MODEL=false` is the setting used in the report (no return-strength model).
The number of copies per range and point-count group is set by `FACTOR` in `make_dataset.py`
(3 / 2 / 2 / 1.3 for 1-5 / 6-10 / 11-20 / 21+ points).

With seed 0 the report's dataset has 1,727 ship copies and 1,835 buoy copies in 1,778 training frames.

## Outputs of `make_dataset.py`

- `points/`, `label_aligned/`: same frames as the base dataset; frames with copies have the copy points
  and one extra label line per copy
- `copies.csv`: one row per copy (source object, range, point count, box)
- `quota.csv`: real count, target and placed copies per sequence, class, range and point-count group
- `settings.json`: all parameters and the seed
