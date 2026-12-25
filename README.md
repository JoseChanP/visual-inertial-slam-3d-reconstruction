# Visual-inertial odometry on KITTI

Estimates a car's path from one camera and a motion sensor. A factor graph combines the two and refines the path as each frame arrives.

**Status:** a personal experiment. It runs slowly and the settings are still being tuned, so there is no accuracy figure yet.

## How it works

| Part | File | What it does |
| --- | --- | --- |
| Data | `src/dataloader.py` | Loads KITTI images, calibration, ground-truth poses and motion-sensor readings. Repairs bad timestamps. |
| Front end | `src/frontend.py` | Finds DISK features and matches them between frames with LightGlue (through Kornia) |
| Back end | `src/backend.py` | Adds motion-sensor preintegration, sensor bias and camera landmarks to a GTSAM factor graph, solved with iSAM2 |

Two helper scripts are included. `check_gravity.py` checks that the sensor axes are converted correctly, and `tune_parameters.py` searches over the noise settings.

## Data

The code expects KITTI odometry sequence 00 and the motion-sensor (OXTS) files from the matching raw drive, `2011_10_03_drive_0027`. Both are on the [KITTI website](https://www.cvlibs.net/datasets/kitti/).

```
data/
├── Images/00/
│   ├── image_2/         left color camera
│   └── calib.txt
├── Poses/00.txt         ground truth
└── oxts/
    ├── data/            0000000000.txt, ...
    └── timestamps.txt
```

## Run it

You need an NVIDIA GPU.

```bash
pip install torch kornia gtsam opencv-python numpy matplotlib
python main.py              # estimates the path and plots it against the ground truth
python tune_parameters.py   # tries several noise settings
```

## Limits

This uses a single camera, and it doesn't detect when the car returns to a place it has been, so drift is never fully corrected.
