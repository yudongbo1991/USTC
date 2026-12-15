# USTC

Training-free hyperspectral anomaly detection for **Hyperspectral Anomaly Detection via Uncertainty-Aware Spatial Trend Modeling and Held-Out Score Calibration**.

USTC estimates local background trends, calibrates reconstruction errors with held-out samples, and combines spatial and spectral evidence on a graph. It takes a single hyperspectral cube and returns one anomaly score per pixel. No labels, training, or model weights are required.

## Setup

Use Python 3.10 with CUDA 12.x and an NVIDIA GPU supporting at least 86 KiB of dynamic shared memory per block. The implementation was tested on an RTX 4090.

```bash
python -m pip install -r requirements.txt
```

## Run

Provide a finite numeric array in **height × width × bands** order with at least 64 bands. The detector selects 64 bands automatically. Each pixel needs 768 eligible candidates outside its 7 × 7 guard window after screening. Use a full scene rather than a small crop.

```bash
python model.py scene.npy scores.npy
```

A MATLAB file readable by SciPy with the cube stored under the key `data` also works.

```bash
python model.py scene.mat scores.npy
```

Or call the detector from Python on the default CuPy stream.

```python
import numpy as np
from model import detect

cube = np.load("scene.npy", allow_pickle=False)
scores = detect(cube)
np.save("scores.npy", scores)
```

The output is a **height × width** NumPy array. Larger scores indicate stronger anomalies. The first call compiles the CUDA kernels and may take longer.
