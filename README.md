# Pencil-DEQ

This repository contains the code for the Direct Pencil-DEQ experiment on
the Navier--Stokes \(\nu=0.01\) benchmark with forward budget \(K=16\).
The other datasets, baselines, and post-training diagnostics in the paper are
not included in this archive.

## Setup

The experiments were run with Python 3.10.19 and PyTorch 2.10.0.

```bash
python -m pip install -r requirements.txt
```

## Data

Place the Navier--Stokes \(\nu=0.01\) data in a directory with the following
layout:

```text
DATA_ROOT/
├── grid.npy
├── example_00000.npy
├── ...
└── example_09999.npy
```

`grid.npy` should have shape `(2, H, W)` or `(H, W, 2)`. Each example file
is a NumPy dictionary with

```text
f: (5, 2, H, W)
w: (5, H, W)
```

The code uses frame index 3, subsamples the spatial grid with stride 2, and
uses the fixed splits below:

```text
train:      0:4500
validation: 9500:10000
test:       4501:5001
```

Index 4500 is unused.

## Training

Run one seed with

```bash
python train.py \
  --data-root /path/to/nu_0.01 \
  --seed 0 \
  --device cuda
```

Repeat with `--seed 1` and `--seed 2`. The default configuration uses 500
epochs, batch size 32, learning rate `5e-3`, weight decay `1e-4`, width 32,
12 Fourier modes, 16 Anderson steps, and a three-step phantom gradient with
damping 0.8.

The validation-best checkpoint and test metrics are saved under

```text
outputs/pencil_deq/seed_<seed>/
```

## Evaluation

```bash
python train.py \
  --data-root /path/to/nu_0.01 \
  --seed 0 \
  --device cuda \
  --evaluate \
  --checkpoint outputs/pencil_deq/seed_0/checkpoint_best.pt
```

To summarize the three seed results:

```bash
python summarize_results.py --output-dir outputs/pencil_deq
```

The wall-clock time stored in the evaluation JSON is a basic runtime check;
the timing tables in the paper were measured with a separate synchronized
benchmarking script.
