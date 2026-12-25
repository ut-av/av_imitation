# Autonomous Vehicle Imitation Learning (`av_imitation`)

Tools for turning ROS 2 driving bags (`.db3` / `.mcap`) into behavior-cloning policies for the UT-AUTOmata 1/10th-scale car on ROS 2 Jazzy.

## Build (via Airfield)

```bash
cd ~/roboracer_ws
scripts/build av_imitation
```

Verify CUDA PyTorch inside the container:

```bash
airfield package cmd av_imitation -- python3 -c "import torch; print(torch.cuda.is_available())"
```

## Workflow

### 1. Annotate Bags & Build Datasets (Webapp)

```bash
cd ~/roboracer_ws
airfield package cmd av_imitation -- ros2 run av_imitation start_webapp
```

Open `http://localhost:5000` (or forward port `5000` over SSH: `ssh -L 5000:localhost:5000 <host>`).
Use the 5 tabs: **1. Bags** (preview, edit L1 cuts, batch process), **2. Dataset** (compile history/future windows), **3. Visualize**, **4. Analysis** (action histograms), and **5. Inference** (ONNX export, validation metrics, trajectory overlay).

### 2. Train a Policy

```bash
airfield package cmd av_imitation -- ros2 run av_imitation train \
  --model cnn --dataset <dataset_name> --epochs 100 --batch-size 32 --augment
```

(`python3 av_imitation/src/main.py ...` also works directly.)

Key flags:
- `--model {cnn,mlp,transformer}`
- `--split-strategy {bag,temporal,random,auto}` (default: `bag`, preventing cross-session temporal leakage)
- `--augment` (horizontal flip with curvature negation + brightness/contrast jitter)
- `--spatial-pool HxW` (default `2x4` for CNN/Transformer; `--legacy-gap` restores legacy `1x1` pooling)
- `--weighted-loss` / `--oversample` (handle straight-vs-turning imbalance)
- `--lr-scheduler {plateau,cosine,none}`, `--weight-decay`, `--grad-clip`, `--seed`
- `--cache-images` / `--no-cache-images` (caches compressed JPEG bytes in RAM when within budget)

Monitor with TensorBoard:

```bash
airfield package cmd av_imitation -- tensorboard \
  --logdir ~/roboracer_ws/data/experiments --port 6006 --bind_all
```

### 3. Export & Verify ONNX

Use Tab 5 (**Convert to ONNX**) in the webapp or run:

```bash
airfield package cmd av_imitation -- ros2 run av_imitation export_onnx \
  --experiment-name <experiment_name>
```

Exports include automatic PyTorch-vs-ONNX numerical parity verification (`max_abs_diff < 1e-4`) and CPU latency benchmarking. Transformers automatically bump ONNX opset to `>= 14`.

### 4. Deploy on the Car

```bash
rsync -avz ~/roboracer_ws/data/experiments/<experiment_name>/ \
  utavXX@utavXX:roboracer_ws/data/experiments/<experiment_name>/
```

On the car (from a plain SSH shell, outside tmux):

```bash
cd ~/roboracer_ws
EXPERIMENT=<experiment_name> airfield project up imitation_inference
```

Or run the node directly:

```bash
ros2 run av_imitation play --experiment-name <experiment_name> --max-velocity 3.0 --max-curvature 2.0
```

## Legacy Scripts

- `av_imitation/scripts/process_bag.py` — legacy CLI bag processor (superseded by the webapp).
- `av_imitation/scripts/inference.py` — legacy ROS 2 Humble node using `AckermannDriveStamped` (superseded by `play`).
