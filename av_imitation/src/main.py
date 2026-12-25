import argparse
import copy
import json
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

try:
    from av_imitation.src.dataloader import get_dataloader, AVDataset
    from av_imitation.src.models import CNN, MLP, Transformer
except ImportError:
    from dataloader import get_dataloader, AVDataset
    from models import CNN, MLP, Transformer

try:
    import ray
    from ray import tune
    HAS_RAY = True
except ImportError:
    ray = None
    tune = None
    HAS_RAY = False


def get_data_dir():
    return '/data' if os.path.exists('/data') else os.path.expanduser('~/roboracer_ws/data')


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_dataset_stats(dataloader):
    """
    Compute per-channel image mean/std and per-component action mean/std over dataloader.
    Uses float64 accumulators with variance clamping and zero-std guards.
    """
    print("Computing dataset statistics...")

    total_pixels = 0
    channel_sum = None
    channel_sq_sum = None

    action_sum = None
    action_sq_sum = None
    total_actions = 0

    for batch in tqdm(dataloader, desc="Computing stats"):
        images = batch['image']  # (B, T, C, H, W)
        actions = batch['action']  # (B, T_out, 2)

        B, T, C, H, W = images.shape

        if channel_sum is None:
            channel_sum = torch.zeros(C, dtype=torch.float64)
            channel_sq_sum = torch.zeros(C, dtype=torch.float64)

        pixels = images.permute(0, 1, 3, 4, 2).reshape(-1, C).double()
        channel_sum += pixels.sum(dim=0)
        channel_sq_sum += (pixels ** 2).sum(dim=0)
        total_pixels += pixels.shape[0]

        if action_sum is None:
            action_sum = torch.zeros(2, dtype=torch.float64)
            action_sq_sum = torch.zeros(2, dtype=torch.float64)

        acts = actions.reshape(-1, 2).double()
        action_sum += acts.sum(dim=0)
        action_sq_sum += (acts ** 2).sum(dim=0)
        total_actions += acts.shape[0]

    if total_pixels == 0 or total_actions == 0:
        raise RuntimeError("Cannot compute dataset statistics from an empty training split.")

    mean = channel_sum / total_pixels
    var = torch.clamp((channel_sq_sum / total_pixels) - (mean ** 2), min=0.0)
    std = torch.sqrt(var)
    if (std < 1e-6).any():
        print(f"Warning: Near-zero image channel std detected ({std.tolist()}); clamping to 1.0 to avoid NaN.")
        std = torch.where(std < 1e-6, torch.ones_like(std), std)

    act_mean = action_sum / total_actions
    act_var = torch.clamp((action_sq_sum / total_actions) - (act_mean ** 2), min=0.0)
    act_std = torch.sqrt(act_var)
    if (act_std < 1e-6).any():
        print(f"Warning: Near-zero action std detected ({act_std.tolist()}); clamping to 1.0 to avoid NaN.")
        act_std = torch.where(act_std < 1e-6, torch.ones_like(act_std), act_std)

    mean_list = mean.float().tolist()
    std_list = std.float().tolist()
    act_mean_list = act_mean.float().tolist()
    act_std_list = act_std.float().tolist()

    print(f"Dataset Stats - Image Mean: {mean_list}, Std: {std_list}")
    print(f"Dataset Stats - Action Mean: {act_mean_list}, Std: {act_std_list}")

    return mean_list, std_list, act_mean_list, act_std_list


def compute_regression_metrics(preds_unscaled, gt_unscaled):
    """
    Compute unnormalized curvature & velocity validation metrics.
    preds_unscaled, gt_unscaled: torch.Tensor or np.ndarray of shape (N, T_out, 2).
    """
    if isinstance(preds_unscaled, torch.Tensor):
        preds_unscaled = preds_unscaled.detach().cpu().numpy()
    if isinstance(gt_unscaled, torch.Tensor):
        gt_unscaled = gt_unscaled.detach().cpu().numpy()

    p = preds_unscaled.reshape(-1, 2)
    g = gt_unscaled.reshape(-1, 2)

    curv_err = p[:, 0] - g[:, 0]
    vel_err = p[:, 1] - g[:, 1]

    curv_mae = float(np.mean(np.abs(curv_err)))
    curv_rmse = float(np.sqrt(np.mean(curv_err ** 2)))
    vel_mae = float(np.mean(np.abs(vel_err)))
    vel_rmse = float(np.sqrt(np.mean(vel_err ** 2)))

    turn_mask = np.abs(g[:, 0]) > 0.1
    if np.any(turn_mask):
        turn_curv_mae = float(np.mean(np.abs(curv_err[turn_mask])))
    else:
        turn_curv_mae = float('nan')

    if np.std(p[:, 0]) > 1e-8 and np.std(g[:, 0]) > 1e-8:
        curv_r = float(np.corrcoef(p[:, 0], g[:, 0])[0, 1])
    else:
        curv_r = 0.0

    return {
        'curv_mae': curv_mae,
        'curv_rmse': curv_rmse,
        'turn_curv_mae': turn_curv_mae,
        'curv_r': curv_r,
        'vel_mae': vel_mae,
        'vel_rmse': vel_rmse,
    }


def _estimate_compressed_cache_bytes(dataset_data, root_dir):
    unique_paths = set()
    samples = dataset_data['samples']
    if isinstance(samples, pd.DataFrame):
        if 'current_image' in samples.columns:
            unique_paths.update(samples['current_image'].tolist())
        if 'history_images' in samples.columns:
            for seq in samples['history_images'].tolist():
                unique_paths.update(seq)
    else:
        for s in samples:
            unique_paths.add(s['current_image'])
            unique_paths.update(s.get('history_images', []))

    sample_paths = list(unique_paths)[:min(32, len(unique_paths))]
    if not sample_paths:
        return 0
    sizes = []
    for p in sample_paths:
        fp = p if os.path.isabs(p) else os.path.join(root_dir, p)
        if os.path.exists(fp):
            sizes.append(os.path.getsize(fp))
    if not sizes:
        return 0
    return int(np.mean(sizes) * len(unique_paths))


def train(args):
    set_seed(args.seed)

    # Setup paths
    data_dir = get_data_dir()
    dataset_dir = os.path.join(data_dir, 'rosbags_processed/datasets')
    metadata_file = os.path.join(dataset_dir, f"{args.dataset}.json")

    if not os.path.exists(metadata_file):
        raise FileNotFoundError(f"Dataset metadata file not found: {metadata_file}")

    # Create experiment directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_suffix = f"_{args.run_name}" if getattr(args, 'run_name', None) else ""
    experiment_name = f"{timestamp}_{args.model}_{args.dataset}{exp_suffix}"
    experiment_dir = os.path.join(data_dir, f"experiments/{experiment_name}")
    models_dir = os.path.join(experiment_dir, "models")
    log_dir = os.path.join(experiment_dir, "tensorboard")

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"Starting experiment: {experiment_name}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset JSON ONCE (avoids parsing 100MB+ files multiple times per run/epoch)
    dataset_data = getattr(args, 'dataset_data', None)
    if dataset_data is None:
        print(f"Loading dataset metadata once from {metadata_file}...")
        t_load = time.perf_counter()
        with open(metadata_file, 'r') as f:
            dataset_data = json.load(f)
        print(f"Loaded {len(dataset_data.get('samples', []))} samples in {time.perf_counter() - t_load:.2f}s.")

    ds_params = dataset_data.get('parameters', {})
    color_space = ds_params.get('channels', 'rgb')
    history_rate = ds_params.get('history_rate')
    future_rate = ds_params.get('future_rate')

    # Check host RAM budget
    try:
        total_ram_gb = (os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')) / (1024 ** 3)
        memory_limit_gb = max(2, min(90, int(total_ram_gb * 0.75)))
    except (AttributeError, ValueError):
        memory_limit_gb = 8
    memory_limit_bytes = memory_limit_gb * 1024 ** 3

    # Decide whether to enable in-memory compressed image caching
    default_root = os.path.dirname(os.path.dirname(os.path.abspath(metadata_file)))
    effective_root = dataset_data.get('root_dir') if os.path.exists(dataset_data.get('root_dir', '')) else default_root
    use_cache_images = bool(args.cache_images)
    if use_cache_images:
        est_cache_bytes = _estimate_compressed_cache_bytes(dataset_data, effective_root)
        print(f"Estimated compressed image cache size: {est_cache_bytes / 1024**2:.1f} MB")
        if est_cache_bytes > memory_limit_bytes * 0.35:
            print("Warning: Compressed image cache exceeds 35% of RAM budget; disabling cache_images.")
            use_cache_images = False

    # Estimate per-sample memory usage using 1 sample
    temp_loader = get_dataloader(
        metadata_file,
        split='train',
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        prefetch_factor=None,
        persistent_workers=False,
        dataset_data=dataset_data,
        split_strategy=args.split_strategy,
        seed=args.seed,
        augment=False,
        cache_images=False,
    )
    if len(temp_loader.dataset) == 0:
        raise RuntimeError(f"Training split is empty for dataset '{args.dataset}' (strategy={args.split_strategy}).")

    effective_split_strategy = temp_loader.dataset.split_strategy
    print(f"Using split strategy: {effective_split_strategy} (requested: {args.split_strategy})")

    print("Estimating memory usage...")
    sample_batch = next(iter(temp_loader))
    img_mem = sample_batch['image'].element_size() * sample_batch['image'].nelement()
    act_mem = sample_batch['action'].element_size() * sample_batch['action'].nelement()
    sample_mem_est = (img_mem + act_mem) * 1.5
    batch_mem_est = sample_mem_est * args.batch_size
    print(f"Estimated memory per sample: {sample_mem_est / 1024**2:.2f} MB")
    print(f"Estimated memory per batch (batch_size={args.batch_size}): {batch_mem_est / 1024**2:.2f} MB")

    prefetch_factor = max(1, args.prefetch_factor)
    max_workers_mem = max(0, int(memory_limit_bytes / max(1.0, prefetch_factor * batch_mem_est)))
    # Cap workers when caching images in RAM so forked processes don't blow memory
    worker_cap = 4 if use_cache_images else args.num_workers
    train_num_workers = min(args.num_workers, max_workers_mem, worker_cap)
    val_num_workers = min(2, train_num_workers)

    print(f"Using Train Workers: {train_num_workers}, Val Workers: {val_num_workers}, cache_images={use_cache_images}")

    train_dl_kwargs = {
        'num_workers': train_num_workers,
        'pin_memory': args.pin_memory and (device.type == 'cuda'),
        'prefetch_factor': prefetch_factor if train_num_workers > 0 else None,
        'persistent_workers': args.persistent_workers if train_num_workers > 0 else False,
    }
    val_dl_kwargs = {
        'num_workers': val_num_workers,
        'pin_memory': args.pin_memory and (device.type == 'cuda'),
        'prefetch_factor': prefetch_factor if val_num_workers > 0 else None,
        'persistent_workers': args.persistent_workers if val_num_workers > 0 else False,
    }

    if train_num_workers == 0:
        print("Warning: num_workers set to 0. Data loading will run on the main process.")

    # Build train & val datasets
    train_ds = AVDataset(
        metadata_file,
        split='train',
        data=dataset_data,
        split_strategy=effective_split_strategy,
        seed=args.seed,
        augment=args.augment,
        cache_images=use_cache_images,
    )
    val_ds = AVDataset(
        metadata_file,
        split='val',
        data=dataset_data,
        split_strategy=effective_split_strategy,
        seed=args.seed,
        augment=False,
        cache_images=use_cache_images,
    )

    if len(train_ds) == 0:
        raise RuntimeError("Training dataset is empty after splitting.")
    print(f"Split sizes -> train: {len(train_ds)}, val: {len(val_ds)} (augment={args.augment})")

    if args.oversample:
        print("Oversampling enabled. Calculating weights...")
        if isinstance(train_ds.samples, pd.DataFrame):
            curvatures = train_ds.samples['future_actions'].apply(
                lambda act: float(act[0][0]) if len(act) > 0 else 0.0
            ).to_numpy(dtype=np.float64)
        else:
            curvatures = np.array(
                [float(s['future_actions'][0][0]) if len(s.get('future_actions', [])) > 0 else 0.0 for s in train_ds.samples],
                dtype=np.float64,
            )

        c_min = float(np.min(curvatures))
        c_max = float(np.max(curvatures))
        pad = max(0.05, 0.05 * (c_max - c_min))
        bins = np.linspace(c_min - pad, c_max + pad, 100)
        hist, bin_edges = np.histogram(curvatures, bins=bins, density=False)
        hist = hist.astype(np.float64)
        hist[hist == 0] = 1.0

        bin_indices = np.clip(np.digitize(curvatures, bin_edges) - 1, 0, len(hist) - 1)
        current_probs = hist[bin_indices] / len(curvatures)

        # Respect explicit --target-curvature-std if provided; auto-estimate only when None
        if args.target_curvature_std is None:
            epsilon = 0.05
            non_zero_curvatures = curvatures[np.abs(curvatures) > epsilon]
            if len(non_zero_curvatures) > 0:
                calculated_std = float(np.std(non_zero_curvatures))
                print(f"Auto-estimated target curvature std (|c| > {epsilon}): {calculated_std:.4f}")
                target_std = max(calculated_std, 0.05)
            else:
                print("Warning: No non-zero curvatures found. Falling back to target_std=1.0.")
                target_std = 1.0
            args.target_curvature_std = target_std
        else:
            target_std = max(float(args.target_curvature_std), 1e-3)
            print(f"Using user-specified target curvature std: {target_std:.4f}")

        target_probs = np.exp(-0.5 * (curvatures / target_std) ** 2) / (target_std * np.sqrt(2.0 * np.pi))
        raw_weights = target_probs / current_probs
        median_w = float(np.median(raw_weights))
        if median_w > 0:
            raw_weights = np.clip(raw_weights, 0.0, 20.0 * median_w)
        sample_weights = torch.DoubleTensor(raw_weights)

        train_sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights, num_samples=len(train_ds), replacement=True
        )
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=False, sampler=train_sampler, **train_dl_kwargs
        )
        print(f"Oversampling initialized. Target Std: {target_std:.4f}, weight ratio max/median: {float(raw_weights.max() / max(median_w, 1e-12)):.2f}x")
    else:
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, **train_dl_kwargs
        )

    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, **val_dl_kwargs
    )

    input_shape = list(sample_batch['image'].shape)
    input_shape[0] = args.batch_size
    input_shape = torch.Size(input_shape)
    action_shape = sample_batch['action'].shape

    print(f"Input Shape (simulated): {input_shape}")
    print(f"Action Shape (from sample): {action_shape}")

    if len(input_shape) != 5:
        raise ValueError(f"Expected 5D input (B, T, C, H, W), got {input_shape}")

    _, T, C, H, W = input_shape
    output_steps = action_shape[1]
    input_channels = C

    print(f"Num Frames (T): {T}, Channels per Frame (C): {C}, Output Steps: {output_steps}")

    # Parse spatial pool setting
    spatial_pool = (1, 1) if args.legacy_gap else tuple(int(x) for x in args.spatial_pool.split('x'))
    if len(spatial_pool) != 2 or spatial_pool[0] < 1 or spatial_pool[1] < 1:
        raise ValueError(f"Invalid --spatial-pool '{args.spatial_pool}', expected e.g. '2x4' or '1x1'")

    if args.model == 'cnn':
        model = CNN(T * C, output_steps, dropout=args.dropout, spatial_pool=spatial_pool)
    elif args.model == 'mlp':
        model = MLP(T * C, output_steps, dropout=args.dropout)
        spatial_pool = None
    elif args.model == 'transformer':
        model = Transformer(C, output_steps, dropout=args.dropout, spatial_pool=spatial_pool)
    else:
        raise ValueError(f"Unknown model type: {args.model}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {args.model} ({n_params:,} trainable params, spatial_pool={spatial_pool})")
    model = model.to(device)

    # Compute/load dataset statistics with cache invalidation metadata
    stats_cache_path = metadata_file.replace('.json', f'_{effective_split_strategy}_stats.json')
    ds_stat = os.stat(metadata_file)
    cache_valid = False
    if os.path.exists(stats_cache_path):
        try:
            with open(stats_cache_path, 'r') as f:
                stats_cache = json.load(f)
            if (
                stats_cache.get('dataset_mtime') == ds_stat.st_mtime
                and stats_cache.get('dataset_size') == ds_stat.st_size
                and stats_cache.get('split_strategy') == effective_split_strategy
                and stats_cache.get('channels') == color_space
                and stats_cache.get('seed') == args.seed
            ):
                mean_stats = stats_cache['mean']
                std_stats = stats_cache['std']
                act_mean_stats = stats_cache['action_mean']
                act_std_stats = stats_cache['action_std']
                cache_valid = True
                print(f"Loaded dataset statistics from cache: {stats_cache_path}")
        except Exception as e:
            print(f"Warning: Ignoring corrupt stats cache {stats_cache_path}: {e}")

    if not cache_valid:
        # Compute stats over the un-oversampled, un-augmented training split
        stats_ds = (
            AVDataset(
                metadata_file,
                split='train',
                data=dataset_data,
                split_strategy=effective_split_strategy,
                seed=args.seed,
                augment=False,
                cache_images=use_cache_images,
            )
            if (args.oversample or args.augment)
            else train_ds
        )
        stats_loader = torch.utils.data.DataLoader(
            stats_ds, batch_size=args.batch_size, shuffle=False, **val_dl_kwargs
        )
        mean_stats, std_stats, act_mean_stats, act_std_stats = compute_dataset_stats(stats_loader)
        print(f"Caching dataset statistics to: {stats_cache_path}")
        stats_cache = {
            'mean': mean_stats,
            'std': std_stats,
            'action_mean': act_mean_stats,
            'action_std': act_std_stats,
            'dataset_mtime': ds_stat.st_mtime,
            'dataset_size': ds_stat.st_size,
            'split_strategy': effective_split_strategy,
            'channels': color_space,
            'seed': args.seed,
        }
        with open(stats_cache_path, 'w') as f:
            json.dump(stats_cache, f, indent=2)

    mean_tensor = torch.tensor(mean_stats, dtype=torch.float32, device=device).view(1, 1, -1, 1, 1)
    std_tensor = torch.tensor(std_stats, dtype=torch.float32, device=device).view(1, 1, -1, 1, 1)
    act_mean_tensor = torch.tensor(act_mean_stats, dtype=torch.float32, device=device).view(1, 1, 2)
    act_std_tensor = torch.tensor(act_std_stats, dtype=torch.float32, device=device).view(1, 1, 2)

    print(f"Normalization enabled. Image Mean: {mean_stats}, Std: {std_stats}")
    print(f"Action Normalization enabled. Mean: {act_mean_stats}, Std: {act_std_stats}")

    # Optimizer, scheduler, and loss
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.lr_scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=max(2, args.early_stopping_epochs // 3)
        )
    elif args.lr_scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    criterion = nn.MSELoss()
    writer = SummaryWriter(log_dir=log_dir)

    best_val_loss = float('inf')
    best_metrics = {}
    patience_counter = 0

    for epoch in range(args.epochs):
        t_epoch = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        train_samples = 0

        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{args.epochs}')
        for batch in pbar:
            images = batch['image'].to(device, non_blocking=True)
            actions = batch['action'].to(device, non_blocking=True)
            bsz = images.size(0)

            images = (images - mean_tensor) / std_tensor
            actions_norm = (actions - act_mean_tensor) / act_std_tensor

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)

            if args.weighted_loss:
                curvature = actions_norm[:, :, 0]
                weights = 1.0 + args.weighted_loss_alpha * torch.abs(curvature)
                loss_raw = F.mse_loss(outputs, actions_norm, reduction='none')
                loss = (loss_raw * weights.unsqueeze(-1)).mean()
            else:
                loss = criterion(outputs, actions_norm)

            loss.backward()
            if args.grad_clip and args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            train_loss_sum += loss.item() * bsz
            train_samples += bsz
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = train_loss_sum / max(1, train_samples)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_samples = 0
        all_val_preds = []
        all_val_gt = []

        if len(val_loader) > 0:
            with torch.no_grad():
                for batch in val_loader:
                    images = batch['image'].to(device, non_blocking=True)
                    actions = batch['action'].to(device, non_blocking=True)
                    bsz = images.size(0)

                    images = (images - mean_tensor) / std_tensor
                    actions_norm = (actions - act_mean_tensor) / act_std_tensor

                    outputs = model(images)
                    loss = criterion(outputs, actions_norm)
                    val_loss_sum += loss.item() * bsz
                    val_samples += bsz

                    preds_unscaled = outputs * act_std_tensor + act_mean_tensor
                    all_val_preds.append(preds_unscaled.cpu().numpy())
                    all_val_gt.append(actions.cpu().numpy())

            avg_val_loss = val_loss_sum / max(1, val_samples)
            val_metrics = compute_regression_metrics(
                np.concatenate(all_val_preds, axis=0),
                np.concatenate(all_val_gt, axis=0),
            )
        else:
            print("Warning: val_loader is empty; using train loss for early stopping.")
            avg_val_loss = avg_train_loss
            val_metrics = {}

        if scheduler is not None:
            if args.lr_scheduler == 'plateau':
                scheduler.step(avg_val_loss)
            else:
                scheduler.step()

        current_lr = optimizer.param_groups[0]['lr']
        epoch_sec = time.perf_counter() - t_epoch

        metric_str = ""
        if val_metrics:
            metric_str = (
                f" | Curv MAE: {val_metrics['curv_mae']:.4f} (turn: {val_metrics['turn_curv_mae']:.4f}, r={val_metrics['curv_r']:.3f})"
                f" | Vel MAE: {val_metrics['vel_mae']:.4f}"
            )
        print(
            f"Epoch [{epoch+1}/{args.epochs}] Train Loss: {avg_train_loss:.4f} Val Loss: {avg_val_loss:.4f}"
            f"{metric_str} | LR: {current_lr:.2e} | {epoch_sec:.2f}s"
        )

        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/val', avg_val_loss, epoch)
        writer.add_scalar('LR', current_lr, epoch)
        if val_metrics:
            writer.add_scalar('Val/curv_mae', val_metrics['curv_mae'], epoch)
            writer.add_scalar('Val/curv_rmse', val_metrics['curv_rmse'], epoch)
            if not np.isnan(val_metrics['turn_curv_mae']):
                writer.add_scalar('Val/turn_curv_mae', val_metrics['turn_curv_mae'], epoch)
            writer.add_scalar('Val/curv_r', val_metrics['curv_r'], epoch)
            writer.add_scalar('Val/vel_mae', val_metrics['vel_mae'], epoch)
            writer.add_scalar('Val/vel_rmse', val_metrics['vel_rmse'], epoch)

        if HAS_RAY and ray.is_initialized():
            try:
                tune.report({"loss": avg_val_loss})
            except RuntimeError:
                pass

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_metrics = val_metrics
            patience_counter = 0

            model_path = os.path.join(models_dir, "best_model.pth")
            torch.save(model.state_dict(), model_path)
            print(f"Saved best model to {model_path}")

            training_meta = {
                'model_type': args.model,
                'dataset': args.dataset,
                'input_channels': input_channels,
                'mean': mean_stats,
                'std': std_stats,
                'action_mean': act_mean_stats,
                'action_std': act_std_stats,
                'input_height': H,
                'input_width': W,
                'history_frames': T,
                'future_frames': output_steps,
                'color_space': color_space,
                'history_rate': history_rate,
                'future_rate': future_rate,
                'dropout': args.dropout,
                'weight_decay': args.weight_decay,
                'grad_clip': args.grad_clip,
                'lr': args.lr,
                'lr_scheduler': args.lr_scheduler,
                'augment': args.augment,
                'seed': args.seed,
                'split_strategy': effective_split_strategy,
                'spatial_pool': list(spatial_pool) if spatial_pool is not None else None,
                'weighted_loss': args.weighted_loss,
                'weighted_loss_alpha': args.weighted_loss_alpha,
                'oversample': args.oversample,
                'target_curvature_std': args.target_curvature_std,
                'best_val_loss': best_val_loss,
                'best_val_metrics': best_metrics,
                'epoch': epoch + 1,
            }
            meta_path = os.path.join(models_dir, "training_metadata.json")
            with open(meta_path, 'w') as f:
                json.dump(training_meta, f, indent=2)
            print(f"Saved training metadata to {meta_path}")
        else:
            patience_counter += 1

        if patience_counter >= args.early_stopping_epochs:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break

    writer.close()
    print(f"Training finished. Experiment: {experiment_name} | Best Val Loss: {best_val_loss:.4f} | Metrics: {best_metrics}")
    return experiment_name, best_val_loss, best_metrics


def train_wrapper(config, base_args, dataset_data=None, cpu_resources=None):
    args = copy.deepcopy(base_args)
    if dataset_data is not None:
        args.dataset_data = dataset_data

    for k, v in config.items():
        k_normalized = k.replace('-', '_')
        if hasattr(args, k_normalized):
            setattr(args, k_normalized, v)
        else:
            print(f"Warning: Config key {k} ({k_normalized}) is not a valid argument.")

    if cpu_resources is not None:
        adjusted_workers = int(max(0, cpu_resources - 1))
        if args.num_workers > adjusted_workers:
            print(f"Ray Tune: Adjusting num_workers from {args.num_workers} to {adjusted_workers}.")
            args.num_workers = adjusted_workers

    train(args)


def main():
    parser = argparse.ArgumentParser(description='Train Car Action Prediction Model')

    parser.add_argument('--model', type=str, required=True, choices=['cnn', 'mlp', 'transformer'], help='Model architecture to use')
    parser.add_argument('--dataset', type=str, required=True, help='Dataset name (without .json extension)')
    parser.add_argument('--run-name', type=str, default=None, help='Optional suffix for the experiment directory name')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4, help='Initial learning rate')
    parser.add_argument('--weight-decay', type=float, default=1e-4, help='AdamW weight decay')
    parser.add_argument('--grad-clip', type=float, default=1.0, help='Gradient norm clipping (0 disables)')
    parser.add_argument('--lr-scheduler', type=str, default='plateau', choices=['plateau', 'cosine', 'none'], help='Learning rate scheduler')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--epochs', type=int, default=100, help='Maximum number of epochs')
    parser.add_argument('--early-stopping-epochs', type=int, default=10, help='Epochs without improvement before early stopping')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for splitting and training')

    # Splitting & Augmentation
    parser.add_argument('--split-strategy', type=str, default='bag', choices=['bag', 'temporal', 'random', 'auto'],
                        help="Train/val/test split strategy ('bag' prevents cross-session leakage)")
    parser.add_argument('--augment', action='store_true', help='Enable horizontal flip (with curvature negation) and brightness/contrast jitter')
    parser.add_argument('--spatial-pool', type=str, default='2x4', help='Spatial pooling grid HxW for CNN/Transformer (default: 2x4)')
    parser.add_argument('--legacy-gap', action='store_true', help='Use legacy 1x1 global average pooling for CNN/Transformer')

    # Data Loading Optimizations
    parser.add_argument('--num-workers', type=int, default=min(os.cpu_count() or 4, 8), help='Number of data loading workers')
    parser.add_argument('--pin-memory', action='store_true', help='Pin memory for faster host-to-device transfer')
    parser.add_argument('--no-pin-memory', dest='pin_memory', action='store_false')
    parser.set_defaults(pin_memory=True)
    parser.add_argument('--prefetch-factor', type=int, default=2, help='Batches loaded in advance per worker')
    parser.add_argument('--persistent-workers', action='store_true', help='Keep workers alive between epochs')
    parser.add_argument('--no-persistent-workers', dest='persistent_workers', action='store_false')
    parser.set_defaults(persistent_workers=True)
    parser.add_argument('--cache-images', action='store_true', help='Cache compressed JPEG bytes in RAM')
    parser.add_argument('--no-cache-images', dest='cache_images', action='store_false')
    parser.set_defaults(cache_images=True)

    # Imbalance Handling
    parser.add_argument('--weighted-loss', action='store_true', help='Apply curvature-based weighting to loss')
    parser.add_argument('--weighted-loss-alpha', type=float, default=2.0, help='Weight = 1 + alpha * |normalized_curvature|')
    parser.add_argument('--oversample', action='store_true', help='Oversample high-curvature data')
    parser.add_argument('--target-curvature-std', type=float, default=None,
                        help='Target std for curvature distribution when oversampling (default: auto-estimate from |c|>0.05)')

    # Ray Tune
    parser.add_argument('--ray-grid-search', type=str, help='JSON string specifying hyperparameter grid search')
    parser.add_argument('--ray-resources', type=str, default='{"cpu": 2, "gpu": 1.0}', help='JSON string specifying resources per trial')

    args = parser.parse_args()

    if args.ray_grid_search:
        if not HAS_RAY:
            raise RuntimeError("Ray is not installed; install `ray[tune]` to use --ray-grid-search.")
        print(f"Starting Ray Grid Search with params: {args.ray_grid_search}")
        search_params = json.loads(args.ray_grid_search)
        resources_per_trial = json.loads(args.ray_resources)

        ray.init(ignore_reinit_error=True)

        dataset_dir = os.path.join(get_data_dir(), 'rosbags_processed/datasets')
        metadata_file = os.path.join(dataset_dir, f"{args.dataset}.json")
        if not os.path.exists(metadata_file):
            raise FileNotFoundError(f"Dataset metadata file not found: {metadata_file}")

        with open(metadata_file, 'r') as f:
            dataset_dict = json.load(f)
        dataset_dict['samples'] = pd.DataFrame(dataset_dict['samples'])

        param_space = {}
        for key, values in search_params.items():
            if not isinstance(values, list):
                raise ValueError(f"Value for {key} must be a list.")
            param_space[key] = tune.grid_search(values)

        cpu_per_trial = resources_per_trial.get("cpu", 0) + resources_per_trial.get("CPU", 0)
        trainable = tune.with_resources(
            tune.with_parameters(train_wrapper, base_args=args, dataset_data=dataset_dict, cpu_resources=cpu_per_trial),
            resources=resources_per_trial,
        )
        tuner = tune.Tuner(
            trainable,
            param_space=param_space,
            run_config=tune.RunConfig(
                name=f"tune_{args.dataset}_{int(time.time())}",
                storage_path=os.path.join(get_data_dir(), 'ray_results'),
            ),
            tune_config=tune.TuneConfig(metric="loss", mode="min"),
        )
        results = tuner.fit()
        best_result = results.get_best_result(metric="loss", mode="min")
        print(f"Best Result: {best_result.config}")
        print(f"Best Loss: {best_result.metrics.get('loss')}")
    else:
        train(args)


if __name__ == '__main__':
    main()
