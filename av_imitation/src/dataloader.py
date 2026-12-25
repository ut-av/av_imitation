import os
import json
import random
import numpy as np
import cv2
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader


def _normalize_split_strategy(split_strategy, num_bags):
    if split_strategy == 'auto':
        return 'bag' if num_bags >= 2 else 'temporal'
    return split_strategy


class AVDataset(Dataset):
    def __init__(
        self,
        metadata_file,
        split='train',
        transform=None,
        data=None,
        split_strategy='bag',
        seed=42,
        augment=False,
        cache_images=False,
    ):
        """
        metadata_file: Path to the dataset metadata json file.
        split: 'train', 'val', or 'test'.
        transform: Optional transform to be applied on a sample.
        data: Optional pre-loaded metadata dict (samples, parameters, root_dir, dataset_name).
        split_strategy: 'bag' (default, no cross-session leakage), 'temporal' (chronological
                        with guard gap), 'random' (legacy per-sample split), or 'auto'.
        seed: Deterministic RNG seed for splitting (never mutates global random state).
        augment: Apply physically valid augmentations (horizontal flip + curvature negation,
                 mild brightness/contrast jitter). Only applied when split == 'train'.
        cache_images: If True, cache compressed image bytes in memory to eliminate repeated
                      disk reads across epochs/history windows.
        """
        self.transform = transform
        self.split = split
        self.seed = seed
        self.augment = bool(augment) and (split == 'train')
        self.cache_images = bool(cache_images)
        self._image_bytes_cache = {} if self.cache_images else None

        if data is not None:
            meta = data
            if 'dataset_name' not in meta:
                meta['dataset_name'] = "unknown (shared memory)"
        else:
            with open(metadata_file, 'r') as f:
                meta = json.load(f)

        self.parameters = meta.get('parameters', {})

        if data is None:
            print(
                f"Loaded metadata file {metadata_file} for dataset "
                f"{meta.get('dataset_name', 'unknown')} with parameters {self.parameters}."
            )

        default_root = os.path.dirname(os.path.dirname(os.path.abspath(metadata_file)))
        meta_root_dir = meta.get('root_dir', '')
        if meta_root_dir and os.path.exists(meta_root_dir):
            self.root_dir = meta_root_dir
        else:
            if data is None and meta_root_dir:
                print(f"Warning: Metadata root_dir {meta_root_dir} does not exist. Using inferred root {default_root}")
            self.root_dir = default_root

        raw_samples = meta['samples']
        num_bags = self._count_unique_bags(raw_samples)
        self.split_strategy = _normalize_split_strategy(split_strategy, num_bags)
        # Fall back to temporal if bag split was requested on a single-bag dataset
        if self.split_strategy == 'bag' and num_bags < 2:
            if data is None:
                print(
                    f"Info: Only {num_bags} unique bag in dataset; falling back from "
                    f"'bag' split to 'temporal' split with guard gap to prevent window leakage."
                )
            self.split_strategy = 'temporal'

        self.samples = self._filter_split(raw_samples, split, self.split_strategy, seed)
        self._is_df = isinstance(self.samples, pd.DataFrame)

        if self.cache_images and len(self.samples) > 0:
            self._preload_image_bytes()

    @staticmethod
    def _count_unique_bags(samples):
        if isinstance(samples, pd.DataFrame):
            if 'bag' not in samples.columns:
                return 0
            return int(samples['bag'].nunique())
        bags = {s.get('bag') for s in samples if s.get('bag') is not None}
        return len(bags)

    def _preload_image_bytes(self):
        unique_paths = set()
        if self._is_df:
            for col in ('history_images', 'current_image'):
                if col not in self.samples.columns:
                    continue
                if col == 'current_image':
                    unique_paths.update(self.samples[col].tolist())
                else:
                    for seq in self.samples[col].tolist():
                        unique_paths.update(seq)
        else:
            for s in self.samples:
                unique_paths.add(s['current_image'])
                unique_paths.update(s.get('history_images', []))

        for rel_or_abs in unique_paths:
            full_path = self._fix_path(rel_or_abs)
            if full_path not in self._image_bytes_cache:
                with open(full_path, 'rb') as f:
                    self._image_bytes_cache[full_path] = f.read()

    def _filter_split(self, samples, split, strategy, seed):
        is_dataframe = isinstance(samples, pd.DataFrame)
        n = len(samples)
        if n == 0:
            return samples.iloc[0:0].reset_index(drop=True) if is_dataframe else []

        if strategy == 'bag':
            if is_dataframe:
                bag_col = samples['bag'].tolist()
            else:
                bag_col = [s.get('bag') for s in samples]

            unique_bags = sorted({b for b in bag_col if b is not None})
            if len(unique_bags) >= 2:
                rng = random.Random(seed)
                shuffled_bags = list(unique_bags)
                rng.shuffle(shuffled_bags)

                nb = len(shuffled_bags)
                if nb >= 3:
                    n_val = max(1, int(round(0.16 * nb)))
                    n_test = max(1, int(round(0.04 * nb)))
                    if n_val + n_test >= nb:
                        n_val = 1
                        n_test = 1
                else:
                    # nb == 2
                    n_val = 1
                    n_test = 0
                n_train = nb - n_val - n_test

                if split == 'train':
                    chosen = set(shuffled_bags[:n_train])
                elif split == 'val':
                    chosen = set(shuffled_bags[n_train:n_train + n_val])
                else:
                    chosen = set(shuffled_bags[n_train + n_val:])

                target_indices = [i for i, b in enumerate(bag_col) if b in chosen]
                if is_dataframe:
                    return samples.iloc[target_indices].reset_index(drop=True)
                return [samples[i] for i in target_indices]
            # If bag column missing/single bag, fall through to temporal
            strategy = 'temporal'

        if strategy == 'temporal':
            hist_dur = float(self.parameters.get('history_duration') or 0.0)
            fut_dur = float(self.parameters.get('future_duration') or 0.0)
            guard_sec = max(0.0, hist_dur + fut_dur)

            if is_dataframe:
                timestamps = samples['timestamp'].to_numpy(dtype=float) if 'timestamp' in samples.columns else np.arange(n, dtype=float)
            else:
                timestamps = np.array(
                    [float(s.get('timestamp', i)) for i, s in enumerate(samples)],
                    dtype=float,
                )

            order = np.argsort(timestamps, kind='stable')
            ts_sorted = timestamps[order]

            if n > 2:
                n_val = max(1, int(0.16 * n))
                n_test = max(1, int(0.04 * n))
            elif n == 2:
                n_val = 1
                n_test = 0
            else:
                n_val = 0
                n_test = 0
            n_train = n - n_val - n_test

            if split == 'train':
                raw_idx = order[:n_train]
                if n_val > 0 and guard_sec > 0.0:
                    boundary_t = ts_sorted[n_train]
                    raw_idx = raw_idx[ts_sorted[:n_train] <= boundary_t - guard_sec]
            elif split == 'val':
                raw_idx = order[n_train:n_train + n_val]
                if n_val > 0 and guard_sec > 0.0:
                    left_t = ts_sorted[n_train]
                    keep = ts_sorted[n_train:n_train + n_val] >= left_t + guard_sec * 0.5
                    if n_test > 0:
                        right_t = ts_sorted[n_train + n_val]
                        keep = keep & (ts_sorted[n_train:n_train + n_val] <= right_t - guard_sec * 0.5)
                    filtered_raw = raw_idx[keep]
                    # Keep at least 1 val sample if the recording is very short
                    raw_idx = filtered_raw if len(filtered_raw) > 0 else raw_idx
            else:
                raw_idx = order[n_train + n_val:]
                if n_test > 0 and guard_sec > 0.0:
                    boundary_t = ts_sorted[n_train + n_val]
                    filtered_raw = raw_idx[ts_sorted[n_train + n_val:] >= boundary_t + guard_sec * 0.5]
                    raw_idx = filtered_raw if len(filtered_raw) > 0 else raw_idx

            target_indices = sorted(int(i) for i in raw_idx)
            if is_dataframe:
                return samples.iloc[target_indices].reset_index(drop=True)
            return [samples[i] for i in target_indices]

        # Legacy 'random' per-sample split (deterministic local RNG)
        indices = list(range(n))
        rng = random.Random(seed)
        rng.shuffle(indices)

        if n > 2:
            n_val = max(1, int(0.16 * n))
            n_test = max(1, int(0.04 * n))
        elif n == 2:
            n_val = 1
            n_test = 0
        else:
            n_val = 0
            n_test = 0

        n_train = n - n_val - n_test

        if split == 'train':
            target_indices = indices[:n_train]
        elif split == 'val':
            target_indices = indices[n_train:n_train + n_val]
        else:
            target_indices = indices[n_train + n_val:]

        target_indices = sorted(target_indices)
        if is_dataframe:
            return samples.iloc[target_indices].reset_index(drop=True)
        return [samples[i] for i in target_indices]

    def __len__(self):
        return len(self.samples)

    def _fix_path(self, path):
        """Fix path if it's absolute from another machine."""
        if not os.path.isabs(path):
            return os.path.join(self.root_dir, path)

        if os.path.exists(path):
            return path

        if 'rosbags_processed' in path:
            parts = path.split('rosbags_processed/')
            if len(parts) > 1:
                rel_path = parts[-1]
                if self.root_dir.endswith('rosbags_processed'):
                    return os.path.join(self.root_dir, rel_path)
                return os.path.join(self.root_dir, 'rosbags_processed', rel_path)

        return path

    def _read_image(self, path, channels_conf):
        full_path = self._fix_path(path)
        imread_flag = cv2.IMREAD_GRAYSCALE if channels_conf == 'gray' else cv2.IMREAD_COLOR

        if self._image_bytes_cache is not None and full_path in self._image_bytes_cache:
            buf = np.frombuffer(self._image_bytes_cache[full_path], dtype=np.uint8)
            img = cv2.imdecode(buf, imread_flag)
        else:
            img = cv2.imread(full_path, imread_flag)

        if img is None:
            raise RuntimeError(f"Failed to load image: {full_path}")
        return img

    def __getitem__(self, idx):
        if self._is_df:
            sample_info = self.samples.iloc[idx].to_dict()
        else:
            sample_info = self.samples[idx]

        channels_conf = (self.parameters.get('channels') or 'rgb').lower()
        all_paths = list(sample_info['history_images']) + [sample_info['current_image']]

        # Decide augmentations consistently across the entire temporal window
        do_flip = self.augment and (np.random.random() < 0.5)
        if self.augment and channels_conf in ('rgb', 'gray'):
            alpha = float(np.random.uniform(0.85, 1.15))  # contrast
            beta = float(np.random.uniform(-15.0, 15.0))  # brightness
        else:
            alpha = None
            beta = None

        tensors = []
        for img_path in all_paths:
            img = self._read_image(img_path, channels_conf)

            if channels_conf == 'gray':
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if do_flip:
                    img = cv2.flip(img, 1)
                if alpha is not None:
                    img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0)
                else:
                    img = img.astype(np.float32)
                img_tensor = torch.from_numpy(img).unsqueeze(0) / 255.0
            elif channels_conf == 'hsv':
                # IMPORTANT: ImageProcessor.process() already converted BGR->HSV before saving to disk.
                # Do NOT call cv2.cvtColor(..., COLOR_BGR2HSV) a second time here!
                if img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                if do_flip:
                    img = cv2.flip(img, 1)
                img_tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
            else:  # rgb
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                elif img.ndim == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                if do_flip:
                    img = cv2.flip(img, 1)
                if alpha is not None:
                    img = np.clip(img.astype(np.float32) * alpha + beta, 0.0, 255.0)
                else:
                    img = img.astype(np.float32)
                img_tensor = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1) / 255.0

            tensors.append(img_tensor)

        input_tensor = torch.stack(tensors)  # (T, C, H, W)
        actions = torch.tensor(sample_info['future_actions'], dtype=torch.float32)
        if do_flip and actions.numel() > 0:
            # Horizontal mirror negates curvature (index 0); velocity (index 1) is unchanged.
            actions[:, 0] = -actions[:, 0]

        sample = {
            'image': input_tensor,
            'action': actions,
            'metadata': sample_info,
        }

        if self.transform:
            sample = self.transform(sample)

        return sample


def get_dataloader(
    metadata_file,
    split='train',
    batch_size=32,
    shuffle=True,
    num_workers=4,
    pin_memory=True,
    prefetch_factor=2,
    persistent_workers=True,
    dataset_data=None,
    split_strategy='bag',
    seed=42,
    augment=False,
    cache_images=False,
):
    dataset = AVDataset(
        metadata_file,
        split=split,
        data=dataset_data,
        split_strategy=split_strategy,
        seed=seed,
        augment=augment,
        cache_images=cache_images,
    )
    if num_workers == 0:
        prefetch_factor = None
        persistent_workers = False
    return TorchDataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
    )
