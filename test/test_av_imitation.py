import json
import os
import sys
import tempfile

import cv2
import numpy as np
import pytest
import torch

from av_imitation.src.dataloader import AVDataset, get_dataloader
from av_imitation.src.image_processor import ImageProcessor
from av_imitation.src.main import compute_dataset_stats, compute_regression_metrics
from av_imitation.src.models import CNN, CNNOnnx, MLP, MLPOnnx, Transformer, TransformerOnnx
from av_imitation.src.vesc_utils import calculate_curvature, calculate_steering
from av_imitation.scripts.export_onnx import export_to_onnx


def _make_synthetic_dataset(tmpdir, num_bags=4, samples_per_bag=10, channels='gray', constant_actions=False):
    proc_dir = os.path.join(tmpdir, 'rosbags_processed')
    ds_dir = os.path.join(proc_dir, 'datasets')
    os.makedirs(ds_dir, exist_ok=True)
    samples = []
    for b in range(num_bags):
        bag_name = f'bag_{b}'
        img_dir = os.path.join(proc_dir, channels, bag_name, 'images')
        os.makedirs(img_dir, exist_ok=True)
        paths = []
        for i in range(samples_per_bag + 2):
            t = i * 0.2
            p = os.path.join(img_dir, f'{t:.6f}.jpg')
            if channels == 'gray':
                img = np.full((240, 320), (i * 20 + b * 10) % 256, dtype=np.uint8)
                # Make left half brighter than right half so flip test is deterministic
                img[:, :160] = 220
                img[:, 160:] = 40
            elif channels == 'hsv':
                bgr = np.zeros((240, 320, 3), dtype=np.uint8)
                bgr[:, :] = [200, 100, 50]
                img = ImageProcessor().process(bgr, {'channels': 'hsv'})
            else:
                img = np.zeros((240, 320, 3), dtype=np.uint8)
                img[:, :160] = [200, 100, 50]
                img[:, 160:] = [20, 30, 40]
            cv2.imwrite(p, img, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
            paths.append(os.path.relpath(p, proc_dir))

        for i in range(samples_per_bag):
            curv = 0.0 if constant_actions else (0.5 if i % 2 == 0 else -0.3)
            vel = 1.0 if constant_actions else 1.2
            samples.append({
                'bag': bag_name,
                'timestamp': float(i * 0.2),
                'current_image': paths[i + 1],
                'history_images': [paths[i]],
                'future_actions': [[curv, vel], [curv, vel]],
                'future_images': [paths[i + 2]],
            })

    meta_path = os.path.join(ds_dir, 'synth.json')
    meta = {
        'root_dir': proc_dir,
        'dataset_name': 'synth',
        'source_bags': [f'bag_{b}' for b in range(num_bags)],
        'parameters': {
            'history_rate': 5.0,
            'history_duration': 0.2,
            'future_rate': 5.0,
            'future_duration': 0.4,
            'channels': channels,
        },
        'samples': samples,
    }
    with open(meta_path, 'w') as f:
        json.dump(meta, f)
    return meta_path


def test_bag_split_has_zero_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        meta_path = _make_synthetic_dataset(tmp, num_bags=5, samples_per_bag=6)
        ds_train = AVDataset(meta_path, split='train', split_strategy='bag', seed=42)
        ds_val = AVDataset(meta_path, split='val', split_strategy='bag', seed=42)
        ds_test = AVDataset(meta_path, split='test', split_strategy='bag', seed=42)

        train_bags = {s['bag'] for s in ds_train.samples}
        val_bags = {s['bag'] for s in ds_val.samples}
        test_bags = {s['bag'] for s in ds_test.samples}

        assert len(train_bags) > 0 and len(val_bags) > 0 and len(test_bags) > 0
        assert train_bags.isdisjoint(val_bags)
        assert train_bags.isdisjoint(test_bags)
        assert val_bags.isdisjoint(test_bags)


def test_temporal_split_respects_guard_gap():
    with tempfile.TemporaryDirectory() as tmp:
        meta_path = _make_synthetic_dataset(tmp, num_bags=1, samples_per_bag=40)
        ds_train = AVDataset(meta_path, split='train', split_strategy='bag', seed=42)
        ds_val = AVDataset(meta_path, split='val', split_strategy='bag', seed=42)

        assert ds_train.split_strategy == 'temporal'
        max_train_t = max(s['timestamp'] for s in ds_train.samples)
        min_val_t = min(s['timestamp'] for s in ds_val.samples)
        assert min_val_t > max_train_t


def test_hsv_no_double_conversion():
    with tempfile.TemporaryDirectory() as tmp:
        meta_path = _make_synthetic_dataset(tmp, num_bags=2, samples_per_bag=3, channels='hsv')
        ds = AVDataset(meta_path, split='train', split_strategy='bag')
        sample = ds[0]
        # Compare against disk image read directly (already HSV)
        full_path = ds._fix_path(sample['metadata']['current_image'])
        disk_hsv = cv2.imread(full_path, cv2.IMREAD_COLOR).astype(np.float32) / 255.0
        loaded = sample['image'][-1].permute(1, 2, 0).numpy()
        assert np.max(np.abs(disk_hsv - loaded)) < 1e-5


def test_horizontal_flip_negates_curvature():
    with tempfile.TemporaryDirectory() as tmp:
        meta_path = _make_synthetic_dataset(tmp, num_bags=2, samples_per_bag=4, channels='gray')
        ds_clean = AVDataset(meta_path, split='train', split_strategy='bag', augment=False)
        ds_aug = AVDataset(meta_path, split='train', split_strategy='bag', augment=True)

        flipped_seen = False
        unflipped_seen = False
        orig_curv = ds_clean[0]['action'][0, 0].item()
        orig_left_mean = ds_clean[0]['image'][-1, 0, :, :160].mean().item()
        orig_right_mean = ds_clean[0]['image'][-1, 0, :, 160:].mean().item()
        assert orig_left_mean > orig_right_mean

        for _ in range(40):
            s = ds_aug[0]
            lm = s['image'][-1, 0, :, :160].mean().item()
            rm = s['image'][-1, 0, :, 160:].mean().item()
            curv = s['action'][0, 0].item()
            if lm < rm:
                flipped_seen = True
                assert abs(curv + orig_curv) < 1e-5
            else:
                unflipped_seen = True
                assert abs(curv - orig_curv) < 1e-5
            if flipped_seen and unflipped_seen:
                break
        assert flipped_seen and unflipped_seen


def test_compute_stats_zero_std_guard():
    with tempfile.TemporaryDirectory() as tmp:
        meta_path = _make_synthetic_dataset(tmp, num_bags=3, samples_per_bag=4, channels='gray', constant_actions=True)
        loader = get_dataloader(meta_path, split='train', batch_size=4, shuffle=False, num_workers=0, split_strategy='bag')
        mean, std, act_mean, act_std = compute_dataset_stats(loader)
        assert all(np.isfinite(x) for x in mean + std + act_mean + act_std)
        assert all(x >= 1e-6 for x in std + act_std)


@pytest.mark.parametrize("model_cls,onnx_cls,is_5d,pool", [
    (CNN, CNNOnnx, False, (2, 4)),
    (CNN, CNNOnnx, False, (1, 1)),
    (MLP, MLPOnnx, False, None),
    (Transformer, TransformerOnnx, True, (2, 4)),
    (Transformer, TransformerOnnx, True, (1, 1)),
])
def test_model_onnx_parity_and_export(model_cls, onnx_cls, is_5d, pool):
    torch.manual_seed(0)
    T, C, H, W, F_steps = 4, 1, 240, 320, 3
    if model_cls is MLP:
        model = model_cls(T * C, F_steps, dropout=0.1).eval()
        x = torch.randn(1, T * C, H, W)
        onnx_wrapper = onnx_cls.from_mlp(model).eval()
        model_type = 'mlp'
    elif model_cls is CNN:
        model = model_cls(T * C, F_steps, dropout=0.1, spatial_pool=pool).eval()
        x = torch.randn(1, T * C, H, W)
        onnx_wrapper = onnx_cls.from_cnn(model).eval()
        model_type = 'cnn'
    else:
        model = model_cls(C, F_steps, dropout=0.1, spatial_pool=pool).eval()
        x = torch.randn(1, T, C, H, W)
        onnx_wrapper = onnx_cls.from_transformer(model).eval()
        model_type = 'transformer'

    with torch.no_grad():
        diff = (model(x) - onnx_wrapper(x)).abs().max().item()
    assert diff < 1e-5, f"{model_type} wrapper mismatch: {diff}"

    with tempfile.TemporaryDirectory() as tmp:
        wpath = os.path.join(tmp, 'best_model.pth')
        opath = os.path.join(tmp, 'best_model.onnx')
        torch.save(model.state_dict(), wpath)
        meta_path = os.path.join(tmp, 'training_metadata.json')
        with open(meta_path, 'w') as f:
            json.dump({
                'model_type': model_type,
                'input_channels': C,
                'input_height': H,
                'input_width': W,
                'history_frames': T,
                'future_frames': F_steps,
                'history_rate': 5.0,
                'future_rate': 5.0,
                'color_space': 'gray',
                'dropout': 0.1,
                'spatial_pool': list(pool) if pool is not None else None,
            }, f)
        # Verify direct export helper with metadata
        import av_imitation.scripts.export_onnx as eo
        orig_dir = eo.get_data_dir
        try:
            os.makedirs(os.path.join(tmp, 'experiments', 'exp1', 'models'), exist_ok=True)
            exp_w = os.path.join(tmp, 'experiments', 'exp1', 'models', 'best_model.pth')
            exp_m = os.path.join(tmp, 'experiments', 'exp1', 'models', 'training_metadata.json')
            torch.save(model.state_dict(), exp_w)
            with open(meta_path) as src, open(exp_m, 'w') as dst:
                dst.write(src.read())
            eo.get_data_dir = lambda: tmp
            out = export_to_onnx(experiment_name='exp1', verify_parity=True, parity_atol=1e-4)
            assert os.path.exists(out)
            with open(os.path.splitext(out)[0] + '_onnx_metadata.json') as f:
                om = json.load(f)
            assert om['parity_max_abs_diff'] < 1e-4
            if model_type == 'transformer':
                assert om['opset_version'] >= 14
        finally:
            eo.get_data_dir = orig_dir


def test_vesc_utils_steering_and_curvature():
    cfg = {'steering_curve_xm': 0.8, 'steering_curve_ym': 0.1, 'max_steering_angle': 0.425, 'wheelbase': 0.324}
    assert abs(calculate_steering(0.0, cfg)) < 1e-5
    assert calculate_steering(1.0, cfg) == pytest.approx(0.425, abs=1e-4)
    assert calculate_steering(-1.0, cfg) == pytest.approx(-0.425, abs=1e-4)
    assert calculate_curvature(0.0, cfg) == 0.0
    assert calculate_curvature(0.2, cfg) > 0
    assert calculate_curvature(-0.2, cfg) < 0


def test_regression_metrics():
    gt = np.array([[[0.0, 1.0], [0.5, 1.5]], [[-0.4, 0.8], [0.2, 1.0]]], dtype=np.float32)
    pred = gt.copy()
    m = compute_regression_metrics(pred, gt)
    assert m['curv_mae'] == pytest.approx(0.0)
    assert m['vel_mae'] == pytest.approx(0.0)
    assert m['curv_r'] == pytest.approx(1.0)


def test_webapp_helpers_and_security():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'av_imitation', 'webapp'))
    import app as wapp

    # Path traversal checks
    assert not wapp._is_safe_name('../etc/passwd')
    assert not wapp._is_safe_name('a/b')
    assert wapp._safe_join(wapp.BAG_DIR, '../secret') is None

    # Dual-topic selection prefers compressed
    chosen, cnt = wapp._select_image_topic_from_list([
        ('/camera_0/image_raw', 100),
        ('/camera_0/image_raw/compressed', 100),
    ])
    assert chosen == '/camera_0/image_raw/compressed' and cnt == 100

    # _find_nearest_idx matches brute-force argmin
    arr = np.sort(np.random.RandomState(0).uniform(0, 100, 500))
    for q in [-1.0, 0.0, 12.3, 50.0, 99.9, 105.0]:
        assert wapp._find_nearest_idx(arr, q) == int(np.abs(arr - q).argmin())

    # _interval_hits_cut
    cuts = [{'start': 2.0, 'end': 4.0}]
    assert wapp._interval_hits_cut(1.0, 2.5, cuts)
    assert wapp._interval_hits_cut(1.0, 5.0, cuts)
    assert not wapp._interval_hits_cut(0.0, 1.9, cuts)
    assert not wapp._interval_hits_cut(4.1, 6.0, cuts)

    # Missing telemetry in generate_dataset_thread no longer raises UnboundLocalError
    jid = 'pytest_missing_tel'
    wapp.generation_jobs[jid] = {'status': 'running', 'progress': 0, 'current': 0, 'total': 1}
    wapp.generate_dataset_thread(jid, [{'bag_name': 'no_such_bag', 'path': '/tmp/no_such_bag'}], 'tmp_no_bag', 5.0, 1.0, 5.0, 1.0, {})
    assert wapp.generation_jobs[jid]['status'] == 'done'
    assert wapp.generation_jobs[jid]['count'] == 0
    # Clean up empty dataset file created by test
    ds_file = os.path.join(wapp.DATASETS_DIR, 'tmp_no_bag.json')
    if os.path.exists(ds_file):
        os.remove(ds_file)

    # Flask test client rejects traversal
    client = wapp.app.test_client()
    assert client.post('/api/convert_onnx', json={'experiment_name': '../bad'}).status_code == 400
    assert client.post('/api/generate_dataset', json={'dataset_name': '../bad', 'selected_bags': [{'bag_name': 'x', 'path': '/tmp'}]}).status_code == 400
