#!/usr/bin/env python3
"""
Convert trained PyTorch model weights to ONNX format for Jetson Orin deployment.

Includes automatic PyTorch-vs-ONNX numerical parity verification and CPU latency
benchmarking. Used by both `ros2 run av_imitation export_onnx` and the webapp's
`/api/convert_onnx` endpoint.
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.onnx

from av_imitation.src.models import CNN, CNNOnnx, MLP, MLPOnnx, Transformer, TransformerOnnx


def get_data_dir() -> str:
    return '/data' if os.path.exists('/data') else os.path.expanduser('~/roboracer_ws/data')


def load_dataset_metadata(dataset_name: str) -> dict:
    datasets_dir = os.path.join(get_data_dir(), 'rosbags_processed', 'datasets')
    dataset_path = os.path.join(datasets_dir, f"{dataset_name}.json")
    if not os.path.exists(dataset_path):
        print(f"Warning: Dataset file not found: {dataset_path}")
        return {}

    with open(dataset_path, 'r') as f:
        data = json.load(f)

    samples = data.get('samples', [])
    result = {}
    if samples:
        sample = samples[0]
        num_history = len(sample.get('history_images', []))
        parameters = data.get('parameters', {})
        if 'history_rate' not in parameters:
            raise RuntimeError("history_rate not set in dataset parameters")
        if 'future_rate' not in parameters:
            raise RuntimeError("future_rate not set in dataset parameters")
        per_frame_channels = 1 if parameters.get('channels') == 'gray' else 3
        result['input_channels'] = per_frame_channels
        result['history_frames'] = num_history + 1
        result['future_frames'] = len(sample.get('future_actions', []))
        result['history_rate'] = parameters['history_rate']
        result['future_rate'] = parameters['future_rate']
        result['color_space'] = parameters.get('channels', 'rgb')

        print(f"Inferred from dataset '{dataset_name}':")
        print(f"  History frames: {num_history}, Input channels: {result['input_channels']}")
        print(f"  Future frames: {result['future_frames']}, rates: {result['history_rate']}Hz / {result['future_rate']}Hz")

    return result


def load_training_metadata(experiment_name: str) -> dict:
    experiments_dir = os.path.join(get_data_dir(), 'experiments')
    experiment_dir = os.path.join(experiments_dir, experiment_name)
    if not os.path.exists(experiment_dir):
        raise FileNotFoundError(f"Experiment directory not found: {experiment_dir}")

    meta_path = os.path.join(experiment_dir, 'models', 'training_metadata.json')
    if not os.path.exists(meta_path):
        meta_path = os.path.join(experiment_dir, 'training_metadata.json')

    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            return json.load(f)

    inferred = {}
    parts = experiment_name.split('_')
    if len(parts) >= 3:
        model_type = parts[2].lower()
        if model_type in ['cnn', 'mlp', 'transformer']:
            inferred['model_type'] = model_type
            print(f"Inferred model type from experiment name: {model_type}")
        if len(parts) > 3:
            inferred['dataset'] = '_'.join(parts[3:])
    return inferred


def export_to_onnx(
    experiment_name: str = None,
    weights_path: str = None,
    output_path: str = None,
    model_type: str = None,
    input_channels: int = None,
    input_height: int = None,
    input_width: int = None,
    dropout: float = None,
    opset_version: int = 11,
    dynamic_batch: bool = True,
    spatial_pool=None,
    verify_parity: bool = True,
    parity_atol: float = 1e-4,
):
    metadata = {}
    if experiment_name:
        experiments_dir = os.path.join(get_data_dir(), 'experiments')
        experiment_dir = os.path.join(experiments_dir, experiment_name)
        metadata = load_training_metadata(experiment_name)
        if metadata:
            print(f"Loaded training metadata from {experiment_name}")

        dataset_name = metadata.get('dataset')
        if dataset_name and (
            not metadata.get('input_channels')
            or not metadata.get('future_frames')
            or metadata.get('history_rate') is None
            or metadata.get('future_rate') is None
        ):
            dataset_meta = load_dataset_metadata(dataset_name)
            for key, value in dataset_meta.items():
                if key not in metadata or metadata[key] is None:
                    metadata[key] = value

        if not weights_path:
            weights_path = os.path.join(experiment_dir, 'models', 'best_model.pth')

    model_type = model_type or metadata.get('model_type') or metadata.get('model')
    input_channels = input_channels or metadata.get('input_channels')
    future_frames = metadata.get('future_frames') or metadata.get('output_steps')
    input_height = input_height or metadata.get('input_height', 240)
    input_width = input_width or metadata.get('input_width', 320)
    dropout = dropout if dropout is not None else metadata.get('dropout', 0.1)

    # Legacy checkpoints saved before spatial_pool was introduced used (1, 1) GAP.
    if spatial_pool is None:
        raw_pool = metadata.get('spatial_pool')
        if raw_pool is not None:
            spatial_pool = tuple(int(v) for v in raw_pool)
        else:
            spatial_pool = (1, 1)
    else:
        spatial_pool = tuple(int(v) for v in spatial_pool)

    if not model_type:
        raise ValueError("model_type is required (either via --model or from training metadata)")
    if not input_channels:
        raise ValueError("input_channels is required (either via --input-channels or from training metadata)")
    if not future_frames:
        raise ValueError("future_frames is required (from training/dataset metadata)")
    if not weights_path:
        raise ValueError("weights_path is required (either via --weights or --experiment-name)")

    if not output_path:
        output_path = os.path.splitext(weights_path)[0] + '.onnx'
        print(f"Output path not specified, using: {output_path}")

    history_frames = metadata.get('history_frames') or metadata.get('n_frames', 1)
    model_input_channels = input_channels * history_frames if model_type in ['cnn', 'mlp'] else input_channels

    print(f"Creating {model_type} model (spatial_pool={spatial_pool}, T={history_frames}, C={input_channels}, future={future_frames})...")
    if model_type == 'cnn':
        model = CNN(model_input_channels, future_frames, dropout=dropout, spatial_pool=spatial_pool)
    elif model_type == 'mlp':
        model = MLP(model_input_channels, future_frames, dropout=dropout)
    elif model_type == 'transformer':
        model = Transformer(input_channels, future_frames, dropout=dropout, spatial_pool=spatial_pool)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    weights_path = os.path.expanduser(weights_path)
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    print(f"Loading weights from {weights_path}...")
    state_dict = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    if model_type == 'cnn':
        onnx_wrapper = CNNOnnx.from_cnn(model)
    elif model_type == 'mlp':
        onnx_wrapper = MLPOnnx.from_mlp(model)
    elif model_type == 'transformer':
        onnx_wrapper = TransformerOnnx.from_transformer(model)
    onnx_wrapper.eval()

    if model_type == 'transformer':
        dummy_input = torch.randn(1, history_frames, input_channels, input_height, input_width)
    else:
        dummy_input = torch.randn(1, model_input_channels, input_height, input_width)

    input_names = ['image']
    output_names = ['actions']
    dynamic_axes = {'image': {0: 'batch_size'}, 'actions': {0: 'batch_size'}} if dynamic_batch else None

    output_path = os.path.expanduser(output_path)
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)

    # PyTorch TransformerEncoder uses ops (e.g. aten::unflatten / SDPA) unsupported in opset < 14
    if model_type == 'transformer' and opset_version < 14:
        print(f"Adjusting ONNX opset version from {opset_version} to 14 for transformer export")
        opset_version = 14

    print(f"Exporting to ONNX (opset version {opset_version})...")
    torch.onnx.export(
        onnx_wrapper,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
    )
    print(f"Model exported to: {output_path}")

    # Verify ONNX graph
    try:
        import onnx
        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model checker passed.")
    except ImportError:
        print("Warning: 'onnx' package not installed. Skipping graph check.")

    # Verify numerical parity and benchmark CPU inference latency
    max_abs_diff = None
    cpu_latency_ms = None
    try:
        import onnxruntime as ort
        session = ort.InferenceSession(output_path, providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        dummy_np = dummy_input.numpy()

        with torch.no_grad():
            pt_out = model(dummy_input).numpy()
        ort_out = session.run(None, {input_name: dummy_np})[0]
        max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

        # Warmup + latency benchmark (20 runs)
        for _ in range(3):
            session.run(None, {input_name: dummy_np})
        t0 = time.perf_counter()
        n_iters = 20
        for _ in range(n_iters):
            session.run(None, {input_name: dummy_np})
        cpu_latency_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        print(
            f"ONNX Runtime check passed! Output shape: {ort_out.shape}, "
            f"PyTorch-vs-ONNX max_abs_diff: {max_abs_diff:.2e}, "
            f"CPU latency: {cpu_latency_ms:.2f} ms/frame"
        )
        if verify_parity and max_abs_diff > parity_atol:
            raise RuntimeError(
                f"ONNX numerical parity check failed: max_abs_diff={max_abs_diff:.3e} > {parity_atol:.3e}"
            )
    except ImportError:
        print("Warning: 'onnxruntime' package not installed. Skipping runtime/parity check.")

    onnx_metadata = {
        'model_type': model_type,
        'dataset': metadata.get('dataset'),
        'split_strategy': metadata.get('split_strategy', 'random'),
        'spatial_pool': list(spatial_pool) if model_type != 'mlp' else None,
        'input_channels': input_channels,
        'input_height': input_height,
        'input_width': input_width,
        'history_frames': history_frames,
        'future_frames': future_frames,
        'history_rate': metadata.get('history_rate'),
        'future_rate': metadata.get('future_rate'),
        'color_space': metadata.get('color_space', 'rgb'),
        'mean': metadata.get('mean'),
        'std': metadata.get('std'),
        'action_mean': metadata.get('action_mean'),
        'action_std': metadata.get('action_std'),
        'opset_version': opset_version,
        'source_weights': os.path.basename(weights_path),
        'parity_max_abs_diff': max_abs_diff,
        'cpu_latency_ms': cpu_latency_ms,
    }

    metadata_path = os.path.splitext(output_path)[0] + '_onnx_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(onnx_metadata, f, indent=2)
    print(f"Metadata saved to: {metadata_path}")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Convert trained PyTorch model to ONNX format for Jetson Orin deployment'
    )
    parser.add_argument('--experiment-name', type=str, help='Name of experiment folder in data/experiments/')
    parser.add_argument('--weights', type=str, help='Path to trained model weights (.pth file)')
    parser.add_argument('--output', type=str, help='Output path for ONNX model (.onnx file)')
    parser.add_argument('--model', type=str, choices=['cnn', 'mlp', 'transformer'], help='Model architecture type')
    parser.add_argument('--input-channels', type=int, help='Channels per frame')
    parser.add_argument('--input-height', type=int, help='Input image height')
    parser.add_argument('--input-width', type=int, help='Input image width')
    parser.add_argument('--dropout', type=float, help='Dropout rate')
    parser.add_argument('--spatial-pool', type=str, default=None, help='Override spatial pool HxW (e.g. 2x4 or 1x1)')
    parser.add_argument('--opset-version', type=int, default=11, help='ONNX opset version (auto-bumped to 14 for transformer)')
    parser.add_argument('--no-dynamic-batch', action='store_true', help='Disable dynamic batch size')
    parser.add_argument('--no-verify-parity', action='store_true', help='Skip PyTorch-vs-ONNX parity assertion')

    args = parser.parse_args()
    if not args.experiment_name and not args.weights:
        parser.error("Either --experiment-name or --weights must be provided")

    sp = tuple(int(v) for v in args.spatial_pool.split('x')) if args.spatial_pool else None
    export_to_onnx(
        experiment_name=args.experiment_name,
        weights_path=args.weights,
        output_path=args.output,
        model_type=args.model,
        input_channels=args.input_channels,
        input_height=args.input_height,
        input_width=args.input_width,
        dropout=args.dropout,
        opset_version=args.opset_version,
        dynamic_batch=not args.no_dynamic_batch,
        spatial_pool=sp,
        verify_parity=not args.no_verify_parity,
    )


if __name__ == '__main__':
    main()
