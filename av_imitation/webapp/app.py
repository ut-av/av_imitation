import glob
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import threading
import time
import uuid

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
import torch
import yaml
from ament_index_python.packages import get_package_share_directory
from cv_bridge import CvBridge
from flask import Flask, jsonify, render_template, request, send_file
from rclpy.serialization import deserialize_message
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import CompressedImage, Image, Joy

try:
    from av_imitation.scripts.export_onnx import export_to_onnx
    from av_imitation.src.dataloader import AVDataset, get_dataloader
    from av_imitation.src.image_processor import ImageProcessor
    from av_imitation.src.main import compute_regression_metrics
    from av_imitation.src.models import CNN, MLP, Transformer
    from av_imitation.src.vesc_utils import calculate_curvature, calculate_steering, load_vesc_config
except ImportError:
    sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
    sys.path.append(os.path.join(os.path.dirname(__file__), '../scripts'))
    from dataloader import AVDataset, get_dataloader
    from export_onnx import export_to_onnx
    from image_processor import ImageProcessor
    from main import compute_regression_metrics
    from models import CNN, MLP, Transformer
    from vesc_utils import calculate_curvature, calculate_steering, load_vesc_config

package_share_directory = get_package_share_directory('av_imitation')
template_dir = os.path.join(package_share_directory, 'webapp', 'templates')
static_dir = os.path.join(package_share_directory, 'webapp', 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

DATA_DIR = '/data' if os.path.exists('/data') else os.path.expanduser('~/roboracer_ws/data')
BAG_DIR = os.path.join(DATA_DIR, 'rosbags')
PROCESSED_DIR = os.path.join(DATA_DIR, 'rosbags_processed')
DATASETS_DIR = os.path.join(PROCESSED_DIR, "datasets")
THUMBNAILS_DIR = os.path.join(PROCESSED_DIR, ".thumbnails")
TAGS_FILE = os.path.join(PROCESSED_DIR, "tags.json")
os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(THUMBNAILS_DIR, exist_ok=True)

bridge = CvBridge()
processor = ImageProcessor()

# In-memory cache for /api/datasets summaries: filename -> (mtime, size, summary_dict)
_datasets_summary_cache = {}

PREFERRED_IMAGE_TOPICS = (
    '/camera_0/image_raw/compressed',
    '/camera/image_raw/compressed',
    '/camera_0/image_raw',
    '/camera/image_raw',
)


def _is_safe_name(name):
    """Reject empty names, slashes, null bytes, or path-traversal segments."""
    if not name or not isinstance(name, str):
        return False
    if '/' in name or '\\' in name or '\x00' in name:
        return False
    if name in ('.', '..') or '..' in name:
        return False
    return True


def _safe_join(base_dir, name):
    if not _is_safe_name(name):
        return None
    base_abs = os.path.abspath(base_dir)
    target = os.path.abspath(os.path.join(base_abs, name))
    if not target.startswith(base_abs + os.sep):
        return None
    return target


def _select_image_topic_from_list(topics_with_counts):
    """
    Pick a single canonical image topic from list of (topic_name, message_count)
    so dual-topic bags (raw + compressed) never double-count or overwrite frames.
    """
    available = {name: count for name, count in topics_with_counts if 'image' in name and count > 0}
    if not available:
        return None, 0
    for pref in PREFERRED_IMAGE_TOPICS:
        if pref in available:
            return pref, available[pref]
    # Prefer compressed if present, otherwise first alphabetically
    compressed = sorted(t for t in available if 'compressed' in t)
    chosen = compressed[0] if compressed else sorted(available.keys())[0]
    return chosen, available[chosen]


def _select_image_topic(metadata):
    items = [(t.topic_metadata.name, t.message_count) for t in metadata.topics_with_message_count]
    return _select_image_topic_from_list(items)


def _open_reader(bag_path):
    """Open a ROS 2 bag with auto-detected storage plugin (sqlite3 or mcap)."""
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id='')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    reader.open(storage_options, converter_options)
    return reader


def _find_nearest_idx(sorted_arr, target):
    """O(log N) nearest-neighbor index lookup in a sorted 1D numpy array."""
    n = len(sorted_arr)
    if n == 0:
        return -1
    idx = int(np.searchsorted(sorted_arr, target))
    if idx == 0:
        return 0
    if idx >= n:
        return n - 1
    if abs(sorted_arr[idx] - target) < abs(target - sorted_arr[idx - 1]):
        return idx
    return idx - 1


def _interval_hits_cut(t0, t1, cuts):
    """Return True if closed interval [min(t0,t1), max(t0,t1)] overlaps any cut interval."""
    lo = min(t0, t1)
    hi = max(t0, t1)
    for cut in cuts:
        start = cut.get('start')
        end = cut.get('end')
        if start is None or end is None:
            continue
        if lo <= end and hi >= start:
            return True
    return False


def _invalidate_stats_caches(dataset_name):
    """Delete any cached *_stats.json files associated with dataset_name."""
    patterns = [
        os.path.join(DATASETS_DIR, f"{dataset_name}_stats.json"),
        os.path.join(DATASETS_DIR, f"{dataset_name}_*_stats.json"),
    ]
    for pat in patterns:
        for p in glob.glob(pat):
            try:
                os.remove(p)
            except OSError:
                pass


def get_bag_info(bag_path):
    try:
        reader = _open_reader(bag_path)
        metadata = reader.get_metadata()
        _, image_count = _select_image_topic(metadata)
        return {
            "duration": metadata.duration.nanoseconds / 1e9,
            "start_time": metadata.starting_time.nanoseconds / 1e9,
            "message_count": metadata.message_count,
            "image_count": image_count,
            "topics": [t.topic_metadata.name for t in metadata.topics_with_message_count],
        }
    except Exception as e:
        print(f"Error reading bag {bag_path}: {e}")
        return None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/bags')
def list_bags():
    bags = []
    if not os.path.exists(BAG_DIR):
        os.makedirs(BAG_DIR, exist_ok=True)

    for item in os.listdir(BAG_DIR):
        path = os.path.join(BAG_DIR, item)
        if not os.path.isdir(path):
            continue
        if not (glob.glob(os.path.join(path, "*.db3")) or glob.glob(os.path.join(path, "*.mcap"))):
            continue

        meta_path = os.path.join(PROCESSED_DIR, f"{item}.json")
        bag_data = {
            "name": item,
            "description": "",
            "cuts": [],
            "duration": 0,
        }

        has_saved_cuts_key = False
        if os.path.exists(meta_path):
            try:
                with open(meta_path, 'r') as f:
                    user_meta = json.load(f)
                has_saved_cuts_key = isinstance(user_meta.get('cuts'), list)
                bag_data.update(user_meta)
            except Exception as e:
                print(f"Warning: failed reading {meta_path}: {e}")

        # Populate duration / start_time / image_count from metadata.yaml if missing
        if bag_data["duration"] == 0 or "start_time" not in bag_data or "image_count" not in bag_data:
            meta_yaml_path = os.path.join(path, "metadata.yaml")
            if os.path.exists(meta_yaml_path):
                try:
                    with open(meta_yaml_path, 'r') as f:
                        meta_yaml = yaml.safe_load(f)
                    info_yaml = meta_yaml['rosbag2_bagfile_information']
                    duration_ns = info_yaml['duration']['nanoseconds']
                    start_time_ns = info_yaml['starting_time']['nanoseconds_since_epoch']

                    if bag_data["duration"] == 0:
                        bag_data["duration"] = duration_ns / 1e9
                    if "start_time" not in bag_data:
                        bag_data["start_time"] = start_time_ns / 1e9

                    topics_list = [
                        (t['topic_metadata']['name'], t['message_count'])
                        for t in info_yaml.get('topics_with_message_count', [])
                    ]
                    _, img_cnt = _select_image_topic_from_list(topics_list)
                    bag_data["image_count"] = img_cnt
                except Exception as e:
                    print(f"Error reading metadata.yaml for {item}: {e}")

        # Only auto-generate default L1 cuts when no 'cuts' key has been saved yet
        # (so explicitly cleared cuts: [] are preserved!)
        if not has_saved_cuts_key:
            try:
                cuts = generate_default_cuts(path)
                bag_data["cuts"] = cuts
                os.makedirs(PROCESSED_DIR, exist_ok=True)
                with open(meta_path, 'w') as f:
                    json.dump(bag_data, f, indent=2)
            except Exception as e:
                print(f"Error generating default cuts for {item}: {e}")

        bags.append(bag_data)

    bags.sort(key=lambda x: x.get("start_time", 0), reverse=True)
    return jsonify(bags)


@app.route('/api/bag/<bag_name>', methods=['DELETE'])
def delete_bag(bag_name):
    bag_path = _safe_join(BAG_DIR, bag_name)
    if bag_path is None:
        return jsonify({"error": "Invalid bag name"}), 400
    meta_path = _safe_join(PROCESSED_DIR, f"{bag_name}.json")
    telemetry_path = _safe_join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
    thumb_path = _safe_join(THUMBNAILS_DIR, f"{bag_name}.jpg")

    try:
        if os.path.exists(bag_path):
            shutil.rmtree(bag_path)
        for p in (meta_path, telemetry_path, thumb_path):
            if p and os.path.exists(p):
                os.remove(p)
        return jsonify({"status": "success"})
    except Exception as e:
        print(f"Error deleting bag {bag_name}: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/bag/<bag_name>/default_cuts')
def get_bag_default_cuts(bag_name):
    bag_path = _safe_join(BAG_DIR, bag_name)
    if bag_path is None or not os.path.exists(bag_path):
        return jsonify({"error": "Bag not found"}), 404
    return jsonify({"cuts": generate_default_cuts(bag_path)})


@app.route('/api/bag/<bag_name>/info')
def bag_info(bag_name):
    bag_path = _safe_join(BAG_DIR, bag_name)
    if bag_path is None or not os.path.exists(bag_path):
        return jsonify({"error": "Bag not found"}), 404

    info = get_bag_info(bag_path)
    meta_path = os.path.join(PROCESSED_DIR, f"{bag_name}.json")
    user_meta = {}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f:
                user_meta = json.load(f)
        except Exception as e:
            print(f"Warning: failed reading {meta_path}: {e}")

    default_cuts = generate_default_cuts(bag_path)
    if 'cuts' not in user_meta:
        user_meta["cuts"] = default_cuts

    telemetry_path = os.path.join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
    telemetry = []
    if os.path.exists(telemetry_path):
        try:
            with open(telemetry_path, 'r') as f:
                telemetry = json.load(f)
            for e in telemetry[::20]:
                if e.get('velocity', 0) == 0 and abs(e.get('throttle', 0)) > 0.1:
                    print(f"Detected stale telemetry for {bag_name} (zero velocity). Regenerating.")
                    telemetry = []
                    break
        except Exception:
            telemetry = []

    if not telemetry:
        telemetry = extract_telemetry(bag_path)
        if telemetry:
            os.makedirs(PROCESSED_DIR, exist_ok=True)
            with open(telemetry_path, 'w') as f:
                json.dump(telemetry, f)

    return jsonify({
        "info": info,
        "user_meta": user_meta,
        "default_cuts": default_cuts,
        "telemetry": telemetry,
    })


def extract_telemetry(bag_path):
    config_data = load_vesc_config()
    joystick_mode = config_data.get('joystick_mode', 'both')
    normal_speed = float(config_data.get('joystick_normal_speed', 1.0))
    turbo_speed = float(config_data.get('joystick_turbo_speed', 2.0))

    try:
        reader = _open_reader(bag_path)
    except Exception as e:
        print(f"Error opening bag for telemetry: {e}")
        return []

    metadata = reader.get_metadata()
    joy_topic = None
    for t in metadata.topics_with_message_count:
        if 'joy' in t.topic_metadata.name:
            joy_topic = t.topic_metadata.name
            break

    if not joy_topic:
        return []

    reader.set_filter(StorageFilter(topics=[joy_topic]))
    joy_msg_type = get_message('sensor_msgs/msg/Joy')
    telemetry = []

    while reader.has_next():
        (topic, data, t) = reader.read_next()
        t_sec = (t - metadata.starting_time.nanoseconds) / 1e9
        if topic != joy_topic:
            continue

        msg = deserialize_message(data, joy_msg_type)
        turbo = len(msg.axes) > 2 and msg.axes[2] >= 0.9
        current_max_speed = turbo_speed if turbo else normal_speed

        steer_input = 0.0
        drive_input = 0.0
        raw_steer = 0.0
        raw_throttle = 0.0

        if joystick_mode == 'left':
            if len(msg.axes) > 1:
                raw_steer = msg.axes[0]
                raw_throttle = -msg.axes[1]
                steer_input = -msg.axes[0]
                drive_input = -msg.axes[1]
        elif joystick_mode == 'right':
            if len(msg.axes) > 4:
                raw_steer = msg.axes[3]
                raw_throttle = -msg.axes[4]
                steer_input = -msg.axes[3]
                drive_input = -msg.axes[4]
        else:  # 'both' (default)
            if len(msg.axes) > 4:
                raw_steer = msg.axes[0]
                raw_throttle = -msg.axes[4]
                steer_input = -msg.axes[0]
                drive_input = -msg.axes[4]

        v = float(drive_input * current_max_speed)
        steering_angle = calculate_steering(steer_input, config_data)
        c = float(calculate_curvature(steering_angle, config_data))

        telemetry.append({
            "time": t_sec,
            "steer": float(raw_steer),
            "throttle": float(raw_throttle),
            "l1": bool(msg.buttons[4]) if len(msg.buttons) > 4 else False,
            "l2": float(msg.axes[2]) if len(msg.axes) > 2 else 0.0,
            "velocity": v,
            "curvature": c,
        })

    return telemetry


def generate_default_cuts(bag_path):
    try:
        reader = _open_reader(bag_path)
    except Exception as e:
        print(f"Error opening bag for cuts: {e}")
        return []

    metadata = reader.get_metadata()
    joy_topic = None
    for t in metadata.topics_with_message_count:
        if 'joy' in t.topic_metadata.name:
            joy_topic = t.topic_metadata.name
            break

    if not joy_topic:
        return []

    reader.set_filter(StorageFilter(topics=[joy_topic]))
    cuts = []
    current_cut_start = 0.0
    last_time = 0.0
    msg_type = get_message('sensor_msgs/msg/Joy')

    while reader.has_next():
        (topic, data, t) = reader.read_next()
        t_sec = (t - metadata.starting_time.nanoseconds) / 1e9
        last_time = t_sec
        if topic == joy_topic:
            msg = deserialize_message(data, msg_type)
            if len(msg.buttons) > 4:
                if msg.buttons[4] == 1:
                    if current_cut_start is not None:
                        cuts.append({"start": current_cut_start, "end": t_sec})
                        current_cut_start = None
                else:
                    if current_cut_start is None:
                        current_cut_start = t_sec

    if current_cut_start is not None:
        if last_time == 0.0:
            last_time = metadata.duration.nanoseconds / 1e9
        cuts.append({"start": current_cut_start, "end": last_time})

    return cuts


@app.route('/api/bag/<bag_name>/frame/<float:timestamp>')
def get_frame(bag_name, timestamp):
    bag_path = _safe_join(BAG_DIR, bag_name)
    if bag_path is None or not os.path.exists(bag_path):
        return "Bag not found", 404

    # Serve cached t=0.0 thumbnail instantly when available
    if timestamp == 0.0:
        thumb_path = _safe_join(THUMBNAILS_DIR, f"{bag_name}.jpg")
        if thumb_path and os.path.exists(thumb_path):
            return send_file(thumb_path, mimetype='image/jpeg')

    cv_img = get_cv_image_from_bag(bag_path, timestamp)
    if cv_img is not None:
        ok, buffer = cv2.imencode('.jpg', cv_img)
        if ok:
            if timestamp == 0.0:
                thumb_path = _safe_join(THUMBNAILS_DIR, f"{bag_name}.jpg")
                if thumb_path:
                    try:
                        with open(thumb_path, 'wb') as f:
                            f.write(buffer.tobytes())
                    except OSError:
                        pass
            return send_file(io.BytesIO(buffer.tobytes()), mimetype='image/jpeg')

    return "Frame not found", 404


def get_cv_image_from_bag(bag_path, timestamp):
    try:
        reader = _open_reader(bag_path)
    except Exception as e:
        print(f"Error opening bag: {e}")
        return None

    metadata = reader.get_metadata()
    image_topic, _ = _select_image_topic(metadata)
    if not image_topic:
        return None

    reader.set_filter(StorageFilter(topics=[image_topic]))
    start_time_ns = metadata.starting_time.nanoseconds
    target_ns = start_time_ns + int(timestamp * 1e9)

    try:
        reader.seek(target_ns)
    except Exception:
        pass

    is_compressed = 'compressed' in image_topic
    msg_type = get_message('sensor_msgs/msg/CompressedImage' if is_compressed else 'sensor_msgs/msg/Image')

    while reader.has_next():
        (topic, data, t) = reader.read_next()
        if t >= target_ns:
            try:
                msg = deserialize_message(data, msg_type)
                if isinstance(msg, Image):
                    return bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                if isinstance(msg, CompressedImage):
                    np_arr = np.frombuffer(msg.data, np.uint8)
                    return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            except Exception as e:
                print(f"Error decoding image: {e}")
        if t > target_ns + 5e8:
            break

    return None


@app.route('/api/preview_processing', methods=['POST'])
def preview_processing():
    data = request.json or {}
    bag_name = data.get('bag_name')
    timestamp = data.get('timestamp')
    options = data.get('options', {})

    bag_path = _safe_join(BAG_DIR, bag_name) if bag_name else None
    if bag_path is None or timestamp is None:
        return jsonify({"error": "Valid bag_name and timestamp required"}), 400

    cv_img = get_cv_image_from_bag(bag_path, float(timestamp))
    if cv_img is None:
        return jsonify({"error": "Frame not found"}), 404

    try:
        processed_img = processor.process(cv_img, options)
        ok, buffer = cv2.imencode('.jpg', processed_img)
        if not ok:
            return jsonify({"error": "Failed to encode preview image"}), 500
        return send_file(io.BytesIO(buffer.tobytes()), mimetype='image/jpeg')
    except Exception as e:
        print(f"Error processing preview: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/bag/<bag_name>/stream_frames')
def stream_frames(bag_name):
    bag_path = _safe_join(BAG_DIR, bag_name)
    if bag_path is None or not os.path.exists(bag_path):
        return "Bag not found", 404

    def generate():
        try:
            reader = _open_reader(bag_path)
        except Exception as e:
            print(f"Error opening bag for stream: {e}")
            return

        metadata = reader.get_metadata()
        start_time_ns = metadata.starting_time.nanoseconds
        image_topic, total_frames = _select_image_topic(metadata)
        if not image_topic:
            return

        yield struct.pack('<I', total_frames)
        reader.set_filter(StorageFilter(topics=[image_topic]))

        is_compressed = 'compressed' in image_topic
        msg_type = get_message('sensor_msgs/msg/CompressedImage' if is_compressed else 'sensor_msgs/msg/Image')

        while reader.has_next():
            (topic, data, t) = reader.read_next()
            t_sec = (t - start_time_ns) / 1e9
            try:
                jpeg_data = None
                msg = deserialize_message(data, msg_type)
                if is_compressed:
                    fmt = (msg.format or '').lower()
                    if 'jpeg' in fmt or 'jpg' in fmt:
                        jpeg_data = bytes(msg.data)
                    else:
                        np_arr = np.frombuffer(msg.data, np.uint8)
                        cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                        if cv_img is not None:
                            _, buffer = cv2.imencode('.jpg', cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                            jpeg_data = buffer.tobytes()
                else:
                    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                    if cv_img is not None:
                        _, buffer = cv2.imencode('.jpg', cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                        jpeg_data = buffer.tobytes()

                if jpeg_data:
                    yield struct.pack('<dI', t_sec, len(jpeg_data)) + jpeg_data
            except Exception as e:
                print(f"Error processing frame in stream: {e}")
                continue

    return app.response_class(generate(), mimetype='application/octet-stream')


@app.route('/api/bag/<bag_name>/metadata', methods=['POST'])
def save_metadata(bag_name):
    path = _safe_join(PROCESSED_DIR, f"{bag_name}.json")
    if path is None:
        return jsonify({"error": "Invalid bag name"}), 400
    data = request.json
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    return jsonify({"status": "success"})


@app.route('/api/tags', methods=['GET'])
def get_tags():
    if not os.path.exists(TAGS_FILE):
        return jsonify([])
    try:
        with open(TAGS_FILE, 'r') as f:
            return jsonify(json.load(f))
    except Exception as e:
        print(f"Error reading tags: {e}")
        return jsonify([])


@app.route('/api/tags', methods=['POST'])
def add_tags():
    data = request.json or {}
    new_tags = data.get('tags', [])
    if isinstance(new_tags, str):
        new_tags = [new_tags]

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    current_tags = []
    if os.path.exists(TAGS_FILE):
        try:
            with open(TAGS_FILE, 'r') as f:
                current_tags = json.load(f)
        except Exception:
            pass

    updated = False
    for tag in new_tags:
        if tag and tag not in current_tags:
            current_tags.append(tag)
            updated = True

    if updated:
        current_tags.sort()
        try:
            with open(TAGS_FILE, 'w') as f:
                json.dump(current_tags, f, indent=2)
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return jsonify(current_tags)


@app.route('/api/dataset/<dataset_name>/stats')
def get_dataset_stats(dataset_name):
    dataset_path = _safe_join(DATASETS_DIR, f"{dataset_name}.json")
    if dataset_path is None or not os.path.exists(dataset_path):
        return jsonify({"error": "Dataset not found"}), 404

    try:
        with open(dataset_path, 'r') as f:
            data = json.load(f)

        velocities = []
        curvatures = []
        for s in data.get('samples', []):
            for action in s.get('future_actions', []):
                curvatures.append(action[0])
                velocities.append(action[1])

        return jsonify({
            "velocities": velocities,
            "curvatures": curvatures,
            "count": len(velocities),
        })
    except Exception as e:
        print(f"Error reading stats: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/dataset/<dataset_name>/samples')
def get_dataset_samples(dataset_name):
    dataset_path = _safe_join(DATASETS_DIR, f"{dataset_name}.json")
    if dataset_path is None or not os.path.exists(dataset_path):
        return jsonify({"error": "Dataset not found"}), 404

    try:
        with open(dataset_path, 'r') as f:
            data = json.load(f)

        samples = []
        for i, s in enumerate(data.get('samples', [])):
            v, c = 0, 0
            if s.get('future_actions'):
                c, v = s['future_actions'][0]
            samples.append({
                "index": i,
                "timestamp": s.get('timestamp'),
                "image": s.get('current_image'),
                "velocity": v,
                "curvature": c,
            })
        return jsonify(samples)
    except Exception as e:
        print(f"Error reading samples: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/api/dataset_image/<path:image_path>')
def get_dataset_image(image_path):
    base_abs = os.path.abspath(PROCESSED_DIR)
    full_path = os.path.abspath(os.path.join(base_abs, image_path))
    if not full_path.startswith(base_abs + os.sep):
        return "Access denied", 403
    if os.path.exists(full_path):
        return send_file(full_path)
    return "Image not found", 404


processing_jobs = {}


@app.route('/api/process_bag', methods=['POST'])
def process_bag():
    data = request.json or {}
    bag_name = data.get('bag_name')
    options = data.get('options', {})

    bag_path = _safe_join(BAG_DIR, bag_name) if bag_name else None
    if bag_path is None:
        return jsonify({"error": "Valid bag_name required"}), 400
    if not os.path.exists(bag_path):
        return jsonify({"error": "Bag not found"}), 404

    folder_name = processor.get_output_folder_name(options)
    output_dir = os.path.join(PROCESSED_DIR, folder_name, bag_name)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    with open(os.path.join(output_dir, "options.json"), 'w') as f:
        json.dump(options, f, indent=2)

    processing_jobs[bag_name] = {
        "status": "running",
        "progress": 0,
        "total": 0,
        "current": 0,
        "cancel_flag": False,
    }

    thread = threading.Thread(target=run_processing, args=(bag_name, bag_path, images_dir, options))
    thread.daemon = True
    thread.start()

    return jsonify({"status": "started", "output_dir": output_dir})


@app.route('/api/check_processing', methods=['POST'])
def check_processing():
    data = request.json or {}
    bag_name = data.get('bag_name')
    options = data.get('options', {})

    if not _is_safe_name(bag_name):
        return jsonify({"error": "Valid bag_name required"}), 400

    folder_name = processor.get_output_folder_name(options)
    output_dir = os.path.join(PROCESSED_DIR, folder_name, bag_name)
    images_dir = os.path.join(output_dir, "images")

    if os.path.exists(images_dir) and os.path.isdir(images_dir):
        mtime = os.path.getmtime(images_dir)
        return jsonify({"exists": True, "timestamp": mtime, "path": output_dir})
    return jsonify({"exists": False})


@app.route('/api/processing_status/<bag_name>')
def get_processing_status(bag_name):
    job = processing_jobs.get(bag_name)
    if not job:
        return jsonify({"status": "not_found"}), 404
    return jsonify(job)


@app.route('/api/cancel_processing/<bag_name>', methods=['POST'])
def cancel_processing(bag_name):
    job = processing_jobs.get(bag_name)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    job['cancel_flag'] = True
    return jsonify({"status": "cancellation_requested"})


def _load_bag_cuts(bag_name, raw_bag_path=None):
    meta_path = os.path.join(PROCESSED_DIR, f"{bag_name}.json")
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'r') as f:
                user_meta = json.load(f)
            if 'cuts' in user_meta and isinstance(user_meta['cuts'], list):
                return user_meta['cuts']
        except Exception as e:
            print(f"Warning: failed to read cuts from {meta_path}: {e}")
    if raw_bag_path and os.path.exists(raw_bag_path):
        try:
            return generate_default_cuts(raw_bag_path)
        except Exception as e:
            print(f"Warning: failed to generate default cuts for {raw_bag_path}: {e}")
    return []


def _is_time_cut(t_sec, cuts):
    for cut in cuts:
        start = cut.get('start')
        end = cut.get('end')
        if start is not None and end is not None and start <= t_sec <= end:
            return True
    return False


def run_processing(bag_name, bag_path, output_dir, options):
    print(f"Starting processing for {bag_path} with options {options}")
    if bag_name not in processing_jobs:
        processing_jobs[bag_name] = {"status": "running", "progress": 0, "total": 0, "current": 0, "cancel_flag": False}

    cuts = _load_bag_cuts(bag_name, bag_path)
    if cuts:
        print(f"Applying {len(cuts)} cut interval(s) for {bag_name}")

    # Clear stale .jpg frames before reprocessing so newly added cuts take effect cleanly
    os.makedirs(output_dir, exist_ok=True)
    opt_json_path = os.path.join(os.path.dirname(output_dir), "options.json")
    if not os.path.exists(opt_json_path):
        try:
            with open(opt_json_path, "w") as f:
                json.dump(options, f, indent=2)
        except OSError:
            pass
    for fname in os.listdir(output_dir):
        if fname.endswith('.jpg'):
            try:
                os.remove(os.path.join(output_dir, fname))
            except OSError:
                pass

    try:
        reader = _open_reader(bag_path)
    except Exception as e:
        print(f"Error opening bag: {e}")
        processing_jobs[bag_name]['status'] = "error"
        processing_jobs[bag_name]['error'] = str(e)
        return

    metadata = reader.get_metadata()
    image_topic, image_count = _select_image_topic(metadata)
    if not image_topic:
        print("No image topics found")
        processing_jobs[bag_name]['status'] = "error"
        processing_jobs[bag_name]['error'] = "No image topics found"
        return

    processing_jobs[bag_name]['total'] = image_count
    reader.set_filter(StorageFilter(topics=[image_topic]))

    is_compressed = 'compressed' in image_topic
    msg_type = get_message('sensor_msgs/msg/CompressedImage' if is_compressed else 'sensor_msgs/msg/Image')

    count = 0
    skipped_cuts = 0
    while reader.has_next():
        if processing_jobs[bag_name]['cancel_flag']:
            print(f"Processing cancelled for {bag_name}")
            processing_jobs[bag_name]['status'] = "cancelled"
            return

        (topic, data, t) = reader.read_next()
        t_sec = (t - metadata.starting_time.nanoseconds) / 1e9
        if _is_time_cut(t_sec, cuts):
            skipped_cuts += 1
            processed_total = count + skipped_cuts
            processing_jobs[bag_name]['current'] = processed_total
            if image_count > 0:
                processing_jobs[bag_name]['progress'] = min(100.0, (processed_total / image_count) * 100.0)
            continue

        try:
            msg = deserialize_message(data, msg_type)
            if is_compressed:
                np_arr = np.frombuffer(msg.data, np.uint8)
                cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            else:
                cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

            if cv_img is not None:
                processed_img = processor.process(cv_img, options)
                filename = f"{t_sec:.6f}.jpg"
                cv2.imwrite(os.path.join(output_dir, filename), processed_img)
                count += 1

                processed_total = count + skipped_cuts
                processing_jobs[bag_name]['current'] = processed_total
                if image_count > 0:
                    processing_jobs[bag_name]['progress'] = min(100.0, (processed_total / image_count) * 100.0)

                if count % 200 == 0:
                    print(f"Processed {count} frames (skipped {skipped_cuts} cut)")
        except Exception as e:
            print(f"Error processing frame: {e}")

    print(f"Finished processing {count} frames (skipped {skipped_cuts} cut frames)")

    try:
        telemetry = extract_telemetry(bag_path)
        telemetry_path = os.path.join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
        with open(telemetry_path, 'w') as f:
            json.dump(telemetry, f)
    except Exception as e:
        print(f"Error regenerating telemetry: {e}")

    # output_dir IS the images directory
    try:
        os.utime(output_dir, None)
    except OSError:
        pass

    processing_jobs[bag_name]['status'] = "done"
    processing_jobs[bag_name]['progress'] = 100.0


@app.route('/api/processed_bags')
def list_processed_bags():
    results = []
    if not os.path.exists(PROCESSED_DIR):
        return jsonify([])

    for options_name in sorted(os.listdir(PROCESSED_DIR)):
        if options_name in ('datasets', '.thumbnails') or options_name.startswith('.'):
            continue
        opt_path = os.path.join(PROCESSED_DIR, options_name)
        if not os.path.isdir(opt_path):
            continue

        for bag_name in sorted(os.listdir(opt_path)):
            bag_path = os.path.join(opt_path, bag_name)
            if not os.path.isdir(bag_path):
                continue

            options = {}
            opt_json = os.path.join(bag_path, "options.json")
            if os.path.exists(opt_json):
                try:
                    with open(opt_json, 'r') as f:
                        options = json.load(f)
                except Exception:
                    pass
            if "channels" not in options:
                for ch in ("gray", "hsv", "rgb"):
                    if ch in options_name.split("_"):
                        options["channels"] = ch
                        break

            thumbnail_path = None
            images_dir = os.path.join(bag_path, "images")
            if os.path.exists(images_dir):
                images = sorted(f for f in os.listdir(images_dir) if f.endswith('.jpg'))
                if images:
                    thumbnail_path = os.path.relpath(os.path.join(images_dir, images[0]), PROCESSED_DIR)

            results.append({
                "bag_name": bag_name,
                "options_name": options_name,
                "options": options,
                "path": bag_path,
                "thumbnail_path": thumbnail_path,
            })

    return jsonify(results)


generation_jobs = {}


def generate_dataset_thread(
    job_id,
    selected_bags,
    dataset_name,
    history_rate,
    history_duration,
    future_rate,
    future_duration,
    processing_options,
):
    try:
        if history_rate <= 0 or future_rate <= 0:
            raise ValueError("history_rate and future_rate must be > 0")
        if history_duration < 0 or future_duration <= 0:
            raise ValueError("history_duration must be >= 0 and future_duration must be > 0")

        samples = []
        total_bags = len(selected_bags)

        for i, bag_info in enumerate(selected_bags):
            generation_jobs[job_id]['current'] = i
            generation_jobs[job_id]['total'] = total_bags
            generation_jobs[job_id]['progress'] = (i / max(1, total_bags)) * 100.0

            bag_path = bag_info['path']
            bag_name = bag_info['bag_name']
            images_dir = os.path.join(bag_path, "images")
            if not os.path.exists(images_dir):
                print(f"Images dir missing for {bag_name}: {images_dir}")
                continue

            telemetry_path = os.path.join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
            telemetry = []
            if os.path.exists(telemetry_path):
                try:
                    with open(telemetry_path, 'r') as f:
                        telemetry = json.load(f)
                    for e in telemetry[::20]:
                        if e.get('velocity', 0) == 0 and abs(e.get('throttle', 0)) > 0.1:
                            print(f"Stale telemetry during gen for {bag_name}. Regenerating.")
                            telemetry = []
                            break
                except Exception:
                    telemetry = []

            raw_bag_path = os.path.join(BAG_DIR, bag_name)
            if not telemetry:
                if os.path.exists(raw_bag_path):
                    telemetry = extract_telemetry(raw_bag_path)
                    if telemetry:
                        try:
                            with open(telemetry_path, 'w') as f:
                                json.dump(telemetry, f)
                        except OSError:
                            pass
                else:
                    print(f"Telemetry not found and raw bag missing for {bag_name}")
                    continue

            if not telemetry:
                print(f"Empty telemetry for {bag_name}; skipping.")
                continue

            telemetry.sort(key=lambda x: x['time'])
            telemetry_times = np.array([x['time'] for x in telemetry], dtype=np.float64)

            image_files = sorted(f for f in os.listdir(images_dir) if f.endswith('.jpg'))
            image_times_list = []
            valid_image_names = []
            for f in image_files:
                try:
                    t = float(os.path.splitext(f)[0])
                    image_times_list.append(t)
                    valid_image_names.append(f)
                except ValueError:
                    pass

            if not image_times_list:
                print(f"No valid timestamped images for {bag_name}; skipping.")
                continue

            image_times = np.array(image_times_list, dtype=np.float64)
            order = np.argsort(image_times)
            image_times = image_times[order]
            valid_image_names = [valid_image_names[j] for j in order]

            # Precompute relative image paths once per bag
            bag_rel_prefix = os.path.relpath(images_dir, PROCESSED_DIR)
            rel_image_paths = [os.path.join(bag_rel_prefix, fn) for fn in valid_image_names]

            cuts = _load_bag_cuts(bag_name, raw_bag_path)

            hist_interval = 1.0 / history_rate
            fut_interval = 1.0 / future_rate
            num_hist = int(round(history_duration * history_rate))
            num_fut = int(round(future_duration * future_rate))
            if num_fut < 1:
                num_fut = 1

            for curr_idx, curr_t in enumerate(image_times):
                if _is_time_cut(curr_t, cuts):
                    continue

                history_images = []
                valid_sample = True

                for k in range(num_hist, 0, -1):
                    target_t = curr_t - k * hist_interval
                    if target_t < image_times[0]:
                        # Pad pre-start history with the oldest available frame
                        idx = 0
                    else:
                        idx = _find_nearest_idx(image_times, target_t)
                        closest_t = image_times[idx]
                        if abs(closest_t - target_t) > 0.1 or _interval_hits_cut(closest_t, curr_t, cuts):
                            valid_sample = False
                            break
                    history_images.append(rel_image_paths[idx])

                if not valid_sample:
                    continue

                future_actions = []
                future_images = []

                for k in range(1, num_fut + 1):
                    target_t = curr_t + k * fut_interval
                    if _interval_hits_cut(curr_t, target_t, cuts):
                        valid_sample = False
                        break

                    t_idx = _find_nearest_idx(telemetry_times, target_t)
                    if t_idx < 0 or abs(telemetry_times[t_idx] - target_t) > 0.1:
                        valid_sample = False
                        break
                    entry = telemetry[t_idx]
                    future_actions.append([entry['curvature'], entry['velocity']])

                    img_idx = _find_nearest_idx(image_times, target_t)
                    if img_idx < 0 or abs(image_times[img_idx] - target_t) > 0.1:
                        valid_sample = False
                        break
                    future_images.append(rel_image_paths[img_idx])

                if not valid_sample:
                    continue

                samples.append({
                    "bag": bag_name,
                    "timestamp": float(curr_t),
                    "current_image": rel_image_paths[curr_idx],
                    "history_images": history_images,
                    "future_actions": future_actions,
                    "future_images": future_images,
                })

        output_file = _safe_join(DATASETS_DIR, f"{dataset_name}.json")
        if output_file is None:
            raise ValueError(f"Invalid dataset name: {dataset_name}")

        meta = {
            "root_dir": PROCESSED_DIR,
            "dataset_name": dataset_name,
            "source_bags": [b['bag_name'] for b in selected_bags],
            "parameters": {
                "history_rate": history_rate,
                "history_duration": history_duration,
                "future_rate": future_rate,
                "future_duration": future_duration,
                "width": processing_options.get('width'),
                "height": processing_options.get('height'),
                "channels": processing_options.get('channels'),
                "options": processing_options,
            },
            "samples": samples,
        }

        with open(output_file, 'w') as f:
            json.dump(meta, f, separators=(',', ':'))

        _invalidate_stats_caches(dataset_name)
        _datasets_summary_cache.pop(f"{dataset_name}.json", None)

        generation_jobs[job_id]['status'] = 'done'
        generation_jobs[job_id]['progress'] = 100.0
        generation_jobs[job_id]['current'] = total_bags
        generation_jobs[job_id]['file'] = output_file
        generation_jobs[job_id]['count'] = len(samples)

    except Exception as e:
        print(f"Generation error: {e}")
        generation_jobs[job_id]['status'] = 'error'
        generation_jobs[job_id]['error'] = str(e)


@app.route('/api/generate_dataset', methods=['POST'])
def generate_dataset():
    data = request.json or {}
    selected_bags = data.get('selected_bags', [])
    dataset_name = data.get('dataset_name', 'dataset')

    if not _is_safe_name(dataset_name):
        return jsonify({"error": "Invalid dataset name"}), 400
    if not selected_bags:
        return jsonify({"error": "No bags selected"}), 400

    try:
        history_rate = float(data.get('history_rate', 5.0))
        history_duration = float(data.get('history_duration', 2.0))
        future_rate = float(data.get('future_rate', 5.0))
        future_duration = float(data.get('future_duration', 1.0))
    except (TypeError, ValueError):
        return jsonify({"error": "Rates and durations must be numeric"}), 400

    if history_rate <= 0 or future_rate <= 0 or history_duration < 0 or future_duration <= 0:
        return jsonify({"error": "Rates and future duration must be positive (history duration >= 0)"}), 400

    processing_options = data.get('processing_options', {})
    job_id = str(uuid.uuid4())
    generation_jobs[job_id] = {
        'status': 'running',
        'progress': 0,
        'current': 0,
        'total': len(selected_bags),
    }

    thread = threading.Thread(
        target=generate_dataset_thread,
        args=(job_id, selected_bags, dataset_name, history_rate, history_duration, future_rate, future_duration, processing_options),
    )
    thread.daemon = True
    thread.start()

    return jsonify({"job_id": job_id})


@app.route('/api/generation_status/<job_id>')
def generation_status(job_id):
    if job_id not in generation_jobs:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(generation_jobs[job_id])


@app.route('/api/datasets')
def list_datasets():
    if not os.path.exists(DATASETS_DIR):
        return jsonify([])

    files = [
        f for f in os.listdir(DATASETS_DIR)
        if f.endswith('.json') and not f.endswith('_stats.json')
    ]
    files.sort(key=lambda x: os.path.getmtime(os.path.join(DATASETS_DIR, x)), reverse=True)

    datasets = []
    seen = set()
    for f in files:
        seen.add(f)
        fpath = os.path.join(DATASETS_DIR, f)
        try:
            st = os.stat(fpath)
            cached = _datasets_summary_cache.get(f)
            if cached and cached[0] == st.st_mtime and cached[1] == st.st_size:
                datasets.append(cached[2])
                continue
            with open(fpath, 'r') as file:
                data = json.load(file)
            if 'dataset_name' in data:
                summary = {
                    "dataset_name": data['dataset_name'],
                    "source_bags": data.get('source_bags', []),
                    "samples_count": len(data.get('samples', [])),
                    "parameters": data.get('parameters', {}),
                }
                _datasets_summary_cache[f] = (st.st_mtime, st.st_size, summary)
                datasets.append(summary)
        except Exception as e:
            print(f"Warning: failed reading dataset {f}: {e}")

    for stale in set(_datasets_summary_cache.keys()) - seen:
        _datasets_summary_cache.pop(stale, None)

    return jsonify(datasets)


@app.route('/api/dataset/<name>', methods=['GET', 'DELETE'])
def handle_dataset(name):
    path = _safe_join(DATASETS_DIR, f"{name}.json")
    if path is None:
        return jsonify({"error": "Invalid dataset name"}), 400

    if request.method == 'DELETE':
        if not os.path.exists(path):
            return jsonify({"error": "Dataset not found"}), 404
        try:
            os.remove(path)
            _invalidate_stats_caches(name)
            _datasets_summary_cache.pop(f"{name}.json", None)
            return jsonify({"status": "success"})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    if not os.path.exists(path):
        return jsonify({"error": "Dataset not found"}), 404

    with open(path, 'r') as f:
        data = json.load(f)
    return jsonify(data)


@app.route('/api/processed_file/<path:filepath>')
def serve_processed_file(filepath):
    base_abs = os.path.abspath(PROCESSED_DIR)
    full_path = os.path.abspath(os.path.join(base_abs, filepath))
    if not full_path.startswith(base_abs + os.sep):
        return "Access denied", 403
    if not os.path.exists(full_path):
        return "File not found", 404
    return send_file(full_path)


@app.route('/api/experiments')
def list_experiments():
    experiments_dir = os.path.join(DATA_DIR, 'experiments')
    if not os.path.exists(experiments_dir):
        return jsonify([])

    experiments = [
        d for d in os.listdir(experiments_dir)
        if os.path.isdir(os.path.join(experiments_dir, d))
    ]
    experiments.sort(key=lambda x: os.path.getctime(os.path.join(experiments_dir, x)), reverse=True)

    experiment_data = []
    for exp in experiments:
        exp_path = os.path.join(experiments_dir, exp)
        models_path = os.path.join(exp_path, 'models')
        has_onnx = os.path.exists(os.path.join(models_path, 'best_model.onnx'))
        training_meta_path = os.path.join(models_path, 'training_metadata.json')

        meta = {}
        if os.path.exists(training_meta_path):
            try:
                with open(training_meta_path, 'r') as f:
                    meta = json.load(f)
            except Exception:
                pass

        experiment_data.append({
            'name': exp,
            'has_onnx': has_onnx,
            'metadata': meta,
        })

    return jsonify(experiment_data)


@app.route('/api/convert_onnx', methods=['POST'])
def convert_to_onnx():
    data = request.json or {}
    experiment_name = data.get('experiment_name')
    if not _is_safe_name(experiment_name):
        return jsonify({'error': 'Valid experiment_name required'}), 400

    try:
        output_path = export_to_onnx(experiment_name=experiment_name)
        onnx_meta_path = os.path.splitext(output_path)[0] + '_onnx_metadata.json'
        onnx_meta = {}
        if os.path.exists(onnx_meta_path):
            with open(onnx_meta_path, 'r') as f:
                onnx_meta = json.load(f)
        return jsonify({
            'success': True,
            'output': f"Model exported to {output_path}",
            'opset_version': onnx_meta.get('opset_version'),
            'parity_max_abs_diff': onnx_meta.get('parity_max_abs_diff'),
            'cpu_latency_ms': onnx_meta.get('cpu_latency_ms'),
        })
    except FileNotFoundError as e:
        return jsonify({'error': str(e)}), 404
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/inference', methods=['POST'])
def run_inference():
    data = request.json or {}
    experiment_name = data.get('experiment_name')
    dataset_name = data.get('dataset_name')
    split = data.get('split', 'val')

    if not _is_safe_name(experiment_name) or not _is_safe_name(dataset_name):
        return jsonify({'error': 'Valid experiment_name and dataset_name required'}), 400

    experiments_dir = os.path.join(DATA_DIR, 'experiments')
    exp_path = _safe_join(experiments_dir, experiment_name)
    models_path = os.path.join(exp_path, 'models')
    onnx_path = os.path.join(models_path, 'best_model.onnx')
    pth_path = os.path.join(models_path, 'best_model.pth')
    training_meta_path = os.path.join(models_path, 'training_metadata.json')

    dataset_meta_file = _safe_join(DATASETS_DIR, f"{dataset_name}.json")
    if not os.path.exists(dataset_meta_file):
        return jsonify({'error': 'Dataset not found'}), 404
    if not os.path.exists(training_meta_path):
        return jsonify({'error': 'Training metadata not found'}), 404

    with open(training_meta_path, 'r') as f:
        train_meta = json.load(f)

    # Match the exact split strategy the checkpoint was trained with
    # (legacy checkpoints without split_strategy used 'random')
    split_strategy = train_meta.get('split_strategy', 'random')
    seed = int(train_meta.get('seed', 42))

    mean = train_meta.get('mean')
    std = train_meta.get('std')
    act_mean = train_meta.get('action_mean')
    act_std = train_meta.get('action_std')
    target_curvature_std = train_meta.get('target_curvature_std')
    oversample = train_meta.get('oversample', False)

    mean_np = None
    std_np = None
    act_mean_np = None
    act_std_np = None
    mean_tensor = None
    std_tensor = None

    if mean is not None and std is not None:
        mean_np = np.array(mean, dtype=np.float32).reshape(1, 1, -1, 1, 1)
        raw_std = np.array(std, dtype=np.float32).reshape(1, 1, -1, 1, 1)
        std_np = np.where(raw_std < 1e-6, 1.0, raw_std)

    if act_mean is not None and act_std is not None:
        act_mean_np = np.array(act_mean, dtype=np.float32).reshape(1, 1, 2)
        act_std_np = np.array(act_std, dtype=np.float32).reshape(1, 1, 2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        use_onnx = os.path.exists(onnx_path)
        backend_name = 'onnx' if use_onnx else 'pytorch'
        loader = get_dataloader(
            dataset_meta_file,
            split=split,
            batch_size=32,
            shuffle=False,
            num_workers=0,
            pin_memory=False,
            prefetch_factor=None,
            persistent_workers=False,
            split_strategy=split_strategy,
            seed=seed,
            augment=False,
            cache_images=False,
        )

        all_preds = []
        all_gt = []

        if use_onnx:
            print(f"Running Inference using ONNX: {onnx_path}")
            ort_session = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
            input_name = ort_session.get_inputs()[0].name
            input_rank = len(ort_session.get_inputs()[0].shape)

            for batch in loader:
                images = batch['image'].numpy()
                actions = batch['action'].numpy()

                if mean_np is not None:
                    images = (images - mean_np) / std_np

                if input_rank == 5:
                    ort_input = images.astype(np.float32)
                else:
                    B, T, C, H, W = images.shape
                    ort_input = images.reshape(B, T * C, H, W).astype(np.float32)

                outputs = ort_session.run(None, {input_name: ort_input})[0]
                if act_mean_np is not None:
                    outputs = outputs * act_std_np + act_mean_np

                all_preds.append(outputs)
                all_gt.append(actions)
        else:
            print(f"Running Inference using PyTorch: {pth_path}")
            if not os.path.exists(pth_path):
                return jsonify({'error': 'Model file not found'}), 404

            model_type = train_meta.get('model_type') or train_meta.get('model', 'cnn')
            raw_pool = train_meta.get('spatial_pool')
            spatial_pool = tuple(int(v) for v in raw_pool) if raw_pool is not None else (1, 1)
            model = None

            with torch.no_grad():
                for batch in loader:
                    images = batch['image'].to(device)
                    actions = batch['action'].to(device)

                    if model is None:
                        B, T, C, H, W = images.shape
                        output_steps = actions.shape[1]
                        dropout = train_meta.get('dropout', 0.1)

                        if mean_np is not None:
                            mean_tensor = torch.tensor(mean_np, device=device)
                            std_tensor = torch.tensor(std_np, device=device)

                        if model_type == 'cnn':
                            model = CNN(T * C, output_steps, dropout=dropout, spatial_pool=spatial_pool)
                        elif model_type == 'mlp':
                            model = MLP(T * C, output_steps, dropout=dropout)
                        elif model_type == 'transformer':
                            model = Transformer(C, output_steps, dropout=dropout, spatial_pool=spatial_pool)
                        else:
                            return jsonify({'error': f'Unknown model type {model_type}'}), 500

                        model.load_state_dict(torch.load(pth_path, map_location=device, weights_only=True))
                        model.to(device)
                        model.eval()

                    if mean_tensor is not None:
                        images = (images - mean_tensor) / std_tensor

                    outputs = model(images).cpu().numpy()
                    if act_mean_np is not None:
                        outputs = outputs * act_std_np + act_mean_np

                    all_preds.append(outputs)
                    all_gt.append(actions.cpu().numpy())

        if not all_preds:
            return jsonify({'error': f'No data in split "{split}" (strategy={split_strategy})'}), 400

        preds_flat = np.concatenate(all_preds, axis=0)
        gt_flat = np.concatenate(all_gt, axis=0)

        metrics = compute_regression_metrics(preds_flat, gt_flat)
        # Convert NaN to None for clean JSON
        for k, v in list(metrics.items()):
            if isinstance(v, float) and not math.isfinite(v):
                metrics[k] = None

        preds_flat_2d = preds_flat.reshape(-1, 2)
        gt_flat_2d = gt_flat.reshape(-1, 2)

        total_samples = gt_flat.shape[0]
        ds = loader.dataset
        samples_data = []
        for i in range(total_samples):
            samples_data.append({
                'image': ds.samples[i]['current_image'],
                'gt': gt_flat[i].tolist(),
                'pred': preds_flat[i].tolist(),
            })

        return jsonify({
            'predictions': {
                'curvatures': preds_flat_2d[:, 0].tolist(),
                'velocities': preds_flat_2d[:, 1].tolist(),
            },
            'ground_truth': {
                'curvatures': gt_flat_2d[:, 0].tolist(),
                'velocities': gt_flat_2d[:, 1].tolist(),
            },
            'samples': samples_data,
            'metrics': metrics,
            'metadata': {
                'target_curvature_std': target_curvature_std,
                'oversample': oversample,
                'backend': backend_name,
                'split': split,
                'split_strategy': split_strategy,
                'num_samples': int(total_samples),
            },
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


def main():
    rclpy.init()
    debug = os.environ.get('FLASK_DEBUG', '').lower() in ('1', 'true', 'yes')
    app.run(host='0.0.0.0', port=5000, debug=debug)


if __name__ == '__main__':
    main()
