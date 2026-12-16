import os
import json
import glob
import rclpy
from flask import Flask, render_template, jsonify, request, send_file
from rosbag2_py import SequentialReader, StorageOptions, ConverterOptions, StorageFilter
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from sensor_msgs.msg import Image, CompressedImage, Joy
from cv_bridge import CvBridge
import cv2
import numpy as np
import io
import re
import math
from ament_index_python.packages import get_package_share_directory
import sys
import subprocess
import yaml
import torch
import torch.onnx
import onnxruntime as ort
from torch.utils.data import DataLoader
# Add src to path to import local modules
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
# Ensure dataloader and models can be imported - assume they are in ../src
# We need to make sure the relative path is correct. 
# app.py is in .../webapp/app.py. ../src is .../webapp/../src = .../src.
# In src/, we have dataloader.py and models.py.
# So this append should work if executed from app.py.

from dataloader import get_dataloader, AVDataset
from models import CNN, MLP, Transformer, CNNOnnx, MLPOnnx, TransformerOnnx


import threading
import uuid
import time

package_share_directory = get_package_share_directory('av_imitation')
template_dir = os.path.join(package_share_directory, 'webapp', 'templates')
static_dir = os.path.join(package_share_directory, 'webapp', 'static')

app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)

DATA_DIR = '/data' if os.path.exists('/data') else os.path.expanduser('~/roboracer_ws/data')
BAG_DIR = os.path.join(DATA_DIR, 'rosbags')
PROCESSED_DIR = os.path.join(DATA_DIR, 'rosbags_processed')
DATASETS_DIR = os.path.join(PROCESSED_DIR, "datasets")
if not os.path.exists(DATASETS_DIR):
    os.makedirs(DATASETS_DIR)
bridge = CvBridge()

from av_imitation.src.image_processor import ImageProcessor
processor = ImageProcessor()

def get_bag_info(bag_path):
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    try:
        reader.open(storage_options, converter_options)
        metadata = reader.get_metadata()
        image_count = 0
        for t in metadata.topics_with_message_count:
            if 'image' in t.topic_metadata.name:
                image_count += t.message_count

        return {
            "duration": metadata.duration.nanoseconds / 1e9,
            "start_time": metadata.starting_time.nanoseconds / 1e9,
            "message_count": metadata.message_count,
            "image_count": image_count,
            "topics": [t.topic_metadata.name for t in metadata.topics_with_message_count]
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
        os.makedirs(BAG_DIR)
    
    for item in os.listdir(BAG_DIR):
        path = os.path.join(BAG_DIR, item)
        if os.path.isdir(path):
            if glob.glob(os.path.join(path, "*.db3")) or glob.glob(os.path.join(path, "*.mcap")):
                # Get metadata if available
                meta_path = os.path.join(PROCESSED_DIR, f"{item}.json")
                bag_data = {
                    "name": item,
                    "description": "",
                    "cuts": [],
                    "duration": 0
                }
                
                if os.path.exists(meta_path):
                    try:
                        with open(meta_path, 'r') as f:
                            user_meta = json.load(f)
                            bag_data.update(user_meta)
                    except:
                        pass
                
                # If duration or start_time is missing, try to read metadata.yaml
                if bag_data["duration"] == 0 or "start_time" not in bag_data:
                    try:
                        import yaml

                        meta_yaml_path = os.path.join(path, "metadata.yaml")
                        if os.path.exists(meta_yaml_path):
                            with open(meta_yaml_path, 'r') as f:
                                meta_yaml = yaml.safe_load(f)
                                # Structure: rosbag2_bagfile_information: duration: nanoseconds: ...
                                duration_ns = meta_yaml['rosbag2_bagfile_information']['duration']['nanoseconds']
                                start_time_ns = meta_yaml['rosbag2_bagfile_information']['starting_time']['nanoseconds_since_epoch']
                                
                                if bag_data["duration"] == 0:
                                    bag_data["duration"] = duration_ns / 1e9
                                if "start_time" not in bag_data:
                                    bag_data["start_time"] = start_time_ns / 1e9
                                    
                                # Extract image count
                                image_count = 0
                                topics = meta_yaml['rosbag2_bagfile_information']['topics_with_message_count']
                                for t in topics:
                                    if 'image' in t['topic_metadata']['name']:
                                        image_count += t['message_count']
                                bag_data["image_count"] = image_count
                    except Exception as e:
                        print(f"Error reading metadata.yaml for {item}: {e}")

                # If cuts are missing, generate them and cache them
                if not bag_data["cuts"]:
                     # Only generate if we have a valid bag path
                     try:
                         cuts = generate_default_cuts(path)
                         if cuts:
                             bag_data["cuts"] = cuts
                             # Cache it immediately
                             if not os.path.exists(PROCESSED_DIR):
                                 os.makedirs(PROCESSED_DIR)
                             with open(meta_path, 'w') as f:
                                 json.dump(bag_data, f, indent=2)
                     except Exception as e:
                         print(f"Error generating default cuts for {item}: {e}")
                
                bags.append(bag_data)
                
    # Sort bags by start_time descending (most recent first)
    # If start_time is missing (0), it will be at the end (or beginning depending on logic, let's assume 0 is old)
    bags.sort(key=lambda x: x.get("start_time", 0), reverse=True)
    
    return jsonify(bags)

@app.route('/api/bag/<bag_name>', methods=['DELETE'])
def delete_bag(bag_name):
    bag_path = os.path.join(BAG_DIR, bag_name)
    meta_path = os.path.join(PROCESSED_DIR, f"{bag_name}.json")
    
    try:
        if os.path.exists(bag_path):
            import shutil
            shutil.rmtree(bag_path)
            
        if os.path.exists(meta_path):
            os.remove(meta_path)
            
        return jsonify({"status": "success"})
    except Exception as e:
        print(f"Error deleting bag {bag_name}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/bag/<bag_name>/info')
def bag_info(bag_name):
    bag_path = os.path.join(BAG_DIR, bag_name)
    info = get_bag_info(bag_path)
    
    # Also check for existing metadata
    meta_path = os.path.join(PROCESSED_DIR, f"{bag_name}.json")
    user_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            user_meta = json.load(f)
    else:
        # Generate default cuts based on joystick L1 button
        # L1 is usually button 4. If NOT held (0), it's a cut.
        # We need to scan the bag for this.
        cuts = generate_default_cuts(bag_path)
        if cuts:
            user_meta["cuts"] = cuts
            
    # Check for telemetry data
    telemetry_path = os.path.join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
    telemetry = []
    if os.path.exists(telemetry_path):
        try:
             with open(telemetry_path, 'r') as f:
                 telemetry = json.load(f)
             
             # Check for staleness (zeros where there should be values)
             for e in telemetry[::20]: # Check sample
                 if e.get('velocity', 0) == 0 and abs(e.get('throttle', 0)) > 0.1:
                     print(f"Detected stale telemetry for {bag_name} (zero velocity). Regenerating.")
                     telemetry = [] # Force regen
                     break
        except:
             pass

    if not telemetry: # Regenerate if empty or stale
        # Extract telemetry if not found
        telemetry = extract_telemetry(bag_path)
        if telemetry:
             if not os.path.exists(PROCESSED_DIR):
                 os.makedirs(PROCESSED_DIR)
             with open(telemetry_path, 'w') as f:
                 json.dump(telemetry, f)

    return jsonify({"info": info, "user_meta": user_meta, "telemetry": telemetry})

from amrl_msgs.msg import AckermannCurvatureDriveMsg
from av_imitation.src.vesc_utils import load_vesc_config, calculate_steering, calculate_curvature
def extract_telemetry(bag_path):
    # --- Load Configuration ---
    config_data = load_vesc_config()

    joystick_mode = config_data.get('joystick_mode', 'both')
    normal_speed = float(config_data.get('joystick_normal_speed', 1.0))
    turbo_speed = float(config_data.get('joystick_turbo_speed', 2.0))

    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    try:
        reader.open(storage_options, converter_options)
    except Exception as e:
        print(f"Error opening bag for telemetry: {e}")
        return []

    metadata = reader.get_metadata()
    joy_topic = None
    # We IGNORE ackermann_topic now
    
    for t in metadata.topics_with_message_count:
        if 'joy' in t.topic_metadata.name:
            joy_topic = t.topic_metadata.name
            
    if not joy_topic:
        return []

    topics_to_filter = [joy_topic]

    storage_filter = StorageFilter(topics=topics_to_filter)
    reader.set_filter(storage_filter)

    telemetry = []
    joy_msg_type = get_message('sensor_msgs/msg/Joy')
    
    # State
    current_state = {
        "steer": 0.0,
        "throttle": 0.0,
        "l1": False,
        "l2": 0.0,
        "velocity": 0.0,
        "curvature": 0.0
    }
    
    while reader.has_next():
        (topic, data, t) = reader.read_next()
        t_sec = (t - metadata.starting_time.nanoseconds) / 1e9
        
        updated = False
        
        if topic == joy_topic:
            msg = deserialize_message(data, joy_msg_type)
            if len(msg.axes) > 0: current_state["steer"] = msg.axes[0]
            if len(msg.axes) > 4: current_state["throttle"] = -msg.axes[4]
            if len(msg.axes) > 2: current_state["l2"] = msg.axes[2]
            if len(msg.buttons) > 4: current_state["l1"] = bool(msg.buttons[4])
            
            # --- VESC Logic Reconstruction ---
            turbo = False
            if len(msg.axes) > 2 and msg.axes[2] >= 0.9:
                turbo = True
                
            current_max_speed = turbo_speed if turbo else normal_speed
            
            steer_input = 0.0
            drive_input = 0.0
            
            # Default to 'both' checks
            if joystick_mode == 'left':
                if len(msg.axes) > 1:
                    steer_input = -msg.axes[0]
                    drive_input = -msg.axes[1]
            elif joystick_mode == 'right':
                if len(msg.axes) > 4:
                    steer_input = -msg.axes[3]
                    drive_input = -msg.axes[4]
            else: # 'both' (default)
                if len(msg.axes) > 4:
                    steer_input = -msg.axes[0]
                    drive_input = -msg.axes[4]
            
            # Calculate final commands
            v = drive_input * current_max_speed
            
            # Bezier steering
            steering_angle = calculate_steering(steer_input, config_data)
            c = calculate_curvature(steering_angle, config_data)
            
            current_state["velocity"] = v
            current_state["curvature"] = c
            
            updated = True
            
        if updated:
            # Append a copy of current state
            entry = current_state.copy()
            entry["time"] = t_sec
            telemetry.append(entry)
            
    return telemetry

def generate_default_cuts(bag_path):
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    try:
        reader.open(storage_options, converter_options)
    except Exception as e:
        print(f"Error opening bag for cuts: {e}")
        return []

    # Filter for joystick topic
    # We assume topic is /joystick or /bluetooth_teleop/joy
    # Let's check topics first
    metadata = reader.get_metadata()
    joy_topic = None
    for t in metadata.topics_with_message_count:
        if 'joy' in t.topic_metadata.name:
            joy_topic = t.topic_metadata.name
            break
    
    if not joy_topic:
        return []

    storage_filter = StorageFilter(topics=[joy_topic])
    reader.set_filter(storage_filter)

    cuts = []
    current_cut_start = None
    
    # We need to track time to close the last cut
    last_time = 0
    start_time = metadata.starting_time.nanoseconds / 1e9
    
    # If the bag starts and L1 is NOT held, we start a cut at 0 (relative)
    # But we don't know the state until the first message.
    # Let's assume it's NOT held at start.
    current_cut_start = 0.0
    
    msg_type = get_message('sensor_msgs/msg/Joy')
    
    while reader.has_next():
        (topic, data, t) = reader.read_next()
        t_sec = (t - metadata.starting_time.nanoseconds) / 1e9
        last_time = t_sec
        
        if topic == joy_topic:
            msg = deserialize_message(data, msg_type)
            # Check button 4 (L1)
            # Ensure we have enough buttons
            if len(msg.buttons) > 4:
                l1_pressed = msg.buttons[4] == 1
                
                if l1_pressed:
                    # If L1 is pressed, we are "recording".
                    # If we were in a cut, close it.
                    if current_cut_start is not None:
                        cuts.append({"start": current_cut_start, "end": t_sec})
                        current_cut_start = None
                else:
                    # L1 not pressed. We should be in a cut.
                    if current_cut_start is None:
                        current_cut_start = t_sec
    
    # If we ended with a cut open, close it at the end
    if current_cut_start is not None:
        # If last_time is 0 (no messages?), use duration if possible, or just 0
        if last_time == 0:
             last_time = metadata.duration.nanoseconds / 1e9
        cuts.append({"start": current_cut_start, "end": last_time})
        
    return cuts

@app.route('/api/bag/<bag_name>/frame/<float:timestamp>')
def get_frame(bag_name, timestamp):
    bag_path = os.path.join(BAG_DIR, bag_name)
    cv_img = get_cv_image_from_bag(bag_path, timestamp)
    
    if cv_img is not None:
        _, buffer = cv2.imencode('.jpg', cv_img)
        return send_file(io.BytesIO(buffer), mimetype='image/jpeg')
    
    return "Frame not found", 404

def get_cv_image_from_bag(bag_path, timestamp):
    # This is inefficient for random access, but simple for now.
    # A better approach would be to index the bag or use a persistent reader with seek if possible.
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    try:
        reader.open(storage_options, converter_options)
    except Exception as e:
        print(f"Error opening bag: {e}")
        return None
    
    metadata = reader.get_metadata()
    start_time_ns = metadata.starting_time.nanoseconds
    target_ns = start_time_ns + int(timestamp * 1e9)
    
    try:
        reader.seek(target_ns)
    except Exception as e:
        print(f"Seek failed: {e}")
        pass

    while reader.has_next():
        (topic, data, t) = reader.read_next()
        
        if t >= target_ns:
            if 'image' in topic:
                msg_type = get_message('sensor_msgs/msg/Image')
                if 'compressed' in topic:
                     msg_type = get_message('sensor_msgs/msg/CompressedImage')
                
                try:
                    msg = deserialize_message(data, msg_type)
                    
                    cv_img = None
                    if isinstance(msg, Image):
                        cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                    elif isinstance(msg, CompressedImage):
                        np_arr = np.frombuffer(msg.data, np.uint8)
                        cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    
                    return cv_img
                except Exception as e:
                    print(f"Error decoding image: {e}")
            
            # If we went too far past (e.g. 0.5s), stop
            if t > target_ns + 5e8:
                break
                
    return None

@app.route('/api/preview_processing', methods=['POST'])
def preview_processing():
    data = request.json
    bag_name = data.get('bag_name')
    timestamp = data.get('timestamp')
    options = data.get('options', {})
    
    if not bag_name or not isinstance(bag_name, str) or timestamp is None:
        return jsonify({"error": "Bag name (string) and timestamp required"}), 400
        
    bag_path = os.path.join(BAG_DIR, bag_name)
    cv_img = get_cv_image_from_bag(bag_path, timestamp)
    
    if cv_img is None:
        return jsonify({"error": "Frame not found"}), 404
        
    try:
        processed_img = processor.process(cv_img, options)
        _, buffer = cv2.imencode('.jpg', processed_img)
        return send_file(io.BytesIO(buffer), mimetype='image/jpeg')
    except Exception as e:
        print(f"Error processing preview: {e}")
        return jsonify({"error": str(e)}), 500

import struct

@app.route('/api/bag/<bag_name>/stream_frames')
def stream_frames(bag_name):
    bag_path = os.path.join(BAG_DIR, bag_name)
    
    def generate():
        reader = SequentialReader()
        storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
        converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
        
        try:
            reader.open(storage_options, converter_options)
        except Exception as e:
            print(f"Error opening bag for stream: {e}")
            return

        metadata = reader.get_metadata()
        start_time_ns = metadata.starting_time.nanoseconds
        
        # Filter for image topics
        image_topics = []
        total_frames = 0
        for t in metadata.topics_with_message_count:
            if 'image' in t.topic_metadata.name:
                image_topics.append(t.topic_metadata.name)
                total_frames += t.message_count
        
        if not image_topics:
            return

        # Send total frames as header (uint32)
        yield struct.pack('<I', total_frames)

        storage_filter = StorageFilter(topics=image_topics)
        reader.set_filter(storage_filter)
        
        msg_type_image = get_message('sensor_msgs/msg/Image')
        msg_type_compressed = get_message('sensor_msgs/msg/CompressedImage')

        while reader.has_next():
            (topic, data, t) = reader.read_next()
            t_sec = (t - start_time_ns) / 1e9
            
            try:
                jpeg_data = None
                
                if 'compressed' in topic:
                    msg = deserialize_message(data, msg_type_compressed)
                    # Already compressed? If it's jpeg, great. If png, maybe convert?
                    # Usually compressed is jpeg.
                    # Let's assume it's usable as is if format is jpeg
                    if 'jpeg' in msg.format or 'jpg' in msg.format:
                        jpeg_data = bytes(msg.data)
                    else:
                        # Decode and re-encode if not jpeg (e.g. png)
                        np_arr = np.frombuffer(msg.data, np.uint8)
                        cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                        if cv_img is not None:
                            _, buffer = cv2.imencode('.jpg', cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                            jpeg_data = buffer.tobytes()
                else:
                    msg = deserialize_message(data, msg_type_image)
                    cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                    if cv_img is not None:
                        # Resize for performance? 320x240 is small enough.
                        # Encode to jpeg
                        _, buffer = cv2.imencode('.jpg', cv_img, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                        jpeg_data = buffer.tobytes()
                
                if jpeg_data:
                    # Protocol: [timestamp(double)][size(uint32)][data]
                    header = struct.pack('<dI', t_sec, len(jpeg_data))
                    yield header + jpeg_data
                    
            except Exception as e:
                print(f"Error processing frame in stream: {e}")
                continue

    return app.response_class(generate(), mimetype='application/octet-stream')

@app.route('/api/bag/<bag_name>/metadata', methods=['POST'])
def save_metadata(bag_name):
    data = request.json
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)
    
    path = os.path.join(PROCESSED_DIR, f"{bag_name}.json")
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
        
    return jsonify({"status": "success"})

TAGS_FILE = os.path.join(PROCESSED_DIR, "tags.json")

@app.route('/api/tags', methods=['GET'])
def get_tags():
    if not os.path.exists(TAGS_FILE):
        return jsonify([])
    try:
        with open(TAGS_FILE, 'r') as f:
            tags = json.load(f)
        return jsonify(tags)
    except Exception as e:
        print(f"Error reading tags: {e}")
        return jsonify([])

@app.route('/api/tags', methods=['POST'])
def add_tags():
    data = request.json
    new_tags = data.get('tags', [])
    if isinstance(new_tags, str):
        new_tags = [new_tags]
        
    if not os.path.exists(PROCESSED_DIR):
        os.makedirs(PROCESSED_DIR)
        
    current_tags = []
    if os.path.exists(TAGS_FILE):
        try:
            with open(TAGS_FILE, 'r') as f:
                current_tags = json.load(f)
        except:
            pass
            
    # Add unique
    updated = False
    for tag in new_tags:
        if tag not in current_tags:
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
    dataset_path = os.path.join(DATASETS_DIR, f"{dataset_name}.json")
    if not os.path.exists(dataset_path):
        return jsonify({"error": "Dataset not found"}), 404
        
    try:
        with open(dataset_path, 'r') as f:
            data = json.load(f)
            
        velocities = []
        curvatures = []
        
        # sample some points if too many? No, 50k points is fine for modern browsers/backends
        for s in data.get('samples', []):
            for action in s.get('future_actions', []):
                curvatures.append(action[0])
                velocities.append(action[1])
                
        return jsonify({
            "velocities": velocities,
            "curvatures": curvatures,
            "count": len(velocities)
        })
    except Exception as e:
        print(f"Error reading stats: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/dataset/<dataset_name>/samples')
def get_dataset_samples(dataset_name):
    """
    Returns a simplified list of samples for timeline visualization.
    Pagination might be needed for huge datasets, but let's try sending all first.
    If it's too big (>10MB), we should slice. 
    47k samples * ~200 bytes = ~9MB. It's borderline but acceptable for a local tool.
    To be safe, let's limit to 1000 evenly spaced samples for the initial timeline view?
    The user asked for a timeline like the bag visualization. Bag viz uses *telemetry* which is lighter.
    Here we want to show *images*. We can't send 47k images.
    We send metadata, and frontend lazy loads images.
    """
    dataset_path = os.path.join(DATASETS_DIR, f"{dataset_name}.json")
    if not os.path.exists(dataset_path):
        return jsonify({"error": "Dataset not found"}), 404
        
    try:
        with open(dataset_path, 'r') as f:
            data = json.load(f)
            
        samples = []
        raw_samples = data.get('samples', [])
        
        # We return ALL samples so user can scroll through them.
        # But we strip heavy data like 'history_images' list to save BW.
        for i, s in enumerate(raw_samples):
            # Check if we have actions
            v, c = 0, 0
            if s.get('future_actions'):
                c, v = s['future_actions'][0] # Take immediate action
                
            samples.append({
                "index": i,
                "timestamp": s.get('timestamp'),
                "image": s.get('current_image'), # Relative path
                "velocity": v,
                "curvature": c
            })
                
        return jsonify(samples)
    except Exception as e:
        print(f"Error reading samples: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/dataset_image/<path:image_path>')
def get_dataset_image(image_path):
    # Image path is relative to rosbag_processed root usually, or absolute?
    # In dataset.json: "current_image": "gray/bagname/images/timestamp.jpg"
    # This is relative to PROCESSED_DIR usually? 
    # analyze_dataset.py had logic to fix paths.
    
    # Try relative to PROCESSED_DIR
    full_path = os.path.join(PROCESSED_DIR, image_path)
    if os.path.exists(full_path):
         return send_file(full_path)
         
    # Try absolute if it looks like one (security risk if exposed, but this is a local tool)
    if os.path.isabs(image_path) and os.path.exists(image_path):
        return send_file(image_path)
        
    return "Image not found", 404

# Global state for processing jobs
# Key: bag_name, Value: { "status": "running"|"done"|"error"|"cancelled", "progress": 0, "total": 0, "current": 0, "cancel_flag": False }
processing_jobs = {}

@app.route('/api/process_bag', methods=['POST'])
def process_bag():
    data = request.json
    bag_name = data.get('bag_name')
    options = data.get('options', {})
    
    if not bag_name or not isinstance(bag_name, str):
        return jsonify({"error": "Bag name required as string"}), 400
        
    bag_path = os.path.join(BAG_DIR, bag_name)
    if not os.path.exists(bag_path):
        return jsonify({"error": "Bag not found"}), 404
        
    # Determine output folder
    folder_name = processor.get_output_folder_name(options)
    output_dir = os.path.join(PROCESSED_DIR, folder_name, bag_name)
    images_dir = os.path.join(output_dir, "images")
    
    if not os.path.exists(images_dir):
        os.makedirs(images_dir)
        
    # Save options
    with open(os.path.join(output_dir, "options.json"), 'w') as f:
        json.dump(options, f, indent=2)
        
    # Initialize job state
    processing_jobs[bag_name] = {
        "status": "running",
        "progress": 0,
        "total": 0,
        "current": 0,
        "cancel_flag": False
    }
        
    # Run processing
    import threading
    thread = threading.Thread(target=run_processing, args=(bag_name, bag_path, images_dir, options))
    thread.start()
    
    return jsonify({"status": "started", "output_dir": output_dir})

@app.route('/api/check_processing', methods=['POST'])
def check_processing():
    data = request.json
    bag_name = data.get('bag_name')
    options = data.get('options', {})
    
    if not bag_name or not isinstance(bag_name, str):
        return jsonify({"error": "Bag name required as string"}), 400
        
    folder_name = processor.get_output_folder_name(options)
    output_dir = os.path.join(PROCESSED_DIR, folder_name, bag_name)
    images_dir = os.path.join(output_dir, "images")
    
    if os.path.exists(images_dir) and os.path.isdir(images_dir):
        # Get modification time of the directory
        mtime = os.path.getmtime(images_dir)
        return jsonify({
            "exists": True,
            "timestamp": mtime,
            "path": output_dir
        })
    else:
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
    """Load saved cuts from <bag>.json, falling back to L1 default cuts if absent."""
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
    """Return True if timestamp t_sec falls within any [start, end] cut interval."""
    for cut in cuts:
        start = cut.get('start')
        end = cut.get('end')
        if start is not None and end is not None and start <= t_sec <= end:
            return True
    return False


def run_processing(bag_name, bag_path, output_dir, options):
    print(f"Starting processing for {bag_path} with options {options}")
    cuts = _load_bag_cuts(bag_name, bag_path)
    if cuts:
        print(f"Applying {len(cuts)} cut interval(s) for {bag_name}")
    reader = SequentialReader()
    storage_options = StorageOptions(uri=bag_path, storage_id='sqlite3')
    converter_options = ConverterOptions(input_serialization_format='cdr', output_serialization_format='cdr')
    
    try:
        reader.open(storage_options, converter_options)
    except Exception as e:
        print(f"Error opening bag: {e}")
        processing_jobs[bag_name]['status'] = "error"
        processing_jobs[bag_name]['error'] = str(e)
        return

    metadata = reader.get_metadata()
    
    # Filter for image topics
    image_topics = []
    image_count = 0
    for t in metadata.topics_with_message_count:
        if 'image' in t.topic_metadata.name:
            image_topics.append(t.topic_metadata.name)
            image_count += t.message_count
            
    if not image_topics:
        print("No image topics found")
        processing_jobs[bag_name]['status'] = "error"
        processing_jobs[bag_name]['error'] = "No image topics found"
        return
        
    processing_jobs[bag_name]['total'] = image_count
        
    storage_filter = StorageFilter(topics=image_topics)
    reader.set_filter(storage_filter)
    
    msg_type_image = get_message('sensor_msgs/msg/Image')
    msg_type_compressed = get_message('sensor_msgs/msg/CompressedImage')
    
    count = 0
    skipped_cuts = 0
    while reader.has_next():
        # Check cancellation
        if processing_jobs[bag_name]['cancel_flag']:
            print(f"Processing cancelled for {bag_name}")
            processing_jobs[bag_name]['status'] = "cancelled"
            return

        (topic, data, t) = reader.read_next()
        t_sec = (t - metadata.starting_time.nanoseconds) / 1e9
        if _is_time_cut(t_sec, cuts):
            skipped_cuts += 1
            processed_progress_count = count + skipped_cuts
            processing_jobs[bag_name]['current'] = processed_progress_count
            if image_count > 0:
                processing_jobs[bag_name]['progress'] = (processed_progress_count / image_count) * 100
            continue
        
        try:
            cv_img = None
            if 'compressed' in topic:
                msg = deserialize_message(data, msg_type_compressed)
                np_arr = np.frombuffer(msg.data, np.uint8)
                cv_img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            else:
                msg = deserialize_message(data, msg_type_image)
                cv_img = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
                
            if cv_img is not None:
                # Process
                processed_img = processor.process(cv_img, options)
                
                # Save
                filename = f"{t_sec:.6f}.jpg"
                cv2.imwrite(os.path.join(output_dir, filename), processed_img)
                count += 1
                
                # Update progress
                processing_jobs[bag_name]['current'] = count
                if image_count > 0:
                    processing_jobs[bag_name]['progress'] = (count / image_count) * 100
                
                if count % 100 == 0:
                    print(f"Processed {count} frames")
                    
        except Exception as e:
            print(f"Error processing frame: {e}")
            
    print(f"Finished processing {count} frames (skipped {skipped_cuts} cut frames)")
    
    # Regenerate telemetry
    try:
        print(f"Regenerating telemetry for {bag_name}...")
        telemetry = extract_telemetry(bag_path)
        telemetry_path = os.path.join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
        with open(telemetry_path, 'w') as f:
            json.dump(telemetry, f, indent=2)
        print(f"Telemetry saved to {telemetry_path}")
    except Exception as e:
        print(f"Error regenerating telemetry: {e}")
    
    # Force update mtime of the directory so "Processed on" updates
    try:
        images_dir = os.path.join(output_dir, "images")
        if os.path.exists(images_dir):
             os.utime(images_dir, None)
    except:
        pass
        
    processing_jobs[bag_name]['status'] = "done"
    processing_jobs[bag_name]['progress'] = 100

@app.route('/api/processed_bags')
def list_processed_bags():
    # Structure: PROCESSED_DIR / <options_name> / <bag_name> / images
    # We want to list unique processed bags available.
    # Actually, the user selects "processed bags".
    # A processed bag is defined by (Original Bag Name, Processing Options).
    # We can list them grouped by options or flat.
    # Let's return a list of objects: { bag_name, options_name, options, path }
    
    results = []
    if not os.path.exists(PROCESSED_DIR):
        return jsonify([])
        
    for options_name in os.listdir(PROCESSED_DIR):
        opt_path = os.path.join(PROCESSED_DIR, options_name)
        if not os.path.isdir(opt_path): continue
        
        for bag_name in os.listdir(opt_path):
            bag_path = os.path.join(opt_path, bag_name)
            if not os.path.isdir(bag_path): continue
            
            # Check for options.json
            options = {}
            try:
                with open(os.path.join(bag_path, "options.json"), 'r') as f:
                    options = json.load(f)
            except:
                pass
            
            # Find a thumbnail
            thumbnail_path = None
            images_dir = os.path.join(bag_path, "images")
            if os.path.exists(images_dir):
                # Get first jpg
                images = sorted([f for f in os.listdir(images_dir) if f.endswith('.jpg')])
                if images:
                    # Construct relative path for serving
                    # Route: /api/processed_file/<path>
                    # Filepath needs to be relative to PROCESSED_DIR
                    full_img_path = os.path.join(images_dir, images[0])
                    thumbnail_path = os.path.relpath(full_img_path, PROCESSED_DIR)

            results.append({
                "bag_name": bag_name,
                "options_name": options_name,
                "options": options,
                "path": bag_path,
                "thumbnail_path": thumbnail_path
            })
            
    return jsonify(results)

generation_jobs = {}

def generate_dataset_thread(job_id, selected_bags, dataset_name, history_rate, history_duration, future_rate, future_duration, processing_options):
    try:
        samples = []
        total_bags = len(selected_bags)
        
        for i, bag_info in enumerate(selected_bags):
            generation_jobs[job_id]['current'] = i
            generation_jobs[job_id]['total'] = total_bags
            generation_jobs[job_id]['progress'] = (i / total_bags) * 100
            
            bag_path = bag_info['path']
            bag_name = bag_info['bag_name']
            images_dir = os.path.join(bag_path, "images")
            
            # Load telemetry
            telemetry_path = os.path.join(PROCESSED_DIR, f"{bag_name}_telemetry.json")
            
            if os.path.exists(telemetry_path):
                with open(telemetry_path, 'r') as f:
                    telemetry = json.load(f)
                
                # Check staleness
                for e in telemetry[::20]:
                    if e.get('velocity', 0) == 0 and abs(e.get('throttle', 0)) > 0.1:
                         print(f"Stale telemetry during gen for {bag_name}. Regenerating.")
                         telemetry = []
                         break
            
            if not telemetry:
                 # Regenerate
                 raw_bag_path = os.path.join(BAG_DIR, bag_name)
                 if os.path.exists(raw_bag_path):
                      telemetry = extract_telemetry(raw_bag_path)
                 else:
                      print(f"Telemetry not found and raw bag missing for {bag_name}")
                      continue
                
            # Sort telemetry by time
            telemetry.sort(key=lambda x: x['time'])
            telemetry_times = np.array([x['time'] for x in telemetry])
            
            # Get available images
            image_files = sorted([f for f in os.listdir(images_dir) if f.endswith('.jpg')])
            
            # Parse timestamps from filenames
            image_times = []
            for f in image_files:
                try:
                    t = float(os.path.splitext(f)[0])
                    image_times.append(t)
                except:
                    pass
            
            image_times = np.array(image_times)
            
            # Load L1 / user-edited cuts for this bag so excluded intervals are omitted
            # even when cuts were modified after initial frame extraction.
            raw_bag_path = os.path.join(BAG_DIR, bag_name)
            cuts = _load_bag_cuts(bag_name, raw_bag_path)

            # Generate samples
            hist_interval = 1.0 / history_rate
            fut_interval = 1.0 / future_rate
            
            num_hist = int(history_duration * history_rate)
            num_fut = int(future_duration * future_rate)
            
            for curr_t in image_times:
                if _is_time_cut(curr_t, cuts):
                    continue
                # Current image
                curr_img_name = f"{curr_t:.6f}.jpg"
                
                # Find history images
                history_images = []
                valid_sample = True
                
                for k in range(num_hist, 0, -1):
                    target_t = curr_t - k * hist_interval
                    idx = (np.abs(image_times - target_t)).argmin()
                    closest_t = image_times[idx]
                    
                    if abs(closest_t - target_t) > 0.1:
                        # If target is before start of bag, use first image (oldest available)
                        if target_t < image_times[0]:
                           closest_t = image_times[0]
                        else:
                            valid_sample = False
                            break
                        
                    history_images.append(os.path.join(bag_path, "images", f"{closest_t:.6f}.jpg"))
                    
                if not valid_sample:
                    continue
                    
                # Find future actions and images
                future_actions = []
                future_images = []
                
                for k in range(1, num_fut + 1):
                    target_t = curr_t + k * fut_interval
                    if _is_time_cut(target_t, cuts):
                        valid_sample = False
                        break
                    
                    idx = (np.abs(telemetry_times - target_t)).argmin()
                    closest_t = telemetry_times[idx]
                    
                    if abs(closest_t - target_t) > 0.1:
                        valid_sample = False
                        break
                        
                    entry = telemetry[idx]
                    future_actions.append([entry['curvature'], entry['velocity']])
                    
                    img_idx = (np.abs(image_times - target_t)).argmin()
                    closest_img_t = image_times[img_idx]
                    if abs(closest_img_t - target_t) > 0.1:
                        valid_sample = False
                        break
                    
                    future_images.append(os.path.join(bag_path, "images", f"{closest_img_t:.6f}.jpg"))
                    
                if not valid_sample:
                    continue
                    
                # Add sample
                rel_curr = os.path.relpath(os.path.join(images_dir, curr_img_name), PROCESSED_DIR)
                rel_hist = [os.path.relpath(p, PROCESSED_DIR) for p in history_images]
                rel_fut = [os.path.relpath(p, PROCESSED_DIR) for p in future_images]
                
                samples.append({
                    "bag": bag_name,
                    "timestamp": curr_t,
                    "current_image": rel_curr,
                    "history_images": rel_hist,
                    "future_actions": future_actions,
                    "future_images": rel_fut
                })
                
        # Save metadata
        output_file = os.path.join(DATASETS_DIR, f"{dataset_name}.json")
        meta = {
            "root_dir": PROCESSED_DIR,
            "dataset_name": dataset_name,
            "source_bags": [b['bag_name'] for b in selected_bags], # Store source bags for duplicate checking
            "parameters": {
                "history_rate": history_rate,
                "history_duration": history_duration,
                "future_rate": future_rate,
                "future_duration": future_duration,
                "width": processing_options.get('width'),
                "height": processing_options.get('height'),
                "channels": processing_options.get('channels'),
                "options": processing_options
            },
            "samples": samples
        }
        
        with open(output_file, 'w') as f:
            json.dump(meta, f, indent=2)
            
        generation_jobs[job_id]['status'] = 'done'
        generation_jobs[job_id]['progress'] = 100
        generation_jobs[job_id]['file'] = output_file
        generation_jobs[job_id]['count'] = len(samples)
        
    except Exception as e:
        print(f"Generation error: {e}")
        generation_jobs[job_id]['status'] = 'error'
        generation_jobs[job_id]['error'] = str(e)

@app.route('/api/generate_dataset', methods=['POST'])
def generate_dataset():
    data = request.json
    selected_bags = data.get('selected_bags', [])
    dataset_name = data.get('dataset_name', 'dataset')
    
    history_rate = float(data.get('history_rate', 1.0))
    history_duration = float(data.get('history_duration', 1.0))
    future_rate = float(data.get('future_rate', 1.0))
    future_duration = float(data.get('future_duration', 1.0))
    
    processing_options = data.get('processing_options', {})

    if not selected_bags:
        return jsonify({"error": "No bags selected"}), 400
        
    job_id = str(uuid.uuid4())
    generation_jobs[job_id] = {
        'status': 'running',
        'progress': 0,
        'current': 0,
        'total': len(selected_bags)
    }
    
    thread = threading.Thread(target=generate_dataset_thread, args=(
        job_id, selected_bags, dataset_name, history_rate, history_duration, future_rate, future_duration, processing_options
    ))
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
        
    datasets = []
    # Get all json files
    files = [f for f in os.listdir(DATASETS_DIR) if f.endswith('.json')]
    
    # Sort by modification time (descending)
    files.sort(key=lambda x: os.path.getmtime(os.path.join(DATASETS_DIR, x)), reverse=True)
    
    for f in files:
        try:
            with open(os.path.join(DATASETS_DIR, f), 'r') as file:
                data = json.load(file)
                if 'dataset_name' in data:
                    datasets.append({
                        "dataset_name": data['dataset_name'],
                        "source_bags": data.get('source_bags', []),
                        "samples_count": len(data.get('samples', [])),
                        "parameters": data.get('parameters', {})
                    })
        except:
            pass
                
    return jsonify(datasets)

@app.route('/api/dataset/<name>', methods=['GET', 'DELETE'])
def handle_dataset(name):
    path = os.path.join(DATASETS_DIR, f"{name}.json")
    
    if request.method == 'DELETE':
        if not os.path.exists(path):
            return jsonify({"error": "Dataset not found"}), 404
        try:
            os.remove(path)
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
    # Serve file from PROCESSED_DIR
    # Security check: ensure it's within PROCESSED_DIR
    full_path = os.path.join(PROCESSED_DIR, filepath)
    if not os.path.abspath(full_path).startswith(os.path.abspath(PROCESSED_DIR)):
         return "Access denied", 403
         
    if not os.path.exists(full_path):
        return "File not found", 404
        
    return send_file(full_path)

@app.route('/api/experiments')
def list_experiments():
    experiments_dir = os.path.join(DATA_DIR, 'experiments')
    if not os.path.exists(experiments_dir):
        return jsonify([])
    experiments = [d for d in os.listdir(experiments_dir) if os.path.isdir(os.path.join(experiments_dir, d))]
    # Sort by creation date (newest first)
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
            except:
                pass
                
        experiment_data.append({
            'name': exp,
            'has_onnx': has_onnx,
            'metadata': meta
        })
        
    return jsonify(experiment_data)

@app.route('/api/convert_onnx', methods=['POST'])
def convert_to_onnx():
    data = request.json
    experiment_name = data.get('experiment_name')
    
    if not experiment_name:
        return jsonify({'error': 'Experiment name required'}), 400
        
    try:
        # Paths
        experiments_dir = os.path.join(DATA_DIR, 'experiments')
        exp_path = os.path.join(experiments_dir, experiment_name)
        if not os.path.exists(exp_path):
             return jsonify({'error': 'Experiment not found'}), 404
             
        models_path = os.path.join(exp_path, 'models')
        if not os.path.exists(models_path):
             models_path = exp_path # Fallback
             
        weights_path = os.path.join(models_path, 'best_model.pth')
        output_path = os.path.join(models_path, 'best_model.onnx')
        training_meta_path = os.path.join(models_path, 'training_metadata.json')
        
        if not os.path.exists(training_meta_path):
             # Try root
             training_meta_path = os.path.join(exp_path, 'training_metadata.json')
             
        if not os.path.exists(training_meta_path):
             return jsonify({'error': 'Training metadata not found'}), 404

        with open(training_meta_path, 'r') as f:
            meta = json.load(f)
            
        # Extract params
        model_type = meta.get('model_type') or meta.get('model', 'cnn')
        # Check inferred from name if missing
        if 'model' not in meta and 'model_type' not in meta:
             parts = experiment_name.split('_')
             if len(parts) >= 3 and parts[2] in ['cnn', 'mlp', 'transformer']:
                 model_type = parts[2]
        
        input_channels = meta.get('input_channels')
        output_steps = meta.get('output_steps', meta.get('future_frames'))
        history_frames = meta.get('history_frames')
        
        # If missing, try to load from dataset metadata
        if not input_channels or not output_steps or not history_frames:
             dataset_name = meta.get('dataset')
             if dataset_name:
                 dataset_dir = os.path.join(DATA_DIR, 'rosbags_processed/datasets')
                 ds_meta_path = os.path.join(dataset_dir, f"{dataset_name}.json")
                 if os.path.exists(ds_meta_path):
                     with open(ds_meta_path, 'r') as f:
                         ds_data = json.load(f)
                         ds_params = ds_data.get('parameters', {})
                         samples = ds_data.get('samples', [])
                         if samples:
                             s = samples[0]
                             n_history = len(s.get('history_images', []))
                             if not history_frames:
                                 history_frames = n_history + 1
                             if not input_channels:
                                 input_channels = 1 if ds_params.get('channels') == 'gray' else 3
                             if not output_steps:
                                 output_steps = len(s.get('future_actions', []))
        
        if not input_channels: input_channels = 3
        if not output_steps: output_steps = 10
        if not history_frames: history_frames = 1
        
        dropout = meta.get('dropout', 0.1)
        # Fix history_frames if it's 1 but we used N history images causing Channels to be large?
        # If input_channels > 3, we know history matches.
        
        # Instantiate Model
        # Logic from export_onnx.py
        model_input_channels = input_channels
        if model_type in ['cnn', 'mlp']:
             # CNN/MLP take flattened channels: (B, T*C, H, W)
             # input_channels from metadata is per-frame (C)
             # history_frames is T
             # So we must multiply them
             model_input_channels = input_channels * history_frames
        
        device = torch.device('cpu')
        
        model = None
        if model_type == 'cnn':
            model = CNN(model_input_channels, output_steps, dropout=dropout)
        elif model_type == 'mlp':
            model = MLP(model_input_channels, output_steps, dropout=dropout)
        elif model_type == 'transformer':
             model = Transformer(input_channels, output_steps, dropout=dropout)
             
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.eval()
        
        # Convert to Onnx Wrapper
        if model_type == 'cnn':
            model = CNNOnnx.from_cnn(model)
        elif model_type == 'mlp':
            model = MLPOnnx.from_mlp(model)
        elif model_type == 'transformer':
            model = TransformerOnnx.from_transformer(model)
            
        model.eval()
        
        # Dummy Input
        # (1, C, H, W)
        H = meta.get('input_height', 240)
        W = meta.get('input_width', 320)
        
        if model_type == 'transformer':
             # Transformer expects: (B, T, C, H, W)
             dummy_input = torch.randn(1, history_frames, input_channels, H, W)
        else:
             # CNN/MLP expects: (B, C_total, H, W)
             dummy_input = torch.randn(1, model_input_channels, H, W)
        
        # Export
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=11,
            do_constant_folding=True,
            input_names=['image'],
            output_names=['actions'],
            dynamic_axes={'image': {0: 'batch_size'}, 'actions': {0: 'batch_size'}}
        )
        
        # Save ONNX metadata
        onnx_meta = meta.copy()
        onnx_meta['exported_from'] = weights_path
        with open(output_path.replace('.onnx', '_onnx_metadata.json'), 'w') as f:
            json.dump(onnx_meta, f, indent=2)
            
        return jsonify({'success': True, 'output': f"Model exported to {output_path}"})
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/inference', methods=['POST'])
def run_inference():
    data = request.json
    experiment_name = data.get('experiment_name')
    dataset_name = data.get('dataset_name')
    split = data.get('split', 'val')
    
    if not experiment_name or not dataset_name:
        return jsonify({'error': 'Experiment and Dataset names required'}), 400
        
    # Paths
    experiments_dir = os.path.join(DATA_DIR, 'experiments')
    exp_path = os.path.join(experiments_dir, experiment_name)
    models_path = os.path.join(exp_path, 'models')
    onnx_path = os.path.join(models_path, 'best_model.onnx')
    pth_path = os.path.join(models_path, 'best_model.pth')
    training_meta_path = os.path.join(models_path, 'training_metadata.json')
    
    dataset_dir = os.path.join(DATA_DIR, 'rosbags_processed/datasets')
    dataset_meta_file = os.path.join(dataset_dir, f"{dataset_name}.json")
    
    if not os.path.exists(dataset_meta_file):
        return jsonify({'error': 'Dataset not found'}), 404

    # Load Training Metadata
    if not os.path.exists(training_meta_path):
         return jsonify({'error': 'Training metadata not found'}), 404
         
    with open(training_meta_path, 'r') as f:
        train_meta = json.load(f)
        
    # Get Normalization Parameters
    mean = train_meta.get('mean')
    std = train_meta.get('std')
    
    # Get Action Normalization Parameters
    act_mean = train_meta.get('action_mean')
    act_mean = train_meta.get('action_mean')
    act_std = train_meta.get('action_std')
    
    # Get Oversampling Meta
    target_curvature_std = train_meta.get('target_curvature_std')
    oversample = train_meta.get('oversample', False)
    
    mean_np = None
    std_np = None
    act_mean_np = None
    act_std_np = None
    mean_tensor = None
    std_tensor = None
    
    if mean and std:
        mean_np = np.array(mean, dtype=np.float32).reshape(1, 1, -1, 1, 1)
        std_np = np.array(std, dtype=np.float32).reshape(1, 1, -1, 1, 1)
        
    if act_mean and act_std:
        act_mean_np = np.array(act_mean, dtype=np.float32).reshape(1, 1, 2)
        act_std_np = np.array(act_std, dtype=np.float32).reshape(1, 1, 2)
        print(f"Inference with normalization. Image Mean: {mean}, Action Mean: {act_mean}")

        
    # Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Prepare Data Loader
    # Note: We use the dataloader to get batch-wise data, but we process it to match inference
    try:
        # Check if we should use ONNX
        use_onnx = os.path.exists(onnx_path)
        
        # Initialize results containers
        all_preds = []
        all_gt = []
        
        if use_onnx:
            print(f"Running Inference using ONNX: {onnx_path}")
            ort_session = ort.InferenceSession(onnx_path)
            input_name = ort_session.get_inputs()[0].name
            
            # Loader
            loader = get_dataloader(dataset_meta_file, split=split, batch_size=32, shuffle=False, num_workers=2)
            
            for batch in loader:
                images = batch['image'].numpy() # (B, T, C, H, W)
                actions = batch['action'].numpy() # (B, T, 2)
                
                # Normalize if metadata available
                if mean_np is not None:
                     images = (images - mean_np) / std_np
                
                # Transformer ONNX expects 5D (B, T, C, H, W); CNN/MLP expect 4D (B, T*C, H, W)
                input_shape = ort_session.get_inputs()[0].shape
                if len(input_shape) == 5:
                    ort_input = images.astype(np.float32)
                else:
                    B, T, C, H, W = images.shape
                    ort_input = images.reshape(B, T * C, H, W).astype(np.float32)
                
                # Run Inference
                ort_inputs = {input_name: ort_input}
                outputs = ort_session.run(None, ort_inputs)[0] # (B, T_out, 2)
                
                # Un-scale predictions if needed
                if act_mean_np is not None:
                     outputs = outputs * act_std_np + act_mean_np
                
                # Collect
                # We are interested in comparison. 
                # Actions (GT) are (B, T_out, 2). Outputs are (B, T_out, 2).
                # Flatten batch and time dimensions for histogram?
                # Actually Analysis tab histograms usually aggregate all samples.
                # Let's verify what Analysis tab expects. It expects list of curvature/velocity.
                # For inference, we want matched pairs.
                
                # Let's just flatten to list of [k, v]
                # Outputs might be shorter sequence than inputs?
                # Usually T_out == T_future.
                
                # Just append numpy arrays
                all_preds.append(outputs)
                all_gt.append(actions)

        else:
            print(f"Running Inference using PyTorch: {pth_path}")
            if not os.path.exists(pth_path):
                 return jsonify({'error': 'Model file not found'}), 404
                 
            # Initialize Model
            model_type = train_meta.get('model_type') or train_meta.get('model', 'cnn')
            # Extract architecture params from training metadata if available, else infer/default
            # main.py infers T and C from data. We need them here.
            # We can get them from the first batch of dataloader.
            
            loader = get_dataloader(dataset_meta_file, split=split, batch_size=32, shuffle=False, num_workers=2)
            
            model = None
            
            model_initialized = False
            
            with torch.no_grad():
                for batch in loader:
                    images = batch['image'].to(device) # (B, T, C, H, W)
                    actions = batch['action'].to(device)
                    
                    if not model_initialized:
                        B, T, C, H, W = images.shape
                        output_steps = actions.shape[1]
                        dropout = train_meta.get('dropout', 0.1) # Default
                        
                        # Prepare normalization tensors for PyTorch
                        if mean is not None:
                             mean_tensor = torch.tensor(mean, device=device).view(1, 1, -1, 1, 1)
                             std_tensor = torch.tensor(std, device=device).view(1, 1, -1, 1, 1)
                        
                        if model_type == 'cnn':
                            model = CNN(T * C, output_steps, dropout=dropout)
                        elif model_type == 'mlp':
                            model = MLP(T * C, output_steps, dropout=dropout)
                        elif model_type == 'transformer':
                            model = Transformer(C, output_steps, dropout=dropout)
                        else:
                            return jsonify({'error': f'Unknown model type {model_type}'}), 500
                            
                        model.load_state_dict(torch.load(pth_path, map_location=device))
                        model.to(device)
                        model.eval()
                        model_initialized = True
                        
                    # Normalize
                    if mean_tensor is not None:
                        images = (images - mean_tensor) / std_tensor
                        
                    outputs = model(images)
                    
                    # Un-scale predictions (tensor to numpy first or unscale tensor then numpy? simpler to unscale tensor)
                    # Need action mean/std tensors
                    if act_mean_np is not None:
                         # Lazy tensor creation or just use numpy post-process
                         outputs = outputs.cpu().numpy()
                         outputs = outputs * act_std_np + act_mean_np
                         all_preds.append(outputs)
                    else:
                         all_preds.append(outputs.cpu().numpy())

                    all_gt.append(actions.cpu().numpy())
                    
        # Concatenate results
        if not all_preds:
             return jsonify({'error': 'No data in split'}), 400
             
        preds_flat = np.concatenate(all_preds, axis=0) # (TotalB, T, 2)
        gt_flat = np.concatenate(all_gt, axis=0)
        
        # Flatten time dimension too for histograms
        preds_flat_2d = preds_flat.reshape(-1, 2)
        gt_flat_2d = gt_flat.reshape(-1, 2)
        
        # Collect image paths using dataset samples directly
        # Total samples processed
        total_samples = gt_flat.shape[0]
        
        # Access dataset from loader
        ds = loader.dataset
        # samples is list of dicts. We want 'current_image'.
        # Ensure we don't index out of bounds if loader did something weird, though shuffle=False usually preserves order.
        image_paths = [s['current_image'] for s in ds.samples[:total_samples]]
        
        # Return structured per-sample results for video playback
        samples_data = []
        for i in range(total_samples):
             samples_data.append({
                 'image': ds.samples[i]['current_image'],
                 'gt': gt_flat[i].tolist(),    # List of [c, v] for T steps
                 'pred': preds_flat[i].tolist() # List of [c, v] for T steps
             })
        
        return jsonify({
            'predictions': {
                'curvatures': preds_flat_2d[:, 0].tolist(),
                'velocities': preds_flat_2d[:, 1].tolist()
            },
            'ground_truth': {
                'curvatures': gt_flat_2d[:, 0].tolist(),
                'velocities': gt_flat_2d[:, 1].tolist()
            },
            'samples': samples_data,
            'metadata': {
                'target_curvature_std': target_curvature_std,
                'oversample': oversample
            }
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
