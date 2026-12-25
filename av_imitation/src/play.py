#!/usr/bin/env python3
import argparse
import json
import os
import sys
from collections import deque

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from amrl_msgs.msg import AckermannCurvatureDriveMsg
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class ModelPlayer(Node):
    def __init__(self, experiment_name, camera_topic, max_velocity=3.0, max_curvature=2.0):
        super().__init__('model_player')

        self.declare_parameter('experiment_name', experiment_name)
        self.declare_parameter('camera_topic', camera_topic)
        self.declare_parameter('max_velocity', float(max_velocity))
        self.declare_parameter('max_curvature', float(max_curvature))

        self.experiment_name = self.get_parameter('experiment_name').get_parameter_value().string_value
        self.camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value
        self.max_velocity = self.get_parameter('max_velocity').get_parameter_value().double_value
        self.max_curvature = self.get_parameter('max_curvature').get_parameter_value().double_value

        data_dir = '/data' if os.path.exists('/data') else os.path.expanduser('~/roboracer_ws/data')
        experiment_dir = os.path.join(data_dir, f'experiments/{self.experiment_name}')
        self.model_path = os.path.join(experiment_dir, 'models', 'best_model.onnx')
        metadata_path = os.path.splitext(self.model_path)[0] + '_onnx_metadata.json'
        if not os.path.exists(metadata_path):
            self.get_logger().error(f"Metadata file not found: {metadata_path}")
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

        with open(metadata_path, 'r') as f:
            self.meta = json.load(f)
        self.get_logger().info(f"Loaded metadata: {self.meta}")

        required_keys = ['input_height', 'input_width', 'history_frames', 'color_space']
        for key in required_keys:
            if key not in self.meta:
                raise RuntimeError(f"'{key}' not found in model metadata")

        self.input_height = int(self.meta['input_height'])
        self.input_width = int(self.meta['input_width'])
        self.history_frames = int(self.meta['history_frames'])
        self.color_space = (self.meta['color_space'] or 'rgb').lower()

        if self.meta.get('history_rate') is None or float(self.meta['history_rate']) <= 0:
            raise RuntimeError("Valid positive history_rate not found in model metadata")
        if self.meta.get('future_rate') is None or float(self.meta['future_rate']) <= 0:
            raise RuntimeError("Valid positive future_rate not found in model metadata")

        self.framerate = float(self.meta['history_rate'])
        self.future_rate = float(self.meta['future_rate'])

        self.get_logger().info(
            f"Model expects: {self.history_frames} frames of {self.input_width}x{self.input_height} ({self.color_space})"
        )
        self.get_logger().info(
            f"Rates: {self.framerate} Hz (history), {self.future_rate} Hz (future) | "
            f"Clamps: |v|<={self.max_velocity:.2f} m/s, |c|<={self.max_curvature:.2f} 1/m"
        )

        # Input normalization with zero-std guard
        if self.meta.get('mean') is not None and self.meta.get('std') is not None:
            self.mean = np.array(self.meta['mean'], dtype=np.float32).reshape(-1, 1, 1)
            raw_std = np.array(self.meta['std'], dtype=np.float32).reshape(-1, 1, 1)
            if np.any(raw_std < 1e-6):
                self.get_logger().warn(f"Near-zero image std {raw_std.flatten().tolist()}; clamping to 1.0")
                raw_std = np.where(raw_std < 1e-6, 1.0, raw_std)
            self.std = raw_std
        else:
            c = 1 if self.color_space == 'gray' else 3
            self.mean = np.zeros((c, 1, 1), dtype=np.float32)
            self.std = np.ones((c, 1, 1), dtype=np.float32)
            self.get_logger().warn("Image normalization params missing; using identity (mean=0, std=1).")

        # Output unnormalization
        if self.meta.get('action_mean') is not None and self.meta.get('action_std') is not None:
            self.action_mean = np.array(self.meta['action_mean'], dtype=np.float32)
            self.action_std = np.array(self.meta['action_std'], dtype=np.float32)
        else:
            self.action_mean = np.array([0.0, 0.0], dtype=np.float32)
            self.action_std = np.array([1.0, 1.0], dtype=np.float32)
            self.get_logger().warn("Action normalization params missing; using raw model output.")

        self.get_logger().info(f"Loading ONNX model from {self.model_path}")
        self.ort_session = ort.InferenceSession(self.model_path, providers=['CPUExecutionProvider'])
        input_meta = self.ort_session.get_inputs()[0]
        self.ort_input_name = input_meta.name
        self.ort_input_rank = len(input_meta.shape)

        self.history = deque(maxlen=self.history_frames)
        self.bridge = CvBridge()

        self.subscription = self.create_subscription(Image, self.camera_topic, self.image_callback, 10)
        self.publisher = self.create_publisher(AckermannCurvatureDriveMsg, '/ackermann_curvature_drive', 10)

        self.last_process_time = rclpy.time.Time(seconds=0, clock_type=self.get_clock().clock_type)
        self.last_inference_time = self.get_clock().now()
        self.last_inference_input_timestamp = rclpy.time.Time(seconds=0, clock_type=self.get_clock().clock_type)
        self.current_prediction = None
        self.prediction_step = 0
        self._cmd_count = 0

        # Use a small half-frame tolerance (15ms) so 30 Hz cameras sampled at 5 Hz don't drift to ~4.3 Hz
        self._interval_ns = int(1e9 / self.framerate)
        self._jitter_tolerance_ns = int(min(15e6, 0.25 * self._interval_ns))

        self.create_timer(1.0 / self.future_rate, self.inference_callback)

    def _preprocess_bgr(self, cv_image):
        h, w = cv_image.shape[:2]
        if w != self.input_width or h != self.input_height:
            input_img = cv2.resize(cv_image, (self.input_width, self.input_height))
        else:
            input_img = cv_image

        if self.color_space == 'gray':
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2GRAY)
            if input_img.ndim == 2:
                input_img = input_img[:, :, np.newaxis]
        elif self.color_space == 'hsv':
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2HSV)
        else:
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)

        input_img = input_img.astype(np.float32) / 255.0
        input_img = input_img.transpose(2, 0, 1)
        input_img = (input_img - self.mean) / self.std
        return input_img

    def image_callback(self, msg):
        now = self.get_clock().now()
        elapsed_ns = (now - self.last_process_time).nanoseconds
        if elapsed_ns < (self._interval_ns - self._jitter_tolerance_ns):
            return
        self.last_process_time = now

        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().error(f"Failed to convert image: {e}")
            return

        input_img = self._preprocess_bgr(cv_image)
        self.history.append(input_img)
        while len(self.history) < self.history_frames:
            self.history.appendleft(input_img)

    def inference_callback(self):
        if len(self.history) < self.history_frames:
            return

        now = self.get_clock().now()
        dt = (now - self.last_inference_time).nanoseconds / 1e9
        freq = (1.0 / dt) if dt > 0 else 0.0
        self.last_inference_time = now

        inputs_changed = (self.last_process_time != self.last_inference_input_timestamp)

        if inputs_changed or self.current_prediction is None:
            if self.ort_input_rank == 5:
                input_tensor = np.stack(list(self.history), axis=0)[np.newaxis, ...].astype(np.float32)
            else:
                input_tensor = np.concatenate(list(self.history), axis=0)[np.newaxis, ...].astype(np.float32)

            try:
                ort_outs = self.ort_session.run(None, {self.ort_input_name: input_tensor})
                self.current_prediction = ort_outs[0][0]
                self.prediction_step = 0
                self.last_inference_input_timestamp = self.last_process_time
            except Exception as e:
                self.get_logger().error(f"Inference failed: {e}")
                return
        else:
            self.prediction_step += 1
            if self.prediction_step >= len(self.current_prediction):
                self.get_logger().warn("Ran out of prediction steps", throttle_duration_sec=1.0)
                return

        action_raw = self.current_prediction[self.prediction_step]
        action_unscaled = action_raw * self.action_std + self.action_mean

        curvature = float(action_unscaled[0])
        velocity = float(action_unscaled[1])

        if not (np.isfinite(curvature) and np.isfinite(velocity)):
            self.get_logger().error(f"Non-finite prediction (v={velocity}, c={curvature}); skipping publish.")
            return

        curvature = float(np.clip(curvature, -self.max_curvature, self.max_curvature))
        velocity = float(np.clip(velocity, -self.max_velocity, self.max_velocity))

        self._cmd_count += 1
        self.get_logger().debug(f"Freq={freq:.2f}Hz step={self.prediction_step} v={velocity:.3f} c={curvature:.3f}")
        self.get_logger().info(
            f"Cmd: v={velocity:.3f}, c={curvature:.3f} (freq={freq:.1f}Hz)",
            throttle_duration_sec=1.0,
        )

        cmd_msg = AckermannCurvatureDriveMsg()
        cmd_msg.header.stamp = self.get_clock().now().to_msg()
        cmd_msg.header.frame_id = "base_link"
        cmd_msg.velocity = velocity
        cmd_msg.curvature = curvature
        self.publisher.publish(cmd_msg)


def main(args=None):
    rclpy.init(args=args)

    parser = argparse.ArgumentParser(description='Run ONNX model on car')
    parser.add_argument('--experiment-name', type=str, required=True, help='Name of experiment (e.g. 2025...)')
    parser.add_argument('--topic', type=str, default='/camera_0/image_raw', help='Camera topic')
    parser.add_argument('--max-velocity', type=float, default=3.0, help='Safety clamp on |velocity| (m/s)')
    parser.add_argument('--max-curvature', type=float, default=2.0, help='Safety clamp on |curvature| (1/m)')

    ros_args = rclpy.utilities.remove_ros_args(args)
    parsed_args = parser.parse_args(ros_args[1:])

    node = ModelPlayer(
        parsed_args.experiment_name,
        parsed_args.topic,
        max_velocity=parsed_args.max_velocity,
        max_curvature=parsed_args.max_curvature,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main(sys.argv)
