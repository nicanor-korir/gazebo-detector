#!/usr/bin/env python3
"""
ROS2 Object Detection Node using YOLOv8
Integrates with Gazebo simulation camera feeds
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose
from std_msgs.msg import Header
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
from cv_bridge import CvBridge
import cv2
import numpy as np
from ultralytics import YOLO
import torch
from pathlib import Path
import time


class GazeboDetectorNode(Node):
    """
    Object detection node for Gazebo simulation.
    Subscribes to camera images and publishes detections.
    """
    
    def __init__(self):
        super().__init__('gazebo_detector_node')
        
        # Declare parameters
        self.declare_parameter('model_path', 'models/best.pt')
        self.declare_parameter('confidence_threshold', 0.5)
        self.declare_parameter('iou_threshold', 0.45)
        self.declare_parameter('device', 'cuda:0')  # 'cuda:0' or 'cpu'
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('depth_topic', '/camera/depth/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/camera_info')
        self.declare_parameter('publish_annotated', True)
        self.declare_parameter('target_fps', 30.0)
        
        # Get parameters
        model_path = self.get_parameter('model_path').value
        self.confidence_threshold = self.get_parameter('confidence_threshold').value
        self.iou_threshold = self.get_parameter('iou_threshold').value
        self.device = self.get_parameter('device').value
        image_topic = self.get_parameter('image_topic').value
        depth_topic = self.get_parameter('depth_topic').value
        camera_info_topic = self.get_parameter('camera_info_topic').value
        self.publish_annotated = self.get_parameter('publish_annotated').value
        self.target_fps = self.get_parameter('target_fps').value
        
        # Initialize model
        self.get_logger().info(f'Loading model from: {model_path}')
        self.model = self._load_model(model_path)
        self.class_names = self.model.names
        self.get_logger().info(f'Model loaded with classes: {self.class_names}')
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Camera intrinsics (will be updated from camera_info)
        self.camera_matrix = None
        self.dist_coeffs = None
        
        # Latest depth image for 3D position estimation
        self.latest_depth = None
        
        # Rate limiting
        self.last_inference_time = 0
        self.min_inference_interval = 1.0 / self.target_fps
        
        # QoS profile for sensor data
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        # Subscribers
        self.image_sub = self.create_subscription(
            Image,
            image_topic,
            self.image_callback,
            sensor_qos
        )
        
        self.depth_sub = self.create_subscription(
            Image,
            depth_topic,
            self.depth_callback,
            sensor_qos
        )
        
        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            camera_info_topic,
            self.camera_info_callback,
            sensor_qos
        )
        
        # Publishers
        self.detection_pub = self.create_publisher(
            Detection2DArray,
            '/detections',
            10
        )
        
        self.annotated_pub = self.create_publisher(
            Image,
            '/detections/annotated_image',
            10
        )
        
        self.poses_pub = self.create_publisher(
            PoseArray,
            '/detections/poses',
            10
        )
        
        # Statistics
        self.frame_count = 0
        self.total_inference_time = 0
        
        self.get_logger().info('Gazebo Detector Node initialized successfully!')
    
    def _load_model(self, model_path: str) -> YOLO:
        """Load YOLOv8 model with error handling."""
        path = Path(model_path)
        
        if not path.exists():
            # Try relative to package
            package_path = Path(__file__).parent.parent
            path = package_path / model_path
        
        if not path.exists():
            self.get_logger().warn(f'Model not found at {model_path}, using pretrained yolov8n')
            path = 'yolov8n.pt'
        
        # Check device availability
        if 'cuda' in self.device and not torch.cuda.is_available():
            self.get_logger().warn('CUDA not available, falling back to CPU')
            self.device = 'cpu'
        
        model = YOLO(str(path))
        model.to(self.device)
        
        # Warm up the model
        dummy_input = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = model.predict(dummy_input, verbose=False)
        
        return model
    
    def camera_info_callback(self, msg: CameraInfo):
        """Store camera intrinsic parameters."""
        self.camera_matrix = np.array(msg.k).reshape(3, 3)
        self.dist_coeffs = np.array(msg.d)
    
    def depth_callback(self, msg: Image):
        """Store latest depth image for 3D estimation."""
        try:
            self.latest_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().error(f'Depth conversion error: {e}')
    
    def image_callback(self, msg: Image):
        """Process incoming images and run detection."""
        # Rate limiting
        current_time = time.time()
        if current_time - self.last_inference_time < self.min_inference_interval:
            return
        self.last_inference_time = current_time
        
        try:
            # Convert ROS Image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'Image conversion error: {e}')
            return
        
        # Run inference
        start_time = time.time()
        results = self.model.predict(
            cv_image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        inference_time = time.time() - start_time
        
        # Update statistics
        self.frame_count += 1
        self.total_inference_time += inference_time
        
        if self.frame_count % 100 == 0:
            avg_time = self.total_inference_time / self.frame_count
            self.get_logger().info(
                f'Processed {self.frame_count} frames, '
                f'avg inference: {avg_time*1000:.1f}ms ({1/avg_time:.1f} FPS)'
            )
        
        # Process results
        detections_msg = self._create_detection_msg(results[0], msg.header)
        self.detection_pub.publish(detections_msg)
        
        # Publish 3D poses if depth is available
        if self.latest_depth is not None and self.camera_matrix is not None:
            poses_msg = self._estimate_3d_poses(results[0], msg.header)
            self.poses_pub.publish(poses_msg)
        
        # Publish annotated image
        if self.publish_annotated:
            annotated = results[0].plot()
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated, encoding='bgr8')
            annotated_msg.header = msg.header
            self.annotated_pub.publish(annotated_msg)
    
    def _create_detection_msg(self, result, header: Header) -> Detection2DArray:
        """Convert YOLO results to ROS Detection2DArray message."""
        detection_array = Detection2DArray()
        detection_array.header = header
        
        if result.boxes is None:
            return detection_array
        
        boxes = result.boxes
        for i in range(len(boxes)):
            detection = Detection2D()
            detection.header = header
            
            # Bounding box (center_x, center_y, width, height)
            box = boxes.xyxy[i].cpu().numpy()
            detection.bbox.center.position.x = float((box[0] + box[2]) / 2)
            detection.bbox.center.position.y = float((box[1] + box[3]) / 2)
            detection.bbox.size_x = float(box[2] - box[0])
            detection.bbox.size_y = float(box[3] - box[1])
            
            # Class and confidence
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = str(int(boxes.cls[i].cpu().numpy()))
            hypothesis.hypothesis.score = float(boxes.conf[i].cpu().numpy())
            detection.results.append(hypothesis)
            
            detection_array.detections.append(detection)
        
        return detection_array
    
    def _estimate_3d_poses(self, result, header: Header) -> PoseArray:
        """Estimate 3D positions using depth image."""
        pose_array = PoseArray()
        pose_array.header = header
        pose_array.header.frame_id = 'camera_link'
        
        if result.boxes is None:
            return pose_array
        
        fx = self.camera_matrix[0, 0]
        fy = self.camera_matrix[1, 1]
        cx = self.camera_matrix[0, 2]
        cy = self.camera_matrix[1, 2]
        
        boxes = result.boxes
        for i in range(len(boxes)):
            box = boxes.xyxy[i].cpu().numpy()
            
            # Get center point
            center_x = int((box[0] + box[2]) / 2)
            center_y = int((box[1] + box[3]) / 2)
            
            # Sample depth (use median of region for robustness)
            x1, y1 = max(0, center_x - 5), max(0, center_y - 5)
            x2, y2 = min(self.latest_depth.shape[1], center_x + 5), min(self.latest_depth.shape[0], center_y + 5)
            
            depth_region = self.latest_depth[y1:y2, x1:x2]
            valid_depths = depth_region[depth_region > 0]
            
            if len(valid_depths) == 0:
                continue
            
            depth = np.median(valid_depths)
            
            # Convert to 3D (camera frame)
            z = depth
            x = (center_x - cx) * z / fx
            y = (center_y - cy) * z / fy
            
            pose = Pose()
            pose.position.x = float(z)  # Forward
            pose.position.y = float(-x)  # Left
            pose.position.z = float(-y)  # Up
            pose.orientation.w = 1.0
            
            pose_array.poses.append(pose)
        
        return pose_array
    
    def destroy_node(self):
        """Cleanup on node shutdown."""
        if self.frame_count > 0:
            avg_time = self.total_inference_time / self.frame_count
            self.get_logger().info(
                f'Final stats: {self.frame_count} frames, '
                f'avg inference: {avg_time*1000:.1f}ms'
            )
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    
    node = GazeboDetectorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
