#!/usr/bin/env python3
"""
Robot Controller Node
Uses object detections to command robot actions in Gazebo.
Implements pick-and-place logic based on detected objects.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import Twist, PoseStamped, PoseArray, Pose
from vision_msgs.msg import Detection2DArray
from std_msgs.msg import String
from nav2_msgs.action import NavigateToPose
from enum import Enum
import numpy as np
from typing import Optional, Dict, List
import time


class RobotState(Enum):
    IDLE = "idle"
    SEARCHING = "searching"
    APPROACHING = "approaching"
    PICKING = "picking"
    TRANSPORTING = "transporting"
    PLACING = "placing"


class DetectionBasedController(Node):
    """
    Controller that uses object detections to drive robot behavior.
    Supports mobile base navigation and arm control.
    """
    
    def __init__(self):
        super().__init__('detection_controller')
        
        # Parameters
        self.declare_parameter('target_classes', ['box', 'bottle', 'cup'])
        self.declare_parameter('approach_distance', 0.5)
        self.declare_parameter('search_angular_speed', 0.3)
        self.declare_parameter('max_linear_speed', 0.5)
        self.declare_parameter('detection_timeout', 2.0)
        
        self.target_classes = self.get_parameter('target_classes').value
        self.approach_distance = self.get_parameter('approach_distance').value
        self.search_angular_speed = self.get_parameter('search_angular_speed').value
        self.max_linear_speed = self.get_parameter('max_linear_speed').value
        self.detection_timeout = self.get_parameter('detection_timeout').value
        
        # State machine
        self.state = RobotState.IDLE
        self.current_target: Optional[Dict] = None
        self.last_detection_time = 0
        
        # Tracked objects (simple tracking by class proximity)
        self.tracked_objects: Dict[str, Dict] = {}
        
        # Subscribers
        self.detection_sub = self.create_subscription(
            Detection2DArray,
            '/detections',
            self.detection_callback,
            10
        )
        
        self.poses_sub = self.create_subscription(
            PoseArray,
            '/detections/poses',
            self.poses_callback,
            10
        )
        
        # Publishers
        self.cmd_vel_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )
        
        self.status_pub = self.create_publisher(
            String,
            '/controller/status',
            10
        )
        
        self.target_pose_pub = self.create_publisher(
            PoseStamped,
            '/target_object_pose',
            10
        )
        
        # Navigation action client (for Nav2)
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        
        # Control loop timer (10 Hz)
        self.control_timer = self.create_timer(0.1, self.control_loop)
        
        # Class name mapping (from model)
        self.class_names = {}  # Will be populated from detections
        
        self.get_logger().info('Detection-based controller initialized')
        self.get_logger().info(f'Target classes: {self.target_classes}')
    
    def detection_callback(self, msg: Detection2DArray):
        """Process incoming detections."""
        self.last_detection_time = time.time()
        
        for detection in msg.detections:
            if not detection.results:
                continue
            
            class_id = detection.results[0].hypothesis.class_id
            confidence = detection.results[0].hypothesis.score
            
            # Store detection info
            detection_info = {
                'class_id': class_id,
                'confidence': confidence,
                'bbox': {
                    'center_x': detection.bbox.center.position.x,
                    'center_y': detection.bbox.center.position.y,
                    'width': detection.bbox.size_x,
                    'height': detection.bbox.size_y
                },
                'timestamp': time.time()
            }
            
            # Simple tracking: update or add
            self.tracked_objects[class_id] = detection_info
    
    def poses_callback(self, msg: PoseArray):
        """Update 3D positions of tracked objects."""
        # Match poses to detections by order (same order as detection results)
        # In a real system, you'd want proper object tracking
        
        for i, pose in enumerate(msg.poses):
            if i < len(self.tracked_objects):
                class_id = list(self.tracked_objects.keys())[i]
                self.tracked_objects[class_id]['pose'] = {
                    'x': pose.position.x,
                    'y': pose.position.y,
                    'z': pose.position.z
                }
    
    def control_loop(self):
        """Main control loop - state machine."""
        # Publish status
        status_msg = String()
        status_msg.data = f"State: {self.state.value}, Tracked: {len(self.tracked_objects)}"
        self.status_pub.publish(status_msg)
        
        # Clean old detections
        current_time = time.time()
        self.tracked_objects = {
            k: v for k, v in self.tracked_objects.items()
            if current_time - v['timestamp'] < self.detection_timeout
        }
        
        # State machine
        if self.state == RobotState.IDLE:
            self._handle_idle()
        elif self.state == RobotState.SEARCHING:
            self._handle_searching()
        elif self.state == RobotState.APPROACHING:
            self._handle_approaching()
        elif self.state == RobotState.PICKING:
            self._handle_picking()
        elif self.state == RobotState.TRANSPORTING:
            self._handle_transporting()
        elif self.state == RobotState.PLACING:
            self._handle_placing()
    
    def _handle_idle(self):
        """Idle state - wait for command or auto-start searching."""
        self.stop_robot()
        
        # Auto-transition to searching (can be triggered by service instead)
        if len(self.tracked_objects) > 0:
            self.state = RobotState.SEARCHING
            self.get_logger().info('Objects detected, transitioning to SEARCHING')
    
    def _handle_searching(self):
        """Search for target objects by rotating."""
        # Check if we have a target object
        target = self._find_best_target()
        
        if target:
            self.current_target = target
            self.state = RobotState.APPROACHING
            self.get_logger().info(f'Found target: {target["class_id"]}, transitioning to APPROACHING')
            return
        
        # Rotate to search
        cmd = Twist()
        cmd.angular.z = self.search_angular_speed
        self.cmd_vel_pub.publish(cmd)
    
    def _handle_approaching(self):
        """Approach the target object."""
        if self.current_target is None:
            self.state = RobotState.SEARCHING
            return
        
        # Check if target still exists
        class_id = self.current_target['class_id']
        if class_id not in self.tracked_objects:
            self.get_logger().warn('Lost target, returning to SEARCHING')
            self.current_target = None
            self.state = RobotState.SEARCHING
            return
        
        target = self.tracked_objects[class_id]
        
        # Visual servoing approach
        bbox = target['bbox']
        image_center_x = 320  # Assuming 640px width
        
        # Calculate error
        error_x = bbox['center_x'] - image_center_x
        
        cmd = Twist()
        
        # Angular velocity to center object
        cmd.angular.z = -error_x * 0.002  # P-controller gain
        
        # Check if we have 3D pose
        if 'pose' in target:
            distance = target['pose']['x']  # Forward distance
            
            if distance > self.approach_distance:
                # Move forward
                cmd.linear.x = min(self.max_linear_speed, distance * 0.5)
            else:
                # Reached target
                self.stop_robot()
                self.state = RobotState.PICKING
                self.get_logger().info(f'Reached target at distance {distance:.2f}m')
                
                # Publish target pose for manipulation
                pose_msg = PoseStamped()
                pose_msg.header.stamp = self.get_clock().now().to_msg()
                pose_msg.header.frame_id = 'base_link'
                pose_msg.pose.position.x = target['pose']['x']
                pose_msg.pose.position.y = target['pose']['y']
                pose_msg.pose.position.z = target['pose']['z']
                pose_msg.pose.orientation.w = 1.0
                self.target_pose_pub.publish(pose_msg)
                return
        else:
            # No depth, use bbox size as proxy for distance
            bbox_area = bbox['width'] * bbox['height']
            target_area = 50000  # Target area when close enough
            
            if bbox_area < target_area:
                cmd.linear.x = self.max_linear_speed * 0.3
            else:
                self.stop_robot()
                self.state = RobotState.PICKING
                return
        
        self.cmd_vel_pub.publish(cmd)
    
    def _handle_picking(self):
        """Execute pick action (placeholder for arm control)."""
        self.get_logger().info('PICKING state - would execute grasp here')
        
        # In a real system, you'd call a manipulation action here
        # For now, simulate with a delay
        time.sleep(0.5)  # Simulated pick time
        
        self.state = RobotState.TRANSPORTING
        self.get_logger().info('Pick complete, transitioning to TRANSPORTING')
    
    def _handle_transporting(self):
        """Transport object to destination."""
        # For demo, just transition to placing
        # In real system, navigate to drop location
        self.get_logger().info('TRANSPORTING - would navigate to drop location')
        self.state = RobotState.PLACING
    
    def _handle_placing(self):
        """Execute place action."""
        self.get_logger().info('PLACING state - would execute place here')
        
        # Reset for next cycle
        self.current_target = None
        self.state = RobotState.IDLE
        self.get_logger().info('Place complete, returning to IDLE')
    
    def _find_best_target(self) -> Optional[Dict]:
        """Find the best target from tracked objects."""
        best_target = None
        best_score = 0
        
        for class_id, detection in self.tracked_objects.items():
            # Check if this is a target class
            # Note: class_id from model might be numeric, need mapping
            if class_id in self.target_classes or \
               any(t in str(class_id) for t in self.target_classes):
                
                # Score based on confidence and recency
                age = time.time() - detection['timestamp']
                score = detection['confidence'] * (1.0 - age / self.detection_timeout)
                
                if score > best_score:
                    best_score = score
                    best_target = detection
        
        return best_target
    
    def stop_robot(self):
        """Stop all robot motion."""
        cmd = Twist()
        self.cmd_vel_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = DetectionBasedController()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop_robot()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
