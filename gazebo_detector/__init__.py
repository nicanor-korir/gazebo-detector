# Gazebo Detector Package
# Object detection system for Gazebo simulation using YOLOv8

from .detector_node import GazeboDetectorNode
from .controller_node import DetectionBasedController

__all__ = ['GazeboDetectorNode', 'DetectionBasedController']
__version__ = '1.0.0'
