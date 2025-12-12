# Gazebo Object Detection with Custom YOLOv8 Models

A complete ROS2 package for integrating custom object detection models (trained with Roboflow, CVAT, or COCO datasets) into Gazebo simulations.

## Overview

This package provides:
- **Detector Node**: Runs YOLOv8 inference on Gazebo camera feeds
- **Controller Node**: State machine for object-based robot control
- **Training Pipeline**: Scripts to train models from various data sources
- **Gazebo World**: Warehouse-style environment with detectable objects
- **Robot Description**: Differential drive robot with RGB-D camera

## Prerequisites

- ROS2 Humble
- Gazebo Classic (gazebo_ros_pkgs)
- Python 3.10+
- NVIDIA GPU (recommended) or CPU

## Installation

### 1. Create Workspace

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone <this-repo> gazebo_detector
```

### 2. Install Python Dependencies

```bash
pip3 install ultralytics opencv-python-headless roboflow fiftyone torch torchvision
```

### 3. Build Package

```bash
cd ~/ros2_ws
colcon build --packages-select gazebo_detector
source install/setup.bash
```

## Training Your Model

### Option A: From Roboflow

```bash
# Download dataset and train
python3 scripts/train_pipeline.py roboflow \
    --api-key YOUR_API_KEY \
    --workspace your-workspace \
    --project your-project \
    --version 1 \
    --output ./dataset

python3 scripts/train_pipeline.py train \
    --data ./dataset/data.yaml \
    --model n \
    --epochs 100

# Deploy to package
python3 scripts/train_pipeline.py deploy \
    --weights gazebo_detector/train/weights/best.pt \
    --package .
```

### Option B: From CVAT

1. Export your CVAT project as "COCO 1.0" format
2. Convert and train:

```bash
python3 scripts/train_pipeline.py cvat \
    --input ~/Downloads/cvat_export \
    --output ./cvat_dataset

python3 scripts/train_pipeline.py train \
    --data ./cvat_dataset/data.yaml \
    --model s \
    --epochs 150
```

### Option C: From COCO

```bash
# Download subset with specific classes
python3 scripts/train_pipeline.py coco \
    --classes box bottle cup bowl \
    --max-samples 2000 \
    --output ./coco_subset

python3 scripts/train_pipeline.py train \
    --data ./coco_subset/data.yaml \
    --model m \
    --epochs 100
```

## Running the System

### Launch Everything

```bash
ros2 launch gazebo_detector detection_system.launch.py
```

### Launch Components Separately

```bash
# Terminal 1: Gazebo
ros2 launch gazebo_ros gazebo.launch.py world:=$(ros2 pkg prefix gazebo_detector)/share/gazebo_detector/worlds/detection_world.sdf

# Terminal 2: Spawn Robot
ros2 run gazebo_ros spawn_entity.py -entity detection_robot -file $(ros2 pkg prefix gazebo_detector)/share/gazebo_detector/urdf/detection_robot.urdf.xacro

# Terminal 3: Detector Node
ros2 run gazebo_detector detector_node --ros-args -p model_path:=models/best.pt

# Terminal 4: Controller Node
ros2 run gazebo_detector controller_node
```

### View Detections

```bash
# Image with boxes
ros2 run rqt_image_view rqt_image_view /detections/annotated_image

# Detection messages
ros2 topic echo /detections
```

## Configuration

Edit `config/detector_params.yaml`:

```yaml
gazebo_detector_node:
  ros__parameters:
    model_path: "models/best.pt"
    confidence_threshold: 0.5
    device: "cuda:0"  # or "cpu"
    image_topic: "/camera/color/image_raw"
```

## Topics

### Subscribed
| Topic | Type | Description |
|-------|------|-------------|
| `/camera/color/image_raw` | sensor_msgs/Image | RGB camera feed |
| `/camera/depth/image_raw` | sensor_msgs/Image | Depth image |
| `/camera/color/camera_info` | sensor_msgs/CameraInfo | Camera intrinsics |

### Published
| Topic | Type | Description |
|-------|------|-------------|
| `/detections` | vision_msgs/Detection2DArray | Bounding boxes + classes |
| `/detections/annotated_image` | sensor_msgs/Image | Image with drawn boxes |
| `/detections/poses` | geometry_msgs/PoseArray | 3D positions of objects |
| `/cmd_vel` | geometry_msgs/Twist | Robot velocity commands |

## Advanced Usage

### Using with TheConstruct

1. Open [TheConstruct](https://app.theconstructsim.com/) Open Class 193
2. Clone this package to `~/ros2_ws/src/`
3. Build and run as above

### Custom Robot Integration

Update topic names in `config/detector_params.yaml` to match your robot:

```yaml
# TurtleBot3
image_topic: "/camera/rgb/image_raw"

# Fetch
image_topic: "/head_camera/rgb/image_raw"
```

### Model Export for Edge Deployment

```bash
# Export to ONNX
python3 scripts/train_pipeline.py export \
    --weights models/best.pt \
    --formats onnx tensorrt \
    --half  # FP16 quantization
```

### Active Learning

The detector can flag low-confidence predictions for review:

```python
# In your integration code
prediction = model.predict(image, confidence=0.4)
for det in prediction:
    if det.confidence < 0.6:
        # Upload to Roboflow for review
        project.upload(image, tag="needs-review")
```

## Troubleshooting

### "CUDA out of memory"
- Reduce batch size: `--batch 8`
- Use smaller model: `--model n`

### Low Detection Accuracy
- Train longer: `--epochs 200`
- Use more data augmentation
- Check class balance in dataset

### Gazebo Camera Not Working
- Verify plugin is loaded: `ros2 topic list | grep camera`
- Check Gazebo console for errors

## Project Structure

```
gazebo_detector/
├── gazebo_detector/
│   ├── __init__.py
│   ├── detector_node.py      # Main detection node
│   └── controller_node.py    # Robot controller
├── config/
│   └── detector_params.yaml  # Configuration
├── launch/
│   └── detection_system.launch.py
├── models/
│   └── best.pt              # Your trained model
├── scripts/
│   └── train_pipeline.py    # Training utilities
├── urdf/
│   └── detection_robot.urdf.xacro
├── worlds/
│   └── detection_world.sdf
├── package.xml
└── setup.py
```

## License

MIT

## Author

Nicanor - MSc AI & Robotics
