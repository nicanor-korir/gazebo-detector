from setuptools import setup, find_packages
import os
from glob import glob

package_name = 'gazebo_detector'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # Launch files
        (os.path.join('share', package_name, 'launch'),
            glob('launch/*.launch.py')),
        # Config files
        (os.path.join('share', package_name, 'config'),
            glob('config/*.yaml') + glob('config/*.rviz')),
        # World files
        (os.path.join('share', package_name, 'worlds'),
            glob('worlds/*.sdf') + glob('worlds/*.world')),
        # Model files (if bundled)
        (os.path.join('share', package_name, 'models'),
            glob('models/*.pt') + glob('models/*.onnx')),
    ],
    install_requires=[
        'setuptools',
        'ultralytics>=8.0.0',
        'opencv-python>=4.5.0',
        'numpy>=1.20.0',
        'torch>=1.10.0',
    ],
    zip_safe=True,
    maintainer='Nicanor',
    maintainer_email='nicanor@example.com',
    description='Object detection for Gazebo using YOLOv8 with Roboflow/CVAT/COCO datasets',
    license='MIT',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'detector_node = gazebo_detector.detector_node:main',
            'controller_node = gazebo_detector.controller_node:main',
        ],
    },
)
