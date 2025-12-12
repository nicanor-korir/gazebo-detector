#!/usr/bin/env python3
"""
Launch file for Gazebo Detection System
Launches Gazebo world, robot, and detection nodes
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, ExecuteProcess
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory
import os


def generate_launch_description():
    # Package paths
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')
    
    # Launch arguments
    use_sim_time = LaunchConfiguration('use_sim_time', default='true')
    model_path = LaunchConfiguration('model_path', default='models/best.pt')
    
    # Declare arguments
    declare_use_sim_time = DeclareLaunchArgument(
        'use_sim_time',
        default_value='true',
        description='Use simulation time'
    )
    
    declare_model_path = DeclareLaunchArgument(
        'model_path',
        default_value='models/best.pt',
        description='Path to YOLOv8 model weights'
    )
    
    # Get world file path (adjust based on your package structure)
    world_file = os.path.join(
        os.path.dirname(__file__),
        '..',
        'worlds',
        'detection_world.sdf'
    )
    
    # Gazebo server
    gazebo_server = ExecuteProcess(
        cmd=['gzserver', '--verbose', world_file, '-s', 'libgazebo_ros_init.so'],
        output='screen'
    )
    
    # Gazebo client
    gazebo_client = ExecuteProcess(
        cmd=['gzclient'],
        output='screen'
    )
    
    # Alternative: Use gazebo_ros launch (if you have a standard setup)
    # gazebo = IncludeLaunchDescription(
    #     PythonLaunchDescriptionSource(
    #         os.path.join(pkg_gazebo_ros, 'launch', 'gazebo.launch.py')
    #     ),
    #     launch_arguments={'world': world_file}.items()
    # )
    
    # Detector node
    detector_node = Node(
        package='gazebo_detector',
        executable='detector_node',
        name='gazebo_detector',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'model_path': model_path,
            'confidence_threshold': 0.5,
            'device': 'cuda:0',
            'image_topic': '/camera/image_raw',
            'depth_topic': '/camera/depth/image_raw',
            'camera_info_topic': '/camera/camera_info',
            'publish_annotated': True,
            'target_fps': 15.0,
        }]
    )
    
    # Controller node
    controller_node = Node(
        package='gazebo_detector',
        executable='controller_node',
        name='detection_controller',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'target_classes': ['box', 'bottle', 'cup', 'cardboard_box'],
            'approach_distance': 0.5,
            'search_angular_speed': 0.3,
            'max_linear_speed': 0.5,
        }]
    )
    
    # RViz for visualization
    rviz_config = os.path.join(
        os.path.dirname(__file__),
        '..',
        'config',
        'detection.rviz'
    )
    
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_config] if os.path.exists(rviz_config) else [],
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen'
    )
    
    return LaunchDescription([
        declare_use_sim_time,
        declare_model_path,
        gazebo_server,
        gazebo_client,
        detector_node,
        controller_node,
        rviz_node,
    ])
