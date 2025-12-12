#!/usr/bin/env python3
"""
Complete Training Pipeline for Gazebo Object Detection
Supports: Roboflow, CVAT exports, COCO dataset
Outputs: YOLOv8 model ready for ROS2 deployment
"""

import argparse
import os
import shutil
import json
from pathlib import Path
from typing import Optional, Dict, List
import yaml


def download_from_roboflow(
    api_key: str,
    workspace: str,
    project: str,
    version: int,
    output_dir: str
) -> str:
    """Download dataset from Roboflow Universe."""
    from roboflow import Roboflow
    
    print(f"📥 Downloading from Roboflow: {workspace}/{project} v{version}")
    
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download("yolov8", location=output_dir)
    
    print(f"✅ Dataset downloaded to: {dataset.location}")
    return dataset.location


def download_coco_subset(
    classes: List[str],
    max_samples: int,
    output_dir: str
) -> str:
    """Download a subset of COCO dataset using FiftyOne."""
    import fiftyone as fo
    import fiftyone.zoo as foz
    
    print(f"📥 Downloading COCO subset: {classes} (max {max_samples} samples)")
    
    # Load from zoo
    dataset = foz.load_zoo_dataset(
        "coco-2017",
        split="validation",
        classes=classes,
        max_samples=max_samples,
    )
    
    # Export in YOLO format
    dataset.export(
        export_dir=output_dir,
        dataset_type=fo.types.YOLOv5Dataset,
    )
    
    print(f"✅ COCO subset exported to: {output_dir}")
    return output_dir


def convert_cvat_to_yolo(
    cvat_dir: str,
    output_dir: str,
    format_type: str = "coco"
) -> str:
    """
    Convert CVAT export to YOLOv8 format.
    Supports COCO JSON and YOLO TXT exports from CVAT.
    """
    print(f"🔄 Converting CVAT export from: {cvat_dir}")
    
    cvat_path = Path(cvat_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    if format_type == "coco":
        # CVAT COCO export structure:
        # annotations/instances_default.json
        # images/
        
        ann_file = cvat_path / "annotations" / "instances_default.json"
        if not ann_file.exists():
            ann_file = list(cvat_path.glob("*.json"))[0]
        
        with open(ann_file) as f:
            coco = json.load(f)
        
        # Create class mapping
        categories = {cat['id']: cat['name'] for cat in coco['categories']}
        class_names = list(categories.values())
        
        # Create data.yaml
        data_yaml = {
            'path': str(output_path.absolute()),
            'train': 'train/images',
            'val': 'valid/images',
            'names': {i: name for i, name in enumerate(class_names)}
        }
        
        # Create directory structure
        for split in ['train', 'valid']:
            (output_path / split / 'images').mkdir(parents=True, exist_ok=True)
            (output_path / split / 'labels').mkdir(parents=True, exist_ok=True)
        
        # Process images and annotations
        # Create image ID to filename mapping
        images = {img['id']: img for img in coco['images']}
        
        # Group annotations by image
        ann_by_image = {}
        for ann in coco['annotations']:
            img_id = ann['image_id']
            if img_id not in ann_by_image:
                ann_by_image[img_id] = []
            ann_by_image[img_id].append(ann)
        
        # Convert each image
        total = len(images)
        train_count = int(total * 0.8)
        
        for idx, (img_id, img_info) in enumerate(images.items()):
            split = 'train' if idx < train_count else 'valid'
            
            # Copy image
            src_img = cvat_path / "images" / img_info['file_name']
            if not src_img.exists():
                src_img = cvat_path / img_info['file_name']
            
            if src_img.exists():
                dst_img = output_path / split / 'images' / img_info['file_name']
                shutil.copy(src_img, dst_img)
            
            # Convert annotations to YOLO format
            img_w, img_h = img_info['width'], img_info['height']
            
            label_file = output_path / split / 'labels' / (
                Path(img_info['file_name']).stem + '.txt'
            )
            
            with open(label_file, 'w') as f:
                for ann in ann_by_image.get(img_id, []):
                    # COCO bbox: [x, y, width, height] (top-left corner)
                    bbox = ann['bbox']
                    
                    # Convert to YOLO: [class, x_center, y_center, width, height] (normalized)
                    x_center = (bbox[0] + bbox[2] / 2) / img_w
                    y_center = (bbox[1] + bbox[3] / 2) / img_h
                    w = bbox[2] / img_w
                    h = bbox[3] / img_h
                    
                    # Map category ID to class index
                    class_idx = list(categories.keys()).index(ann['category_id'])
                    
                    f.write(f"{class_idx} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
        
        # Write data.yaml
        with open(output_path / 'data.yaml', 'w') as f:
            yaml.dump(data_yaml, f)
        
        print(f"✅ Converted {total} images ({train_count} train, {total - train_count} valid)")
    
    elif format_type == "yolo":
        # CVAT YOLO export is already in correct format
        # Just copy and create data.yaml if missing
        shutil.copytree(cvat_path, output_path, dirs_exist_ok=True)
        
        if not (output_path / 'data.yaml').exists():
            # Try to infer classes from label files
            label_files = list((output_path / 'train' / 'labels').glob('*.txt'))
            if label_files:
                classes = set()
                for lf in label_files[:100]:  # Sample first 100
                    with open(lf) as f:
                        for line in f:
                            classes.add(int(line.split()[0]))
                
                data_yaml = {
                    'path': str(output_path.absolute()),
                    'train': 'train/images',
                    'val': 'valid/images',
                    'names': {i: f'class_{i}' for i in sorted(classes)}
                }
                
                with open(output_path / 'data.yaml', 'w') as f:
                    yaml.dump(data_yaml, f)
    
    return str(output_path)


def train_yolov8(
    data_yaml: str,
    model_size: str = "n",  # n, s, m, l, x
    epochs: int = 100,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "0",
    project: str = "gazebo_detector",
    name: str = "train",
    resume: bool = False,
    pretrained: Optional[str] = None
) -> str:
    """Train YOLOv8 model."""
    from ultralytics import YOLO
    
    print(f"🚀 Starting YOLOv8{model_size} training")
    print(f"   Data: {data_yaml}")
    print(f"   Epochs: {epochs}, Image size: {imgsz}, Batch: {batch}")
    
    # Load model
    if pretrained and Path(pretrained).exists():
        model = YOLO(pretrained)
        print(f"   Using pretrained weights: {pretrained}")
    else:
        model = YOLO(f"yolov8{model_size}.pt")
    
    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project,
        name=name,
        resume=resume,
        # Augmentation settings
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        shear=2.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        # Training settings
        patience=50,
        save=True,
        save_period=10,
        val=True,
        plots=True,
    )
    
    # Best weights path
    best_weights = Path(project) / name / "weights" / "best.pt"
    print(f"✅ Training complete! Best weights: {best_weights}")
    
    return str(best_weights)


def export_model(
    weights_path: str,
    formats: List[str] = ["onnx", "torchscript"],
    imgsz: int = 640,
    half: bool = False  # FP16 quantization
) -> Dict[str, str]:
    """Export model to different formats for deployment."""
    from ultralytics import YOLO
    
    print(f"📦 Exporting model: {weights_path}")
    
    model = YOLO(weights_path)
    exported = {}
    
    for fmt in formats:
        print(f"   Exporting to {fmt}...")
        export_path = model.export(
            format=fmt,
            imgsz=imgsz,
            half=half,
            simplify=True if fmt == "onnx" else False
        )
        exported[fmt] = export_path
        print(f"   ✅ {fmt}: {export_path}")
    
    return exported


def evaluate_model(
    weights_path: str,
    data_yaml: str,
    imgsz: int = 640,
    batch: int = 32,
    device: str = "0"
) -> Dict:
    """Evaluate model on validation set."""
    from ultralytics import YOLO
    
    print(f"📊 Evaluating model: {weights_path}")
    
    model = YOLO(weights_path)
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        batch=batch,
        device=device,
        split='val'
    )
    
    results = {
        'mAP50': float(metrics.box.map50),
        'mAP50-95': float(metrics.box.map),
        'precision': float(metrics.box.mp),
        'recall': float(metrics.box.mr),
    }
    
    print(f"   mAP@0.5: {results['mAP50']:.4f}")
    print(f"   mAP@0.5:0.95: {results['mAP50-95']:.4f}")
    print(f"   Precision: {results['precision']:.4f}")
    print(f"   Recall: {results['recall']:.4f}")
    
    return results


def prepare_for_ros(
    weights_path: str,
    package_path: str,
    model_name: str = "best"
) -> str:
    """Copy model to ROS package directory."""
    src = Path(weights_path)
    dst_dir = Path(package_path) / "models"
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    dst = dst_dir / f"{model_name}.pt"
    shutil.copy(src, dst)
    
    # Also copy ONNX if exists
    onnx_src = src.parent / "best.onnx"
    if onnx_src.exists():
        shutil.copy(onnx_src, dst_dir / f"{model_name}.onnx")
    
    print(f"✅ Model copied to ROS package: {dst}")
    return str(dst)


def main():
    parser = argparse.ArgumentParser(
        description="Train object detection models for Gazebo simulation"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # Download from Roboflow
    roboflow_parser = subparsers.add_parser('roboflow', help='Download from Roboflow')
    roboflow_parser.add_argument('--api-key', required=True, help='Roboflow API key')
    roboflow_parser.add_argument('--workspace', required=True, help='Workspace name')
    roboflow_parser.add_argument('--project', required=True, help='Project name')
    roboflow_parser.add_argument('--version', type=int, default=1, help='Dataset version')
    roboflow_parser.add_argument('--output', default='./dataset', help='Output directory')
    
    # Download COCO subset
    coco_parser = subparsers.add_parser('coco', help='Download COCO subset')
    coco_parser.add_argument('--classes', nargs='+', required=True, help='Class names')
    coco_parser.add_argument('--max-samples', type=int, default=1000)
    coco_parser.add_argument('--output', default='./coco_subset')
    
    # Convert CVAT
    cvat_parser = subparsers.add_parser('cvat', help='Convert CVAT export')
    cvat_parser.add_argument('--input', required=True, help='CVAT export directory')
    cvat_parser.add_argument('--output', default='./cvat_converted')
    cvat_parser.add_argument('--format', choices=['coco', 'yolo'], default='coco')
    
    # Train
    train_parser = subparsers.add_parser('train', help='Train YOLOv8')
    train_parser.add_argument('--data', required=True, help='Path to data.yaml')
    train_parser.add_argument('--model', default='n', choices=['n', 's', 'm', 'l', 'x'])
    train_parser.add_argument('--epochs', type=int, default=100)
    train_parser.add_argument('--imgsz', type=int, default=640)
    train_parser.add_argument('--batch', type=int, default=16)
    train_parser.add_argument('--device', default='0')
    train_parser.add_argument('--project', default='gazebo_detector')
    train_parser.add_argument('--name', default='train')
    train_parser.add_argument('--pretrained', help='Path to pretrained weights')
    train_parser.add_argument('--resume', action='store_true')
    
    # Export
    export_parser = subparsers.add_parser('export', help='Export model')
    export_parser.add_argument('--weights', required=True, help='Path to weights')
    export_parser.add_argument('--formats', nargs='+', default=['onnx'])
    export_parser.add_argument('--imgsz', type=int, default=640)
    export_parser.add_argument('--half', action='store_true', help='FP16 quantization')
    
    # Evaluate
    eval_parser = subparsers.add_parser('eval', help='Evaluate model')
    eval_parser.add_argument('--weights', required=True)
    eval_parser.add_argument('--data', required=True)
    eval_parser.add_argument('--device', default='0')
    
    # Deploy to ROS
    deploy_parser = subparsers.add_parser('deploy', help='Deploy to ROS package')
    deploy_parser.add_argument('--weights', required=True)
    deploy_parser.add_argument('--package', required=True, help='ROS package path')
    deploy_parser.add_argument('--name', default='best')
    
    # Full pipeline
    pipeline_parser = subparsers.add_parser('pipeline', help='Run full pipeline')
    pipeline_parser.add_argument('--source', required=True, 
                                 choices=['roboflow', 'coco', 'cvat'])
    pipeline_parser.add_argument('--config', required=True, help='Config YAML file')
    
    args = parser.parse_args()
    
    if args.command == 'roboflow':
        download_from_roboflow(
            args.api_key, args.workspace, args.project, 
            args.version, args.output
        )
    
    elif args.command == 'coco':
        download_coco_subset(args.classes, args.max_samples, args.output)
    
    elif args.command == 'cvat':
        convert_cvat_to_yolo(args.input, args.output, args.format)
    
    elif args.command == 'train':
        train_yolov8(
            args.data, args.model, args.epochs, args.imgsz,
            args.batch, args.device, args.project, args.name,
            args.resume, args.pretrained
        )
    
    elif args.command == 'export':
        export_model(args.weights, args.formats, args.imgsz, args.half)
    
    elif args.command == 'eval':
        evaluate_model(args.weights, args.data, device=args.device)
    
    elif args.command == 'deploy':
        prepare_for_ros(args.weights, args.package, args.name)
    
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
