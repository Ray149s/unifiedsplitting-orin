"""
Accuracy measurement for UnifiedSplitting.

Measures Top-1 and Top-5 accuracy on ImageNet validation/training data.
Verifies both baseline and split produce identical AND correct predictions.

Usage:
    python3 -m src.bench.accuracy --model resnet18 --num_images 1000
    python3 -m src.bench.accuracy --model resnet50 --num_images 1000 --split val
    python3 -m src.bench.accuracy --model resnet18 --split val --num_images 5000
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import torchvision.transforms as transforms
from PIL import Image

from src.models.resnet import get_model, make_split_resnet18, make_split_resnet50
from src.pipeline.split_fc import SplitPipeline


# Standard ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transform():
    """Get standard ImageNet preprocessing transform."""
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def load_image(image_path: str, transform) -> torch.Tensor:
    """Load and preprocess a single image."""
    img = Image.open(image_path).convert('RGB')
    return transform(img)


def build_synset_to_idx(train_dir: str) -> dict:
    """
    Build mapping from synset names to class indices.

    Uses the training directory structure where folders are synset IDs,
    sorted alphabetically to match torchvision's class ordering.
    """
    train_path = Path(train_dir)
    synsets = sorted([d.name for d in train_path.iterdir() if d.is_dir()])
    return {synset: idx for idx, synset in enumerate(synsets)}


def parse_val_annotation(xml_path: str) -> str:
    """Parse XML annotation file to extract synset ID."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    # Get the first object's name (synset ID)
    obj = root.find('object')
    if obj is not None:
        name = obj.find('name')
        if name is not None:
            return name.text
    return None


def find_val_images_with_labels(data_root: str, num_images: int, synset_to_idx: dict) -> list:
    """
    Find validation images with their ground truth labels from XML annotations.

    Returns list of (image_path, class_index) tuples.
    """
    val_img_dir = Path(data_root) / 'Data' / 'CLS-LOC' / 'val'
    val_ann_dir = Path(data_root) / 'Annotations' / 'CLS-LOC' / 'val'

    images_with_labels = []

    # Get sorted list of annotation files
    ann_files = sorted(val_ann_dir.glob('*.xml'))

    for ann_file in ann_files[:num_images]:
        # Parse annotation to get synset
        synset = parse_val_annotation(str(ann_file))
        if synset is None or synset not in synset_to_idx:
            continue

        # Get corresponding image file
        img_name = ann_file.stem + '.JPEG'
        img_path = val_img_dir / img_name

        if img_path.exists():
            images_with_labels.append((str(img_path), synset_to_idx[synset]))

    return images_with_labels


def find_train_images_with_labels(data_root: str, num_images: int, synset_to_idx: dict) -> list:
    """
    Find training images with their ground truth labels from folder structure.

    Returns list of (image_path, class_index) tuples.
    """
    train_dir = Path(data_root) / 'Data' / 'CLS-LOC' / 'train'
    extensions = {'.jpg', '.jpeg', '.png', '.JPEG', '.JPG', '.PNG'}

    images_with_labels = []

    for synset, class_idx in sorted(synset_to_idx.items()):
        folder_path = train_dir / synset
        if not folder_path.exists():
            continue

        for img_file in sorted(folder_path.iterdir()):
            if img_file.suffix in extensions:
                images_with_labels.append((str(img_file), class_idx))

            if len(images_with_labels) >= num_images:
                break

        if len(images_with_labels) >= num_images:
            break

    return images_with_labels[:num_images]


def measure_accuracy(model_name: str, data_root: str, split: str, num_images: int) -> dict:
    """
    Measure Top-1 and Top-5 accuracy for both baseline and split models.

    Returns dict with accuracy metrics.
    """
    print(f"\n{'='*60}")
    print(f"Accuracy Measurement: {model_name}")
    print(f"{'='*60}")
    print(f"Data root: {data_root}")
    print(f"Split: {split}")
    print(f"Number of images: {num_images}")
    print()

    # Build synset to index mapping from training folder structure
    train_dir = Path(data_root) / 'Data' / 'CLS-LOC' / 'train'
    print("Building synset to class index mapping...")
    synset_to_idx = build_synset_to_idx(str(train_dir))
    print(f"Found {len(synset_to_idx)} classes")

    # Find images with labels
    print(f"Finding {split} images with labels...")
    if split == 'val':
        images_with_labels = find_val_images_with_labels(data_root, num_images, synset_to_idx)
    else:
        images_with_labels = find_train_images_with_labels(data_root, num_images, synset_to_idx)
    print(f"Found {len(images_with_labels)} images")

    if len(images_with_labels) == 0:
        raise ValueError(f"No images found in {data_root}")

    # Load baseline model
    print(f"\nLoading baseline {model_name} (full GPU)...")
    baseline_model = get_model(model_name, device='cuda')

    # Load split pipeline
    print(f"Loading split {model_name} (GPU backbone + CPU FC)...")
    pipeline = SplitPipeline(model_name, queue_depth=4)

    # Preprocessing
    transform = get_transform()

    # Track results
    total = 0
    baseline_top1 = 0
    baseline_top5 = 0
    split_top1 = 0
    split_top5 = 0
    prediction_matches = 0

    print(f"\nRunning inference on {len(images_with_labels)} images...")

    try:
        for i, (img_path, ground_truth) in enumerate(images_with_labels):
            # Load image
            try:
                img_tensor = load_image(img_path, transform)
            except Exception as e:
                print(f"  Warning: Failed to load {img_path}: {e}")
                continue

            # Add batch dimension and move to GPU
            x = img_tensor.unsqueeze(0).cuda().to(dtype=torch.float32)

            # Baseline inference
            with torch.no_grad(), torch.amp.autocast('cuda', enabled=False):
                baseline_output = baseline_model(x)
            baseline_probs = torch.softmax(baseline_output, dim=1)
            baseline_top5_preds = baseline_probs.topk(5, dim=1).indices[0].tolist()
            baseline_pred = baseline_top5_preds[0]

            # Split inference
            split_output = pipeline.run_sync(x)
            split_probs = torch.softmax(split_output, dim=1)
            split_top5_preds = split_probs.topk(5, dim=1).indices[0].tolist()
            split_pred = split_top5_preds[0]

            total += 1

            # Check baseline accuracy
            if baseline_pred == ground_truth:
                baseline_top1 += 1
            if ground_truth in baseline_top5_preds:
                baseline_top5 += 1

            # Check split accuracy
            if split_pred == ground_truth:
                split_top1 += 1
            if ground_truth in split_top5_preds:
                split_top5 += 1

            # Check prediction match
            if baseline_pred == split_pred:
                prediction_matches += 1

            # Progress
            if (i + 1) % 500 == 0 or (i + 1) == len(images_with_labels):
                print(f"  Processed {i+1}/{len(images_with_labels)} images")
                print(f"    Baseline: Top-1={100*baseline_top1/total:.2f}%, Top-5={100*baseline_top5/total:.2f}%")
                print(f"    Split:    Top-1={100*split_top1/total:.2f}%, Top-5={100*split_top5/total:.2f}%")
                print(f"    Match:    {100*prediction_matches/total:.2f}%")

    finally:
        pipeline.shutdown()

    # Summary
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Dataset: ImageNet {split}")
    print(f"Total images processed: {total}")
    print()
    print(f"Baseline (Full GPU):")
    print(f"  Top-1 Accuracy: {100*baseline_top1/total:.2f}% ({baseline_top1}/{total})")
    print(f"  Top-5 Accuracy: {100*baseline_top5/total:.2f}% ({baseline_top5}/{total})")
    print()
    print(f"Split (GPU Backbone + CPU FC):")
    print(f"  Top-1 Accuracy: {100*split_top1/total:.2f}% ({split_top1}/{total})")
    print(f"  Top-5 Accuracy: {100*split_top5/total:.2f}% ({split_top5}/{total})")
    print()
    print(f"Prediction Agreement: {100*prediction_matches/total:.2f}% ({prediction_matches}/{total})")
    print(f"{'='*60}\n")

    return {
        'model': model_name,
        'split': split,
        'total': total,
        'baseline_top1': baseline_top1,
        'baseline_top5': baseline_top5,
        'baseline_top1_pct': 100 * baseline_top1 / total,
        'baseline_top5_pct': 100 * baseline_top5 / total,
        'split_top1': split_top1,
        'split_top5': split_top5,
        'split_top1_pct': 100 * split_top1 / total,
        'split_top5_pct': 100 * split_top5 / total,
        'prediction_matches': prediction_matches,
        'match_pct': 100 * prediction_matches / total,
    }


def main():
    parser = argparse.ArgumentParser(description='Accuracy measurement for UnifiedSplitting')
    parser.add_argument('--model', type=str, required=True,
                        choices=['resnet18', 'resnet50'],
                        help='Model to measure')
    parser.add_argument('--data_root', type=str,
                        default='/media/ray/6accbf23-79a4-4c49-ae06-1a75472c0eed/ILSVRC',
                        help='Path to ILSVRC root directory')
    parser.add_argument('--split', type=str, default='val',
                        choices=['train', 'val'],
                        help='Dataset split to use')
    parser.add_argument('--num_images', type=int, default=1000,
                        help='Number of images to test')
    args = parser.parse_args()

    result = measure_accuracy(
        model_name=args.model,
        data_root=args.data_root,
        split=args.split,
        num_images=args.num_images,
    )

    # Print summary for easy parsing
    print(f"SUMMARY: {result['model']} on {result['split']} - "
          f"Baseline Top-1: {result['baseline_top1_pct']:.2f}%, "
          f"Split Top-1: {result['split_top1_pct']:.2f}%, "
          f"Match: {result['match_pct']:.2f}%")


if __name__ == '__main__':
    main()
