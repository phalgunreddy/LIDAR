"""
Evaluation Metrics for Tree Segmentation
Implements OA, F1-Score, and IoU as per the paper
"""

import torch
import numpy as np
from typing import Dict, Tuple


def calculate_metrics(pred, target, num_classes=2) -> Dict[str, float]:
    """
    Calculate all evaluation metrics
    
    Args:
        pred: Predictions [B, N, num_classes] (logits) or [B, N] (class indices)
        target: Ground truth [B, N] (class indices)
        num_classes: Number of classes
    Returns:
        Dictionary of metrics
    """
    # Convert predictions to class indices if needed
    if pred.dim() == 3:
        pred = torch.argmax(pred, dim=-1)
    
    # Flatten
    pred_flat = pred.view(-1).cpu().numpy()
    target_flat = target.view(-1).cpu().numpy()
    
    # Calculate metrics
    metrics = {}
    
    # Overall Accuracy (OA)
    metrics['OA'] = overall_accuracy(pred_flat, target_flat)
    
    # F1-Score
    metrics['F1'] = f1_score(pred_flat, target_flat, num_classes)
    
    # IoU
    metrics['IoU'] = iou(pred_flat, target_flat, num_classes)
    
    # Per-class metrics
    for c in range(num_classes):
        metrics[f'F1_class_{c}'] = f1_score_class(pred_flat, target_flat, c)
        metrics[f'IoU_class_{c}'] = iou_class(pred_flat, target_flat, c)
    
    return metrics


def overall_accuracy(pred, target):
    """
    Calculate Overall Accuracy (OA)
    
    Args:
        pred: Predictions [N] (class indices)
        target: Ground truth [N] (class indices)
    Returns:
        Overall accuracy
    """
    correct = (pred == target).sum()
    total = len(pred)
    return correct / total if total > 0 else 0.0


def f1_score(pred, target, num_classes=2):
    """
    Calculate macro-averaged F1-Score
    
    Args:
        pred: Predictions [N] (class indices)
        target: Ground truth [N] (class indices)
        num_classes: Number of classes
    Returns:
        Macro-averaged F1-Score
    """
    f1_scores = []
    for c in range(num_classes):
        f1_c = f1_score_class(pred, target, c)
        f1_scores.append(f1_c)
    
    return np.mean(f1_scores)


def f1_score_class(pred, target, class_idx):
    """
    Calculate F1-Score for a specific class
    
    Args:
        pred: Predictions [N] (class indices)
        target: Ground truth [N] (class indices)
        class_idx: Class index
    Returns:
        F1-Score for the class
    """
    tp = ((pred == class_idx) & (target == class_idx)).sum()
    fp = ((pred == class_idx) & (target != class_idx)).sum()
    fn = ((pred != class_idx) & (target == class_idx)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return f1


def iou(pred, target, num_classes=2):
    """
    Calculate mean Intersection over Union (mIoU)
    
    Args:
        pred: Predictions [N] (class indices)
        target: Ground truth [N] (class indices)
        num_classes: Number of classes
    Returns:
        Mean IoU
    """
    ious = []
    for c in range(num_classes):
        iou_c = iou_class(pred, target, c)
        ious.append(iou_c)
    
    return np.mean(ious)


def iou_class(pred, target, class_idx):
    """
    Calculate IoU for a specific class
    
    Args:
        pred: Predictions [N] (class indices)
        target: Ground truth [N] (class indices)
        class_idx: Class index
    Returns:
        IoU for the class
    """
    intersection = ((pred == class_idx) & (target == class_idx)).sum()
    union = ((pred == class_idx) | (target == class_idx)).sum()
    
    iou = intersection / union if union > 0 else 0.0
    
    return iou


class OverallAccuracy:
    """Wrapper class for Overall Accuracy metric"""
    
    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            if pred.dim() == 3:
                pred = torch.argmax(pred, dim=-1)
            pred = pred.view(-1).cpu().numpy()
            target = target.view(-1).cpu().numpy()
        
        return overall_accuracy(pred, target)


class F1Score:
    """Wrapper class for F1-Score metric"""
    
    def __init__(self, num_classes=2):
        self.num_classes = num_classes
    
    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            if pred.dim() == 3:
                pred = torch.argmax(pred, dim=-1)
            pred = pred.view(-1).cpu().numpy()
            target = target.view(-1).cpu().numpy()
        
        return f1_score(pred, target, self.num_classes)


class IoU:
    """Wrapper class for IoU metric"""
    
    def __init__(self, num_classes=2):
        self.num_classes = num_classes
    
    def __call__(self, pred, target):
        if isinstance(pred, torch.Tensor):
            if pred.dim() == 3:
                pred = torch.argmax(pred, dim=-1)
            pred = pred.view(-1).cpu().numpy()
            target = target.view(-1).cpu().numpy()
        
        return iou(pred, target, self.num_classes)


if __name__ == "__main__":
    # Test metrics
    print("Testing evaluation metrics...")
    
    # Create dummy predictions and targets
    num_classes = 2
    pred = torch.randint(0, num_classes, (1000,))
    target = torch.randint(0, num_classes, (1000,))
    
    # Calculate metrics
    metrics = calculate_metrics(pred, target, num_classes)
    
    print(f"Overall Accuracy: {metrics['OA']:.4f}")
    print(f"F1-Score: {metrics['F1']:.4f}")
    print(f"IoU: {metrics['IoU']:.4f}")
    
    for c in range(num_classes):
        print(f"F1-Score (Class {c}): {metrics[f'F1_class_{c}']:.4f}")
        print(f"IoU (Class {c}): {metrics[f'IoU_class_{c}']:.4f}")
    
    print("\nMetrics test passed!")

