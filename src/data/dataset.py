"""
Dataset Classes for LiDAR Point Clouds
Supports ALS, MLS, and TLS modalities
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, Optional, List, Dict
import glob
from pathlib import Path

from .preprocessing import PointCloudPreprocessor, create_preprocessor_for_modality


class LidarDataset(Dataset):
    """
    Dataset class for LiDAR point clouds
    Supports single modality or multi-modal data
    """
    
    def __init__(
        self,
        data_dir: str,
        modality: str = 'unified',  # 'ALS', 'MLS', 'TLS', or 'unified'
        split: str = 'train',  # 'train', 'val', 'test'
        num_points: Optional[int] = None,
        preprocess: bool = True,
        augment: bool = False
    ):
        """
        Args:
            data_dir: Directory containing point cloud data
            modality: Data modality ('ALS', 'MLS', 'TLS', or 'unified')
            split: Data split ('train', 'val', 'test')
            num_points: Number of points to sample
            preprocess: Whether to apply preprocessing
            augment: Whether to apply data augmentation (only for training)
        """
        self.data_dir = Path(data_dir)
        self.modality = modality.upper()
        self.split = split
        self.num_points = num_points
        self.preprocess = preprocess
        self.augment = augment and (split == 'train')
        
        # Create preprocessor
        if self.preprocess:
            if self.modality == 'UNIFIED':
                # For unified, use different preprocessors for each modality
                self.preprocessor_als = create_preprocessor_for_modality('ALS', num_points)
                self.preprocessor_mls = create_preprocessor_for_modality('MLS', num_points)
                self.preprocessor_tls = create_preprocessor_for_modality('TLS', num_points)
            else:
                self.preprocessor = create_preprocessor_for_modality(self.modality, num_points)
        
        # Load data file paths
        self.data_files = self._load_data_files()
        
        print(f"Loaded {len(self.data_files)} {self.modality} {self.split} samples")
    
    def _load_data_files(self) -> List[Dict]:
        """
        Load data file paths
        Expected structure:
        data_dir/
          ALS/
            train/
            val/
            test/
          MLS/
            train/
            val/
            test/
          TLS/
            train/
            val/
            test/
        """
        data_files = []
        
        if self.modality == 'UNIFIED':
            # Load unified data (ALS, MLS, TLS together)
            for modality_name in ['ALS', 'MLS', 'TLS']:
                modality_dir = self.data_dir / modality_name / self.split
                if not modality_dir.exists():
                    print(f"Warning: {modality_dir} does not exist")
                    continue
                
                # Find all .npy or .ply files
                files = list(modality_dir.glob('*.npy')) + list(modality_dir.glob('*.ply'))
                
                for file_path in files:
                    # Try to find corresponding label file
                    label_file = file_path.parent / f"{file_path.stem}_labels.npy"
                    if not label_file.exists():
                        label_file = file_path.parent / f"{file_path.stem}.labels"
                    
                    data_files.append({
                        'points': str(file_path),
                        'labels': str(label_file) if label_file.exists() else None,
                        'modality': modality_name
                    })
        else:
            # Load single modality data
            modality_dir = self.data_dir / self.modality / self.split
            if not modality_dir.exists():
                raise ValueError(f"Data directory not found: {modality_dir}")
            
            # Find all .npy or .ply files
            files = list(modality_dir.glob('*.npy')) + list(modality_dir.glob('*.ply'))
            
            for file_path in files:
                # Try to find corresponding label file
                label_file = file_path.parent / f"{file_path.stem}_labels.npy"
                if not label_file.exists():
                    label_file = file_path.parent / f"{file_path.stem}.labels"
                
                data_files.append({
                    'points': str(file_path),
                    'labels': str(label_file) if label_file.exists() else None,
                    'modality': self.modality
                })
        
        return data_files
    
    def _load_point_cloud(self, file_path: str) -> np.ndarray:
        """
        Load point cloud from file
        Supports .npy, .ply formats
        """
        file_path = Path(file_path)
        
        if file_path.suffix == '.npy':
            points = np.load(file_path)
        elif file_path.suffix == '.ply':
            import open3d as o3d
            pcd = o3d.io.read_point_cloud(str(file_path))
            points = np.asarray(pcd.points)
            # Try to get colors/intensity if available
            if pcd.has_colors():
                colors = np.asarray(pcd.colors) * 255.0
                points = np.concatenate([points, colors], axis=1)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        return points
    
    def _load_labels(self, file_path: str, num_points: int) -> np.ndarray:
        """
        Load labels from file
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            # Create dummy labels (all non-tree)
            return np.zeros(num_points, dtype=np.int64)
        
        if file_path.suffix == '.npy':
            labels = np.load(file_path)
        else:
            # Try to read as text file
            labels = np.loadtxt(file_path, dtype=np.int64)
        
        return labels
    
    def _augment_point_cloud(
        self,
        points: np.ndarray
    ) -> np.ndarray:
        """
        Apply data augmentation to point cloud
        """
        if not self.augment:
            return points
        
        # Random rotation around z-axis
        theta = np.random.uniform(0, 2 * np.pi)
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        rotation_matrix = np.array([
            [cos_theta, -sin_theta, 0],
            [sin_theta, cos_theta, 0],
            [0, 0, 1]
        ])
        
        xyz = points[:, :3]
        xyz_rotated = xyz @ rotation_matrix.T
        points_aug = points.copy()
        points_aug[:, :3] = xyz_rotated
        
        # Random scaling
        scale = np.random.uniform(0.8, 1.2)
        points_aug[:, :3] *= scale
        
        # Random jittering
        jitter = np.random.normal(0, 0.01, size=points_aug[:, :3].shape)
        points_aug[:, :3] += jitter
        
        return points_aug
    
    def __len__(self) -> int:
        return len(self.data_files)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        Get a single data sample
        """
        data_file = self.data_files[idx]
        
        # Load point cloud
        points = self._load_point_cloud(data_file['points'])
        
        # Load labels
        if data_file['labels']:
            labels = self._load_labels(data_file['labels'], len(points))
        else:
            labels = np.zeros(len(points), dtype=np.int64)
        
        # Preprocess
        if self.preprocess:
            if self.modality == 'UNIFIED':
                # Use modality-specific preprocessor
                modality = data_file['modality']
                if modality == 'ALS':
                    preprocessor = self.preprocessor_als
                elif modality == 'MLS':
                    preprocessor = self.preprocessor_mls
                else:  # TLS
                    preprocessor = self.preprocessor_tls
                points, labels, _ = preprocessor(points, labels)
            else:
                points, labels, _ = self.preprocessor(points, labels)
        
        # Augment
        if self.augment:
            points = self._augment_point_cloud(points)
        
        # Convert to torch tensors
        points = torch.from_numpy(points).float()
        labels = torch.from_numpy(labels).long()
        
        # Ensure points is 2D
        if points.ndim == 1:
            points = points.unsqueeze(1)
        
        # Ensure at least XYZ coordinates
        if len(points.shape) < 2 or points.shape[1] < 3:
            # Pad with zeros or reshape
            if points.ndim == 1:
                points = points.reshape(-1, 3)
            else:
                padded_points = torch.zeros(points.shape[0], 3)
                if points.shape[1] > 0:
                    padded_points[:, :min(points.shape[1], 3)] = points[:, :min(points.shape[1], 3)]
                points = padded_points
        elif points.shape[1] > 3:
            # Keep only XYZ for now (can extend to use additional features)
            points = points[:, :3]
        
        return {
            'points': points,
            'labels': labels,
            'modality': data_file['modality'] if self.modality == 'UNIFIED' else self.modality
        }


def create_unified_sample(
    als_data: Dict,
    mls_data: Dict,
    tls_data: Dict,
    num_points: Optional[int] = None
) -> Dict:
    """
    Create a unified sample from ALS, MLS, and TLS data
    """
    # Pad/truncate to same number of points
    max_n = max(
        als_data['points'].shape[0],
        mls_data['points'].shape[0],
        tls_data['points'].shape[0]
    )
    
    if num_points is not None:
        max_n = min(max_n, num_points)
    
    def pad_or_sample(points, labels, target_n):
        n = len(points)
        if n >= target_n:
            # Random sample
            indices = np.random.choice(n, target_n, replace=False)
            return points[indices], labels[indices]
        else:
            # Pad with zeros
            padded_points = np.zeros((target_n, points.shape[1]))
            padded_points[:n] = points
            padded_labels = np.zeros(target_n, dtype=labels.dtype)
            padded_labels[:n] = labels
            return padded_points, padded_labels
    
    als_points, als_labels = pad_or_sample(
        als_data['points'], als_data['labels'], max_n
    )
    mls_points, mls_labels = pad_or_sample(
        mls_data['points'], mls_data['labels'], max_n
    )
    tls_points, tls_labels = pad_or_sample(
        tls_data['points'], tls_data['labels'], max_n
    )
    
    return {
        'als_points': torch.from_numpy(als_points).float(),
        'als_labels': torch.from_numpy(als_labels).long(),
        'mls_points': torch.from_numpy(mls_points).float(),
        'mls_labels': torch.from_numpy(mls_labels).long(),
        'tls_points': torch.from_numpy(tls_points).float(),
        'tls_labels': torch.from_numpy(tls_labels).long(),
    }


if __name__ == "__main__":
    # Test dataset
    print("Dataset test - creating dummy data...")
    
    # Create dummy dataset directory structure
    test_dir = Path("/tmp/test_lidar_data")
    test_dir.mkdir(exist_ok=True)
    
    for modality in ['ALS', 'MLS', 'TLS']:
        for split in ['train', 'val', 'test']:
            split_dir = test_dir / modality / split
            split_dir.mkdir(parents=True, exist_ok=True)
            
            # Create dummy point cloud
            points = np.random.randn(1000, 3)
            labels = np.random.randint(0, 2, 1000)
            
            np.save(split_dir / "sample1.npy", points)
            np.save(split_dir / "sample1_labels.npy", labels)
    
    # Test single modality dataset
    print("\nTesting single modality dataset...")
    dataset_als = LidarDataset(
        str(test_dir),
        modality='ALS',
        split='train',
        num_points=512,
        preprocess=True,
        augment=True
    )
    
    sample = dataset_als[0]
    print(f"Sample keys: {sample.keys()}")
    print(f"Points shape: {sample['points'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")
    
    print("\nDataset tests passed!")

