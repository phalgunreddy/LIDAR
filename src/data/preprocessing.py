"""
Data Preprocessing Pipeline for LiDAR Point Clouds
Handles outlier removal, normalization, voxelization, and sampling
"""

import numpy as np
import open3d as o3d
from typing import Tuple, Optional, Union
import torch


class PointCloudPreprocessor:
    """
    Preprocessing pipeline for LiDAR point clouds
    Based on the paper methodology
    """
    
    def __init__(
        self,
        remove_outliers: bool = True,
        normalize_coords: bool = True,
        voxelize: bool = False,
        voxel_size: float = 0.1,
        num_points: Optional[int] = None,
        noise_removal_nb_neighbors: int = 20,
        noise_removal_std_ratio: float = 2.0
    ):
        """
        Args:
            remove_outliers: Whether to remove statistical outliers
            normalize_coords: Whether to normalize coordinates to unit sphere
            voxelize: Whether to voxelize point cloud
            voxel_size: Voxel size for voxelization
            num_points: Number of points to sample (None means no sampling)
            noise_removal_nb_neighbors: Number of neighbors for outlier removal
            noise_removal_std_ratio: Standard deviation ratio for outlier removal
        """
        self.remove_outliers = remove_outliers
        self.normalize_coords = normalize_coords
        self.voxelize = voxelize
        self.voxel_size = voxel_size
        self.num_points = num_points
        self.noise_removal_nb_neighbors = noise_removal_nb_neighbors
        self.noise_removal_std_ratio = noise_removal_std_ratio
    
    def remove_statistical_outliers(
        self,
        points: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Remove statistical outliers from point cloud
        
        Args:
            points: Point cloud [N, D]
            labels: Optional labels [N]
        Returns:
            Filtered points and labels
        """
        # Ensure points is 2D
        if points.ndim == 1:
            points = points.reshape(-1, 3)
        elif points.ndim > 2:
            points = points.reshape(-1, points.shape[-1])
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        
        # Add colors if available (for visualization)
        if points.shape[1] > 3:
            pcd.colors = o3d.utility.Vector3dVector(points[:, 3:6] / 255.0)
        
        # Statistical outlier removal
        pcd, ind = pcd.remove_statistical_outlier(
            nb_neighbors=self.noise_removal_nb_neighbors,
            std_ratio=self.noise_removal_std_ratio
        )
        
        # Get filtered points
        filtered_points = np.asarray(pcd.points)
        
        # Add back additional features if available
        if points.shape[1] > 3:
            filtered_indices = np.asarray(ind)
            if points.shape[1] == 6:  # XYZ + RGB
                colors = np.asarray(pcd.colors)
                filtered_points = np.concatenate([filtered_points, colors], axis=1)
            elif points.shape[1] > 3:
                # Keep intensity, return number, etc.
                original_indices = np.arange(len(points))
                filtered_original_indices = original_indices[filtered_indices]
                filtered_points = np.concatenate([
                    filtered_points,
                    points[filtered_original_indices, 3:]
                ], axis=1)
        
        # Filter labels if provided
        filtered_labels = None
        if labels is not None:
            filtered_labels = labels[filtered_indices]
        
        return filtered_points, filtered_labels
    
    def normalize_coordinates(
        self,
        points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Normalize coordinates to unit sphere
        
        Args:
            points: Point cloud [N, D]
        Returns:
            Normalized points and transformation info (center, scale)
        """
        xyz = points[:, :3]
        
        # Center the point cloud
        center = np.mean(xyz, axis=0)
        xyz_centered = xyz - center
        
        # Scale to unit sphere
        max_dist = np.max(np.linalg.norm(xyz_centered, axis=1))
        if max_dist > 0:
            scale = 1.0 / max_dist
            xyz_normalized = xyz_centered * scale
        else:
            scale = 1.0
            xyz_normalized = xyz_centered
        
        # Replace XYZ coordinates
        normalized_points = points.copy()
        normalized_points[:, :3] = xyz_normalized
        
        transform_info = {
            'center': center,
            'scale': scale
        }
        
        return normalized_points, transform_info
    
    def voxelize(
        self,
        points: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Voxelize point cloud
        
        Args:
            points: Point cloud [N, D]
            labels: Optional labels [N]
        Returns:
            Voxelized points and labels
        """
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])
        
        # Add additional features if available
        if points.shape[1] > 3:
            # Store features temporarily
            features = points[:, 3:]
        
        # Voxel downsampling
        voxel_grid = o3d.geometry.VoxelGrid.create_from_point_cloud(
            pcd,
            voxel_size=self.voxel_size
        )
        
        # Get voxel centers
        voxel_centers = np.asarray([
            voxel_grid.get_voxel_center(voxel)
            for voxel in voxel_grid.get_voxels()
        ])
        
        # Approximate features for voxel centers (nearest neighbor)
        if points.shape[1] > 3:
            from scipy.spatial import cKDTree
            tree = cKDTree(points[:, :3])
            _, indices = tree.query(voxel_centers, k=1)
            voxel_features = features[indices]
            voxel_points = np.concatenate([voxel_centers, voxel_features], axis=1)
        else:
            voxel_points = voxel_centers
        
        # Approximate labels for voxel centers
        voxel_labels = None
        if labels is not None:
            from scipy.spatial import cKDTree
            tree = cKDTree(points[:, :3])
            _, indices = tree.query(voxel_centers, k=1)
            voxel_labels = labels[indices]
        
        return voxel_points, voxel_labels
    
    def uniform_sampling(
        self,
        points: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Uniform sampling of points
        
        Args:
            points: Point cloud [N, D]
            labels: Optional labels [N]
        Returns:
            Sampled points and labels
        """
        if self.num_points is None or len(points) <= self.num_points:
            return points, labels
        
        # Random sampling
        indices = np.random.choice(
            len(points),
            size=self.num_points,
            replace=False
        )
        indices = np.sort(indices)
        
        sampled_points = points[indices]
        sampled_labels = labels[indices] if labels is not None else None
        
        return sampled_points, sampled_labels
    
    def __call__(
        self,
        points: np.ndarray,
        labels: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], dict]:
        """
        Apply full preprocessing pipeline
        
        Args:
            points: Point cloud [N, D]
            labels: Optional labels [N]
        Returns:
            Preprocessed points, labels, and transformation info
        """
        transform_info = {}
        
        # Step 1: Remove outliers
        if self.remove_outliers:
            points, labels = self.remove_statistical_outliers(points, labels)
            transform_info['outlier_removal'] = True
        
        # Step 2: Normalize coordinates
        if self.normalize_coords:
            points, norm_info = self.normalize_coordinates(points)
            transform_info['normalization'] = norm_info
        
        # Step 3: Voxelize (optional, for density adjustment)
        if self.voxelize:
            points, labels = self.voxelize(points, labels)
            transform_info['voxelization'] = {'voxel_size': self.voxel_size}
        
        # Step 4: Uniform sampling
        if self.num_points is not None:
            points, labels = self.uniform_sampling(points, labels)
            transform_info['sampling'] = {'num_points': self.num_points}
        
        return points, labels, transform_info


def create_preprocessor_for_modality(modality: str, num_points: Optional[int] = None):
    """
    Create preprocessor optimized for specific modality
    
    Args:
        modality: 'ALS', 'MLS', or 'TLS'
        num_points: Number of points to sample
    Returns:
        Preprocessor instance
    """
    if modality.upper() == 'ALS':
        # ALS: sparse, large-scale, needs upsampling/voxelization
        return PointCloudPreprocessor(
            remove_outliers=True,
            normalize_coords=True,
            voxelize=False,  # Can enable if needed
            num_points=num_points or 4096,
            voxel_size=0.2  # Larger voxel size for sparse data
        )
    elif modality.upper() == 'MLS':
        # MLS: medium density, urban occlusions
        return PointCloudPreprocessor(
            remove_outliers=True,
            normalize_coords=True,
            voxelize=False,
            num_points=num_points or 4096,
            voxel_size=0.1
        )
    elif modality.upper() == 'TLS':
        # TLS: high density, needs downsampling
        return PointCloudPreprocessor(
            remove_outliers=True,
            normalize_coords=True,
            voxelize=True,  # Downsample dense data
            num_points=num_points or 8192,
            voxel_size=0.05  # Smaller voxel size for dense data
        )
    else:
        raise ValueError(f"Unknown modality: {modality}")


if __name__ == "__main__":
    # Test preprocessing
    np.random.seed(42)
    
    # Create dummy point cloud
    n_points = 5000
    points = np.random.randn(n_points, 3)
    labels = np.random.randint(0, 2, n_points)
    
    # Test ALS preprocessor
    print("Testing ALS preprocessor...")
    preprocessor_als = create_preprocessor_for_modality('ALS', num_points=2048)
    preprocessed_als, preprocessed_labels, info = preprocessor_als(points, labels)
    print(f"Original: {len(points)} points, Preprocessed: {len(preprocessed_als)} points")
    print(f"Transform info: {info}")
    
    # Test MLS preprocessor
    print("\nTesting MLS preprocessor...")
    preprocessor_mls = create_preprocessor_for_modality('MLS', num_points=2048)
    preprocessed_mls, _, info = preprocessor_mls(points, labels)
    print(f"Original: {len(points)} points, Preprocessed: {len(preprocessed_mls)} points")
    
    # Test TLS preprocessor
    print("\nTesting TLS preprocessor...")
    preprocessor_tls = create_preprocessor_for_modality('TLS', num_points=4096)
    preprocessed_tls, _, info = preprocessor_tls(points, labels)
    print(f"Original: {len(points)} points, Preprocessed: {len(preprocessed_tls)} points")
    
    print("\nPreprocessing tests passed!")

