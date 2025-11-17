"""
Baseline Models for Comparison
PointNet and KPConv implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PointNet(nn.Module):
    """
    PointNet Baseline
    Based on: Qi et al., "PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation"
    Simplified version for tree segmentation
    """
    
    def __init__(self, input_dim=3, num_classes=2, dropout=0.3):
        super().__init__()
        
        # Shared MLP layers
        self.mlp1 = nn.Sequential(
            nn.Conv1d(input_dim, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, 1024, 1),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )
        
        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv1d(1088, 512, 1),  # 64 + 1024 = 1088
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(512, 256, 1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(256, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, num_classes, 1)
        )
    
    def forward(self, x):
        """
        Args:
            x: Point cloud [B, N, D]
        Returns:
            Logits [B, N, num_classes]
        """
        # Transpose for Conv1d: [B, N, D] -> [B, D, N]
        x = x.transpose(1, 2)
        
        # Feature extraction
        local_features = self.mlp1(x)  # [B, 64, N]
        global_features = self.mlp2(local_features)  # [B, 1024, N]
        
        # Global max pooling
        global_max = torch.max(global_features, dim=2, keepdim=True)[0]  # [B, 1024, 1]
        global_max = global_max.expand(-1, -1, x.size(2))  # [B, 1024, N]
        
        # Concatenate local and global features
        concat_features = torch.cat([local_features, global_max], dim=1)  # [B, 1088, N]
        
        # Segmentation
        logits = self.seg_head(concat_features)  # [B, num_classes, N]
        
        # Transpose back: [B, num_classes, N] -> [B, N, num_classes]
        logits = logits.transpose(1, 2)
        
        return logits


class KPConv(nn.Module):
    """
    KPConv Baseline (Simplified)
    Based on: Thomas et al., "KPConv: Flexible and Deformable Convolution for Point Clouds"
    Simplified version using fixed kernel points
    """
    
    def __init__(self, input_dim=3, num_classes=2, num_kernel_points=15, dropout=0.3):
        super().__init__()
        
        self.num_kernel_points = num_kernel_points
        self.input_dim = input_dim
        
        # Define kernel points (fixed positions)
        self.register_buffer('kernel_points', self._create_kernel_points())
        
        # Feature extraction layers
        self.mlp1 = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        
        # KPConv layers
        self.kpconv1 = KPConvLayer(64, 128, num_kernel_points)
        self.kpconv2 = KPConvLayer(128, 256, num_kernel_points)
        self.kpconv3 = KPConvLayer(256, 512, num_kernel_points)
        
        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )
    
    def _create_kernel_points(self):
        """Create fixed kernel point positions"""
        # Simple fixed kernel points in a sphere
        # In practice, these would be learned or optimized
        num_kp = self.num_kernel_points
        angles = torch.linspace(0, 2 * 3.14159, num_kp)
        z = torch.linspace(-1, 1, num_kp)
        radius = 0.5
        
        x = radius * torch.cos(angles)
        y = radius * torch.sin(angles)
        
        kernel_points = torch.stack([x, y, z], dim=1)
        return kernel_points
    
    def forward(self, x):
        """
        Args:
            x: Point cloud [B, N, D]
        Returns:
            Logits [B, N, num_classes]
        """
        B, N, D = x.shape
        
        # Feature extraction
        x_flat = x.view(B * N, D)
        features = self.mlp1(x_flat)  # [B*N, 64]
        features = features.view(B, N, -1)
        
        # KPConv layers (simplified - using local neighborhoods)
        # In practice, would use KNN or ball query for neighbors
        features = self.kpconv1(features, x)  # [B, N, 128]
        features = self.kpconv2(features, x)  # [B, N, 256]
        features = self.kpconv3(features, x)  # [B, N, 512]
        
        # Segmentation
        features_flat = features.view(B * N, -1)
        logits = self.seg_head(features_flat)  # [B*N, num_classes]
        logits = logits.view(B, N, -1)
        
        return logits


class KPConvLayer(nn.Module):
    """Simplified KPConv Layer"""
    
    def __init__(self, in_dim, out_dim, num_kernel_points):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_kernel_points = num_kernel_points
        
        # Weight for each kernel point
        self.weights = nn.Parameter(torch.randn(num_kernel_points, in_dim, out_dim))
        
        # Feature aggregation
        self.mlp = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.BatchNorm1d(out_dim),
            nn.ReLU()
        )
    
    def forward(self, features, points):
        """
        Args:
            features: Point features [B, N, in_dim]
            points: Point coordinates [B, N, 3]
        Returns:
            Output features [B, N, out_dim]
        """
        B, N, D = features.shape
        
        # Simplified KPConv: aggregate features from kernel points
        # In practice, would compute neighbors and weights
        features_flat = features.view(B * N, D)
        
        # Apply kernel point weights (simplified)
        weighted_features = torch.zeros(B * N, self.out_dim, device=features.device)
        
        for k in range(self.num_kernel_points):
            # Simplified: just apply weights (in practice, would use spatial neighbors)
            weight = self.weights[k]  # [in_dim, out_dim]
            weighted = torch.matmul(features_flat, weight)  # [B*N, out_dim]
            weighted_features += weighted
        
        # Average over kernel points
        weighted_features = weighted_features / self.num_kernel_points
        
        # MLP and reshape
        output = self.mlp(weighted_features)  # [B*N, out_dim]
        output = output.view(B, N, -1)
        
        return output


if __name__ == "__main__":
    # Test baseline models
    print("Testing PointNet...")
    pointnet = PointNet(input_dim=3, num_classes=2)
    
    B, N = 2, 1024
    x = torch.randn(B, N, 3)
    logits = pointnet(x)
    print(f"PointNet output shape: {logits.shape}")
    
    print("\nTesting KPConv...")
    kpconv = KPConv(input_dim=3, num_classes=2)
    
    x = torch.randn(B, N, 3)
    logits = kpconv(x)
    print(f"KPConv output shape: {logits.shape}")
    
    print("\nBaseline models test passed!")

