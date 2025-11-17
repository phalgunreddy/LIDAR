"""
Cross-Modal Transformer Network (CMTN) Architecture
Based on the paper: Cross-Modal Transformer Network for Unified Tree Segmentation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


class InputEmbedding(nn.Module):
    """
    Input Embedding Layer
    Projects raw point cloud features into a common latent space
    """
    def __init__(self, input_dim=3, embed_dim=256):
        super().__init__()
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        
        # MLP for feature embedding
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        
        # Positional encoding for points
        self.pos_encoding = nn.Parameter(torch.randn(1, 10000, embed_dim))
        
    def forward(self, x, return_attn=False):
        """
        Args:
            x: Point cloud features [B, N, D] where D can be 3 (XYZ) or more (XYZ + intensity, etc.)
        Returns:
            Embedded features [B, N, embed_dim]
        """
        B, N, D = x.shape
        
        # Extract XYZ coordinates (first 3 dimensions)
        xyz = x[:, :, :3]
        
        # Extract additional features (intensity, return number, etc.)
        if D > 3:
            features = x[:, :, 3:]
        else:
            features = None
        
        # Embed XYZ coordinates
        xyz_embed = self.mlp(xyz)
        
        # Add positional encoding
        if N <= self.pos_encoding.shape[1]:
            pos_emb = self.pos_encoding[:, :N, :]
        else:
            # Interpolate if needed
            pos_emb = F.interpolate(
                self.pos_encoding.transpose(1, 2),
                size=N,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        
        embedded = xyz_embed + pos_emb
        
        return embedded


class SelfAttentionLayer(nn.Module):
    """
    Self-Attention Transformer Encoder Layer
    Learns long-range dependencies within each modality
    """
    def __init__(self, embed_dim=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Args:
            x: Input features [B, N, embed_dim]
        Returns:
            Output features [B, N, embed_dim]
        """
        B, N, D = x.shape
        
        # Self-attention
        residual = x
        x = self.norm1(x)
        
        Q = self.q_proj(x)  # [B, N, embed_dim]
        K = self.k_proj(x)  # [B, N, embed_dim]
        V = self.v_proj(x)  # [B, N, embed_dim]
        
        # Reshape for multi-head attention
        Q = rearrange(Q, 'b n (h d) -> b h n d', h=self.num_heads)
        K = rearrange(K, 'b n (h d) -> b h n d', h=self.num_heads)
        V = rearrange(V, 'b n (h d) -> b h n d', h=self.num_heads)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)  # [B, h, N, d]
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.out_proj(out)
        out = residual + self.dropout(out)
        
        # Feed-forward network
        residual = out
        out = self.norm2(out)
        out = self.ffn(out)
        out = residual + out
        
        return out


class CrossAttentionLayer(nn.Module):
    """
    Cross-Attention Fusion Layer
    Integrates information across different modalities (ALS, MLS, TLS)
    """
    def __init__(self, embed_dim=256, num_heads=8, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # Query, Key, Value projections for cross-modal attention
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, query, key_value):
        """
        Args:
            query: Query modality features [B, N_q, embed_dim]
            key_value: Key-Value modality features [B, N_kv, embed_dim]
        Returns:
            Cross-attended features [B, N_q, embed_dim]
        """
        B, N_q, D = query.shape
        _, N_kv, _ = key_value.shape
        
        # Normalize
        query_norm = self.norm(query)
        kv_norm = self.norm(key_value)
        
        # Project to Q, K, V
        Q = self.q_proj(query_norm)
        K = self.k_proj(kv_norm)
        V = self.v_proj(kv_norm)
        
        # Reshape for multi-head attention
        Q = rearrange(Q, 'b n (h d) -> b h n d', h=self.num_heads)
        K = rearrange(K, 'b n (h d) -> b h n d', h=self.num_heads)
        V = rearrange(V, 'b n (h d) -> b h n d', h=self.num_heads)
        
        # Cross-attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, V)  # [B, h, N_q, d]
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.out_proj(out)
        out = query + self.dropout(out)
        
        return out


class SegmentationHead(nn.Module):
    """
    Segmentation Head
    Classifies each point as tree or non-tree
    """
    def __init__(self, embed_dim=256, num_classes=2, dropout=0.1):
        super().__init__()
        self.num_classes = num_classes
        
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.LayerNorm(embed_dim // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 4, num_classes)
        )
        
    def forward(self, x):
        """
        Args:
            x: Fused features [B, N, embed_dim]
        Returns:
            Logits [B, N, num_classes]
        """
        return self.classifier(x)


class CMTN(nn.Module):
    """
    Cross-Modal Transformer Network (CMTN)
    Main architecture combining ALS, MLS, and TLS modalities
    """
    def __init__(
        self,
        input_dim=3,
        embed_dim=256,
        num_heads=8,
        num_self_attn_layers=4,
        num_cross_attn_layers=2,
        num_classes=2,
        dropout=0.1
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
        # Input embeddings for each modality
        self.als_embedding = InputEmbedding(input_dim, embed_dim)
        self.mls_embedding = InputEmbedding(input_dim, embed_dim)
        self.tls_embedding = InputEmbedding(input_dim, embed_dim)
        
        # Self-attention encoders for each modality
        self.als_self_attn = nn.ModuleList([
            SelfAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_self_attn_layers)
        ])
        self.mls_self_attn = nn.ModuleList([
            SelfAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_self_attn_layers)
        ])
        self.tls_self_attn = nn.ModuleList([
            SelfAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_self_attn_layers)
        ])
        
        # Cross-attention fusion layers
        self.cross_attn_layers = nn.ModuleList([
            nn.ModuleDict({
                'als_tls': CrossAttentionLayer(embed_dim, num_heads, dropout),
                'als_mls': CrossAttentionLayer(embed_dim, num_heads, dropout),
                'tls_als': CrossAttentionLayer(embed_dim, num_heads, dropout),
                'tls_mls': CrossAttentionLayer(embed_dim, num_heads, dropout),
                'mls_als': CrossAttentionLayer(embed_dim, num_heads, dropout),
                'mls_tls': CrossAttentionLayer(embed_dim, num_heads, dropout),
            })
            for _ in range(num_cross_attn_layers)
        ])
        
        # Feature fusion
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Segmentation head
        self.seg_head = SegmentationHead(embed_dim, num_classes, dropout)
        
    def forward(self, als_points, mls_points, tls_points):
        """
        Args:
            als_points: ALS point cloud [B, N_als, D]
            mls_points: MLS point cloud [B, N_mls, D]
            tls_points: TLS point cloud [B, N_tls, D]
        Returns:
            Logits for each modality [B, N, num_classes]
        """
        # Embed inputs
        als_emb = self.als_embedding(als_points)
        mls_emb = self.mls_embedding(mls_points)
        tls_emb = self.tls_embedding(tls_points)
        
        # Self-attention encoding for each modality
        for layer in self.als_self_attn:
            als_emb = layer(als_emb)
        for layer in self.mls_self_attn:
            mls_emb = layer(mls_emb)
        for layer in self.tls_self_attn:
            tls_emb = layer(tls_emb)
        
        # Cross-attention fusion
        # According to paper equation (2): Z_fusion = softmax(Q_ALS K_TLS^T / sqrt(d_k)) V_TLS + ...
        als_fused = als_emb
        mls_fused = mls_emb
        tls_fused = tls_emb
        
        for cross_layer in self.cross_attn_layers:
            # Bidirectional cross-attention as per paper
            # ALS queries TLS for fine-grained trunk details
            als_from_tls = cross_layer['als_tls'](als_fused, tls_fused)
            # ALS queries MLS for intermediate structural cues
            als_from_mls = cross_layer['als_mls'](als_fused, mls_fused)
            als_fused = als_fused + als_from_tls + als_from_mls
            
            # TLS queries ALS for global canopy context
            tls_from_als = cross_layer['tls_als'](tls_fused, als_fused)
            # TLS queries MLS for intermediate structures
            tls_from_mls = cross_layer['tls_mls'](tls_fused, mls_fused)
            tls_fused = tls_fused + tls_from_als + tls_from_mls
            
            # MLS queries ALS for canopy information
            mls_from_als = cross_layer['mls_als'](mls_fused, als_fused)
            # MLS queries TLS for trunk details
            mls_from_tls = cross_layer['mls_tls'](mls_fused, tls_fused)
            mls_fused = mls_fused + mls_from_als + mls_from_tls
        
        # Interpolate to same size for fusion (use largest size)
        max_n = max(als_fused.shape[1], mls_fused.shape[1], tls_fused.shape[1])
        
        if als_fused.shape[1] < max_n:
            als_fused = F.interpolate(
                als_fused.transpose(1, 2),
                size=max_n,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        if mls_fused.shape[1] < max_n:
            mls_fused = F.interpolate(
                mls_fused.transpose(1, 2),
                size=max_n,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        if tls_fused.shape[1] < max_n:
            tls_fused = F.interpolate(
                tls_fused.transpose(1, 2),
                size=max_n,
                mode='linear',
                align_corners=False
            ).transpose(1, 2)
        
        # Concatenate and fuse
        fused = torch.cat([als_fused, mls_fused, tls_fused], dim=-1)
        fused = self.fusion(fused)
        
        # Segmentation
        logits = self.seg_head(fused)
        
        return logits


if __name__ == "__main__":
    # Test the model
    model = CMTN(input_dim=3, embed_dim=256, num_heads=8, num_self_attn_layers=4, num_cross_attn_layers=2)
    
    # Create dummy inputs
    B = 2
    N_als, N_mls, N_tls = 1000, 800, 1200
    
    als_points = torch.randn(B, N_als, 3)
    mls_points = torch.randn(B, N_mls, 3)
    tls_points = torch.randn(B, N_tls, 3)
    
    # Forward pass
    output = model(als_points, mls_points, tls_points)
    print(f"Output shape: {output.shape}")  # Should be [B, max_n, 2]
    
    print("Model test passed!")

