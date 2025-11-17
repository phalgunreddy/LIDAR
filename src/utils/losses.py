"""
Loss Functions for Tree Segmentation
Combines Cross-Entropy and Dice Loss as per the paper
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CombinedLoss(nn.Module):
    """
    Combined Loss Function
    L = λ1 * L_CE + λ2 * L_Dice
    """
    
    def __init__(self, lambda_ce=1.0, lambda_dice=1.0, num_classes=2):
        """
        Args:
            lambda_ce: Weight for cross-entropy loss
            lambda_dice: Weight for Dice loss
            num_classes: Number of classes (2 for tree/non-tree)
        """
        super().__init__()
        self.lambda_ce = lambda_ce
        self.lambda_dice = lambda_dice
        self.num_classes = num_classes
        
        # Cross-entropy loss
        self.ce_loss = nn.CrossEntropyLoss()
    
    def dice_loss(self, pred, target, num_classes):
        """
        Calculate Dice loss for multi-class segmentation
        
        Args:
            pred: Predictions [B, N, num_classes] (logits)
            target: Ground truth [B, N] (class indices)
        Returns:
            Dice loss
        """
        # Convert predictions to probabilities
        pred_probs = F.softmax(pred, dim=-1)  # [B, N, num_classes]
        
        # Convert target to one-hot encoding
        target_one_hot = F.one_hot(target, num_classes).float()  # [B, N, num_classes]
        
        # Flatten
        pred_flat = pred_probs.view(-1, num_classes)  # [B*N, num_classes]
        target_flat = target_one_hot.view(-1, num_classes)  # [B*N, num_classes]
        
        # Calculate Dice loss for each class
        dice_losses = []
        for c in range(num_classes):
            pred_c = pred_flat[:, c]
            target_c = target_flat[:, c]
            
            intersection = (pred_c * target_c).sum()
            union = pred_c.sum() + target_c.sum()
            
            if union > 0:
                dice = 2.0 * intersection / union
                dice_loss = 1.0 - dice
            else:
                dice_loss = 0.0
            
            dice_losses.append(dice_loss)
        
        # Average across classes
        dice_loss = torch.stack(dice_losses).mean()
        
        return dice_loss
    
    def forward(self, pred, target):
        """
        Args:
            pred: Predictions [B, N, num_classes] (logits)
            target: Ground truth [B, N] (class indices)
        Returns:
            Combined loss
        """
        # Cross-entropy loss
        ce = self.ce_loss(pred.view(-1, self.num_classes), target.view(-1))
        
        # Dice loss
        dice = self.dice_loss(pred, target, self.num_classes)
        
        # Combined loss
        loss = self.lambda_ce * ce + self.lambda_dice * dice
        
        return loss, {'ce_loss': ce.item(), 'dice_loss': dice.item()}


if __name__ == "__main__":
    # Test loss function
    loss_fn = CombinedLoss(lambda_ce=1.0, lambda_dice=1.0, num_classes=2)
    
    # Create dummy predictions and targets
    B, N, num_classes = 2, 1000, 2
    pred = torch.randn(B, N, num_classes)
    target = torch.randint(0, num_classes, (B, N))
    
    # Calculate loss
    loss, loss_dict = loss_fn(pred, target)
    print(f"Combined Loss: {loss.item():.4f}")
    print(f"CE Loss: {loss_dict['ce_loss']:.4f}")
    print(f"Dice Loss: {loss_dict['dice_loss']:.4f}")
    
    print("\nLoss function test passed!")

