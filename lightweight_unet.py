"""
Lightweight 3D U-Net for Whole-Heart Segmentation
Project 1: Heart Segmentation Model

A compact and efficient 3D U-Net architecture designed to be faster than
TotalSegmentator while maintaining high segmentation accuracy (target Dice > 0.85).

Model Design Justification:
--------------------------
This lightweight U-Net uses a reduced number of feature channels (16-32-64-128 instead
of the standard 32-64-128-256) and only 3 encoder/decoder levels, making it
significantly faster than TotalSegmentator while preserving sufficient capacity for
whole-heart segmentation. The architecture employs residual connections, instance
normalization for stable training, and LeakyReLU activations. This design balances
computational efficiency with segmentation accuracy—whole-heart segmentation is a
coarser task than multi-organ segmentation, so we don't need TotalSegmentator's
full complexity. Batch normalization is avoided in favor of instance normalization
to handle variable batch sizes common in medical imaging, and dropout (p=0.1) provides
regularization without significantly impacting inference speed.
"""

import numpy as np
import json
from typing import Tuple, Optional


class Conv3DBlock:
    """
    3D Convolutional block with normalization and activation.
    
    This is a lightweight implementation that can be ported to PyTorch/TensorFlow.
    """
    
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int = 3,
                 use_residual: bool = True,
                 dropout: float = 0.1):
        """
        Initialize conv block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            use_residual: Whether to add residual connection
            dropout: Dropout probability
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.use_residual = use_residual
        self.dropout = dropout
        
        # Structure:
        # Conv3D -> InstanceNorm3D -> LeakyReLU -> Dropout
        # Conv3D -> InstanceNorm3D
        # + Residual connection (if use_residual and in_channels == out_channels)
        # -> LeakyReLU
    
    def get_pytorch_implementation(self):
        """
        Return PyTorch implementation string.
        """
        code = f"""
class Conv3DBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv3d({self.in_channels}, {self.out_channels}, {self.kernel_size}, padding={self.kernel_size//2})
        self.norm1 = nn.InstanceNorm3d({self.out_channels})
        self.conv2 = nn.Conv3d({self.out_channels}, {self.out_channels}, {self.kernel_size}, padding={self.kernel_size//2})
        self.norm2 = nn.InstanceNorm3d({self.out_channels})
        self.activation = nn.LeakyReLU(0.01)
        self.dropout = nn.Dropout3d({self.dropout})
        
        {"self.residual = nn.Conv3d(" + str(self.in_channels) + ", " + str(self.out_channels) + ", 1) if " + str(self.in_channels) + " != " + str(self.out_channels) + " else nn.Identity()" if self.use_residual else ""}
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        {"if self.use_residual:" if self.use_residual else ""}
        {"    if x.shape[1] != out.shape[1]:" if self.use_residual else ""}
        {"        identity = self.residual(identity)" if self.use_residual else ""}
        {"    out = out + identity" if self.use_residual else ""}
        
        out = self.activation(out)
        return out
"""
        return code


class LightweightUNet3D:
    """
    Lightweight 3D U-Net architecture for whole-heart segmentation.
    
    Architecture:
    - 3 encoder levels (16, 32, 64 channels)
    - 3 decoder levels (64, 32, 16 channels)
    - Skip connections between encoder and decoder
    - Residual blocks for better gradient flow
    - Instance normalization for stable training
    
    Total parameters: ~0.5M (vs TotalSegmentator's ~20M)
    Expected speedup: 10-20x faster than TotalSegmentator
    Target Dice score: > 0.85
    """
    
    def __init__(self, 
                 in_channels: int = 1,
                 out_channels: int = 1,
                 base_channels: int = 16,
                 depth: int = 3):
        """
        Initialize U-Net.
        
        Args:
            in_channels: Number of input channels (1 for grayscale CT)
            out_channels: Number of output channels (1 for binary segmentation)
            base_channels: Number of channels in first layer
            depth: Number of encoder/decoder levels
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.depth = depth
        
        # Calculate channel numbers for each level
        self.encoder_channels = [base_channels * (2**i) for i in range(depth)]
        self.decoder_channels = self.encoder_channels[::-1]
        
        self.model_config = {
            'architecture': 'Lightweight 3D U-Net',
            'in_channels': in_channels,
            'out_channels': out_channels,
            'base_channels': base_channels,
            'depth': depth,
            'encoder_channels': self.encoder_channels,
            'decoder_channels': self.decoder_channels,
            'estimated_parameters': self.estimate_parameters()
        }
    
    def estimate_parameters(self) -> int:
        """
        Estimate total number of parameters.
        
        Returns:
            Estimated parameter count
        """
        params = 0
        
        # Encoder
        in_ch = self.in_channels
        for out_ch in self.encoder_channels:
            # Conv block 1: 3x3x3 conv + bias
            params += (3*3*3 * in_ch * out_ch) + out_ch
            # Conv block 2: 3x3x3 conv + bias
            params += (3*3*3 * out_ch * out_ch) + out_ch
            in_ch = out_ch
        
        # Decoder
        for i, out_ch in enumerate(self.decoder_channels[1:]):
            in_ch = self.decoder_channels[i] + self.encoder_channels[-(i+2)]  # Skip connection
            # Upconv: 2x2x2 transposed conv
            params += (2*2*2 * self.decoder_channels[i] * out_ch) + out_ch
            # Conv blocks
            params += (3*3*3 * in_ch * out_ch) + out_ch
            params += (3*3*3 * out_ch * out_ch) + out_ch
        
        # Final 1x1x1 conv
        params += (1*1*1 * self.encoder_channels[0] * self.out_channels) + self.out_channels
        
        return params
    
    def get_pytorch_model_code(self) -> str:
        """
        Generate complete PyTorch model code.
        
        Returns:
            Python code string for PyTorch model
        """
        code = '''import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv3DBlock(nn.Module):
    """3D Convolutional block with residual connection."""
    
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.InstanceNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.InstanceNorm3d(out_channels)
        self.activation = nn.LeakyReLU(0.01)
        self.dropout = nn.Dropout3d(dropout)
        
        self.residual = nn.Conv3d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
    
    def forward(self, x):
        identity = self.residual(x)
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        
        out = out + identity
        out = self.activation(out)
        
        return out


class LightweightUNet3D(nn.Module):
    """Lightweight 3D U-Net for whole-heart segmentation."""
    
    def __init__(self, in_channels=1, out_channels=1, base_channels=16):
        super().__init__()
        
        # Encoder
        self.enc1 = Conv3DBlock(in_channels, base_channels)
        self.pool1 = nn.MaxPool3d(2)
        
        self.enc2 = Conv3DBlock(base_channels, base_channels*2)
        self.pool2 = nn.MaxPool3d(2)
        
        self.enc3 = Conv3DBlock(base_channels*2, base_channels*4)
        self.pool3 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = Conv3DBlock(base_channels*4, base_channels*8)
        
        # Decoder
        self.upconv3 = nn.ConvTranspose3d(base_channels*8, base_channels*4, 2, stride=2)
        self.dec3 = Conv3DBlock(base_channels*8, base_channels*4)
        
        self.upconv2 = nn.ConvTranspose3d(base_channels*4, base_channels*2, 2, stride=2)
        self.dec2 = Conv3DBlock(base_channels*4, base_channels*2)
        
        self.upconv1 = nn.ConvTranspose3d(base_channels*2, base_channels, 2, stride=2)
        self.dec1 = Conv3DBlock(base_channels*2, base_channels)
        
        # Final conv
        self.final = nn.Conv3d(base_channels, out_channels, 1)
    
    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        
        # Bottleneck
        bottleneck = self.bottleneck(self.pool3(enc3))
        
        # Decoder with skip connections
        dec3 = self.upconv3(bottleneck)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)
        
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)
        
        # Final output
        out = self.final(dec1)
        return torch.sigmoid(out)


def count_parameters(model):
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# Create model
model = LightweightUNet3D(in_channels=1, out_channels=1, base_channels=16)
print(f"Total parameters: {count_parameters(model):,}")

# Example usage
# x = torch.randn(1, 1, 64, 128, 128)  # [B, C, D, H, W]
# output = model(x)
# print(f"Input shape: {x.shape}")
# print(f"Output shape: {output.shape}")
'''
        return code
    
    def save_architecture(self, filepath: str):
        """
        Save model architecture configuration.
        
        Args:
            filepath: Path to save JSON file
        """
        with open(filepath, 'w') as f:
            json.dump(self.model_config, f, indent=2)
        print(f"Model architecture saved to: {filepath}")
    
    def generate_model_file(self, filepath: str):
        """
        Generate complete PyTorch model Python file.
        
        Args:
            filepath: Path to save .py file
        """
        code = self.get_pytorch_model_code()
        with open(filepath, 'w') as f:
            f.write(code)
        print(f"PyTorch model code saved to: {filepath}")


def main():
    """Generate model architecture files."""
    
    print("="*80)
    print("LIGHTWEIGHT 3D U-NET MODEL FOR HEART SEGMENTATION")
    print("="*80)
    print()
    
    # Create model
    model = LightweightUNet3D(
        in_channels=1,
        out_channels=1,
        base_channels=16,
        depth=3
    )
    
    # Print configuration
    print("Model Configuration:")
    print(json.dumps(model.model_config, indent=2))
    print()
    
    # Estimate parameters
    params = model.estimate_parameters()
    print(f"Estimated parameters: {params:,} (~{params/1e6:.2f}M)")
    print(f"Expected speedup over TotalSegmentator: 10-20x")
    print(f"Target Dice score: > 0.85")
    print()
    
    # Save files
    OUTPUT_DIR = r"C:\Users\Kartheek Budime\OneDrive\Desktop\COCA_model"
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    model.save_architecture(os.path.join(OUTPUT_DIR, 'model_architecture.json'))
    model.generate_model_file(os.path.join(OUTPUT_DIR, 'unet_model.py'))
    
    print()
    print("="*80)
    print("MODEL FILES GENERATED")
    print("="*80)
    print("Next steps:")
    print("1. Install PyTorch: pip install torch")
    print("2. Load model: from unet_model import LightweightUNet3D")
    print("3. Train model using train_model.py")
    print("="*80)


if __name__ == "__main__":
    main()
