import torch
import torch.nn as nn
import torch.nn.functional as F

def init_sequential_weights(model, bias=0.0):
    """Initialize the weights of a nn.Sequential model with Glorot initialization."""
    for layer in model:
        if hasattr(layer, 'weight') and layer.weight is not None:
            nn.init.xavier_normal_(layer.weight, gain=1)
        if hasattr(layer, 'bias') and layer.bias is not None:
            nn.init.constant_(layer.bias, bias)
    return model


def init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            nn.init.zeros_(m.bias)


class SingleConv(nn.Module):
    """Two 3x3 convolutions with ReLU (as per original paper)"""
    def __init__(self, in_ch, out_ch,kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)

# Vanilla UNet with original structure but with avg pooling and bilinear interpolation
class UNet2D(nn.Module):
    def __init__(self, in_channels=8, out_channels=2,base_channels=64):

        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        # Encoder (Contracting Path)
        self.enc1 = SingleConv(in_channels, base_channels,kernel_size=3, padding=1)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.enc2 = SingleConv(base_channels, base_channels*2,kernel_size=3, padding=1)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.enc3 = SingleConv(base_channels*2, base_channels*4,kernel_size=3, padding=1)
        
        self.pool3 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.enc4 = SingleConv(base_channels*4, base_channels*8,kernel_size=3, padding=1)

        self.pool4 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.bottleneck = SingleConv(base_channels*8, base_channels*16)
        
        # Decoder (Expansive Path) - using convolutions after concatenation
        self.dec4 = SingleConv(base_channels*16 + base_channels*8 , base_channels*8,kernel_size=3, padding=1)
        self.dec3 = SingleConv(base_channels*8 + base_channels*4, base_channels*4,kernel_size=3, padding=1)
        self.dec2 = SingleConv(base_channels*4 + base_channels*2, base_channels*2,kernel_size=3, padding=1)
        self.dec1 = SingleConv(base_channels*2 + base_channels, base_channels,kernel_size=3, padding=1)
        
        # Final 1x1 convolution
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)
        
        # Initialize weights
        self.apply(init_weights)
    
    def forward(self, x):
        # Convert to channels-first
        x = x.permute(0, 3, 1, 2).contiguous()  # [B,C,H,W]
        
        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)
        
        e2 = self.enc2(p1)
        p2 = self.pool2(e2)
        
        e3 = self.enc3(p2)
        p3 = self.pool3(e3)
        
        e4 = self.enc4(p3)
        p4 = self.pool4(e4)
        
        # Bottleneck
        b = self.bottleneck(p4)
        
        # Decoder with bilinear upsampling and skip connections
        d4 = F.interpolate(b, size=e4.shape[-2:], mode='bilinear', align_corners=False)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = F.interpolate(d4, size=e3.shape[-2:], mode='bilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        # Final output
        out = self.final_conv(d1)
        
        # Convert back to channels-last
        out = out.permute(0, 2, 3, 1).contiguous()
        return out

class MLP(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_dim=512, num_layers=6, activation=nn.ReLU):
        """
        Args:
            in_channels (int): Input feature dimension.
            out_channels (int): Output feature dimension.
            hidden_dim (int): Width of all intermediate layers.
            num_layers (int): Total number of layers including the output layer. Should be >= 2.
            activation (class): Activation function class (e.g., nn.ReLU).
        """
        super().__init__()
        assert num_layers >= 2, "MLP must have at least 2 layers (1 hidden + 1 output)"

        layers = []

        # Input layer
        layers.append(nn.Linear(in_channels, hidden_dim))
        layers.append(activation())

        # Hidden layers
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(activation())

        # Output layer
        layers.append(nn.Linear(hidden_dim, out_channels))

        self.model = nn.Sequential(*layers)
        init_sequential_weights(self.model)

    def forward(self, x):
        return self.model(x)