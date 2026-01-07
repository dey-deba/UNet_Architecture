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

class DoubleConv(nn.Module):
    """Two 3x3 convolutions with ReLU (as per original paper)"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.conv(x)


class UNet2D(nn.Module):

    def __init__(self, in_channels=8, out_channels=2, deep_supervision=True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.deep_supervision = deep_supervision
        
        # Filter sizes at each level
        filters = [64, 128, 256, 512, 1024]
        
        # Encoder (Contracting Path) - Column 0
        self.conv0_0 = DoubleConv(in_channels, filters[0])
        self.pool0 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv1_0 = DoubleConv(filters[0], filters[1])
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv2_0 = DoubleConv(filters[1], filters[2])
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        self.conv3_0 = DoubleConv(filters[2], filters[3])
        self.pool3 = nn.AvgPool2d(kernel_size=2, stride=2)
        
        # Bottleneck
        self.conv4_0 = DoubleConv(filters[3], filters[4])
        
        # Nested skip pathways - Column 1
        self.conv0_1 = DoubleConv(filters[0] + filters[1], filters[0])
        self.conv1_1 = DoubleConv(filters[1] + filters[2], filters[1])
        self.conv2_1 = DoubleConv(filters[2] + filters[3], filters[2])
        self.conv3_1 = DoubleConv(filters[3] + filters[4], filters[3])
        
        # Nested skip pathways - Column 2
        self.conv0_2 = DoubleConv(filters[0] * 2 + filters[1], filters[0])
        self.conv1_2 = DoubleConv(filters[1] * 2 + filters[2], filters[1])
        self.conv2_2 = DoubleConv(filters[2] * 2 + filters[3], filters[2])
        
        # Nested skip pathways - Column 3
        self.conv0_3 = DoubleConv(filters[0] * 3 + filters[1], filters[0])
        self.conv1_3 = DoubleConv(filters[1] * 3 + filters[2], filters[1])
        
        # Nested skip pathways - Column 4
        self.conv0_4 = DoubleConv(filters[0] * 4 + filters[1], filters[0])
        
        # Deep supervision outputs
        if self.deep_supervision:
            self.output1 = nn.Conv2d(filters[0], out_channels, kernel_size=1)
            self.output2 = nn.Conv2d(filters[0], out_channels, kernel_size=1)
            self.output3 = nn.Conv2d(filters[0], out_channels, kernel_size=1)
            self.output4 = nn.Conv2d(filters[0], out_channels, kernel_size=1)
        else:
            self.final_conv = nn.Conv2d(filters[0], out_channels, kernel_size=1)
        
        # Initialize weights
        self.apply(init_weights)
    
    def forward(self, x):
        # Convert to channels-first
        x = x.permute(0, 3, 1, 2).contiguous()  # [B,C,H,W]
        
        # Column 0 (Encoder)
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool0(x0_0))
        x2_0 = self.conv2_0(self.pool1(x1_0))
        x3_0 = self.conv3_0(self.pool2(x2_0))
        x4_0 = self.conv4_0(self.pool3(x3_0))
        
        # Column 1
        x0_1 = self.conv0_1(torch.cat([x0_0, 
                                        F.interpolate(x1_0, size=x0_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        x1_1 = self.conv1_1(torch.cat([x1_0, 
                                        F.interpolate(x2_0, size=x1_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        x2_1 = self.conv2_1(torch.cat([x2_0, 
                                        F.interpolate(x3_0, size=x2_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        x3_1 = self.conv3_1(torch.cat([x3_0, 
                                        F.interpolate(x4_0, size=x3_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        
        # Column 2
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, 
                                        F.interpolate(x1_1, size=x0_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, 
                                        F.interpolate(x2_1, size=x1_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, 
                                        F.interpolate(x3_1, size=x2_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        
        # Column 3
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, 
                                        F.interpolate(x1_2, size=x0_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, 
                                        F.interpolate(x2_2, size=x1_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        
        # Column 4
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, 
                                        F.interpolate(x1_3, size=x0_0.shape[-2:], mode='bilinear', align_corners=False)], dim=1))
        
        if self.deep_supervision:
            # Multiple outputs at different depths
            out1 = self.output1(x0_1)
            out2 = self.output2(x0_2)
            out3 = self.output3(x0_3)
            out4 = self.output4(x0_4)
            
            # Average all outputs (paper's "accurate mode")
            out_avg = (out1 + out2 + out3 + out4) / 4.0
            
            # Convert to channels-last and return single averaged output
            out_avg = out_avg.permute(0, 2, 3, 1).contiguous()
            return out_avg
        else:
            # Single output from deepest pathway
            out = self.final_conv(x0_4)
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