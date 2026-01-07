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
    """One 3x3 convolutions with ReLU"""
    def __init__(self, in_ch, out_ch,kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch,kernel_size=kernel_size, padding=padding),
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
        
        # Final 1x1 convolution
        # two possible things that we can do here - 
        # the final conv can take base channel * 16 and output 2 ou_channels 
        # or, we use one decoder level. it makes no sense to do this because 
        #the upsampling will happen in 2 steps here in the above case, in one step 
        # 1024 -> 2. isn't this a massive reduction??
        self.final_conv = nn.Conv2d(base_channels*16, out_channels, kernel_size=1)
        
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
        

        # Final output
        out = self.final_conv(b)
        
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