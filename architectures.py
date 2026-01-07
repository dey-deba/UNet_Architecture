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

class UNet2D(nn.Module):
    def __init__(self, in_channels=8, out_channels=2, base_channels=64):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output feature channels
            base_channels: Number of channels for internal conv layers
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        padding = 2

        # Encoder
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.upconv1 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )
        self.upconv2 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )
        self.upconv3 = nn.Sequential(
            nn.Conv2d(base_channels*2, base_channels, kernel_size=5, padding=padding),
            nn.ReLU(inplace=True)
        )

        # Final output
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        self.apply(init_weights)

    def forward(self, x):
        # Convert to channels-first
        x = x.permute(0, 3, 1, 2).contiguous()  # [B,C,H,W]

        # Encoder
        e1 = self.conv1(x)
        e2 = self.conv2(self.pool(e1))
        e3 = self.conv3(self.pool(e2))
        e4 = self.conv4(self.pool(e3))

        # Bottleneck
        b = self.bottleneck(e4)

        # Decoder
        d1 = F.interpolate(b, size=e3.shape[-2:], mode='bilinear', align_corners=False)
        d1 = self.upconv1(torch.cat([d1, e3], dim=1))

        d2 = F.interpolate(d1, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        d2 = self.upconv2(torch.cat([d2, e2], dim=1))

        d3 = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        d3 = self.upconv3(torch.cat([d3, e1], dim=1))

        out = self.final_conv(d3)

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