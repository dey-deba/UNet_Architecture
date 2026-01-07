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

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, padding=2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class AttentionGate(nn.Module):
    def __init__(self, g_ch, s_ch):
        super().__init__()
        self.Wg = nn.Conv2d(g_ch, s_ch, kernel_size=1, bias=False)
        self.bg = nn.BatchNorm2d(s_ch)

        self.Ws = nn.Conv2d(s_ch, s_ch, kernel_size=1, bias=False)
        self.bs = nn.BatchNorm2d(s_ch)

        self.psi = nn.Conv2d(s_ch, s_ch, kernel_size=1, bias=True)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, g, s):
        # g: decoder feature, s: encoder skip
        Wg = self.bg(self.Wg(g))
        Ws = self.bs(self.Ws(s))
        out = self.relu(Wg + Ws)
        out = self.psi(out)
        alpha = self.sigmoid(out)
        return alpha * s


class UNet2D(nn.Module):
    def __init__(self, in_channels=8, out_channels=2, base_channels=64):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels

        # ----- Encoder -----
        self.conv1 = ConvBlock(in_channels, base_channels)      # e1
        self.conv2 = ConvBlock(base_channels, base_channels)    # e2
        self.conv3 = ConvBlock(base_channels, base_channels)    # e3
        self.conv4 = ConvBlock(base_channels, base_channels)
        self.conv5 = ConvBlock(base_channels, base_channels)   

        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

        # ----- Bottleneck -----
        self.bottleneck = ConvBlock(base_channels, base_channels)  # b

        # ----- Attention gates for each skip -----
        self.att5 = AttentionGate(g_ch=base_channels, s_ch=base_channels)
        self.att4 = AttentionGate(g_ch=base_channels, s_ch=base_channels)  # for e4
        self.att3 = AttentionGate(g_ch=base_channels, s_ch=base_channels)  # for e3
        self.att2 = AttentionGate(g_ch=base_channels, s_ch=base_channels)  # for e2
        self.att1 = AttentionGate(g_ch=base_channels, s_ch=base_channels)  # for e1

        # ----- Decoder (4 levels: d4, d3, d2, d1) -----
        self.upconv5 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        self.upconv4 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        self.upconv3 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        self.upconv2 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )
        self.upconv1 = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(inplace=True)
        )

        # ----- Final output -----
        self.final_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

        self.apply(init_weights)

    def forward(self, x):
        # [B, H, W, C] -> [B, C, H, W]
        x = x.permute(0, 3, 1, 2).contiguous()
     
        # ===== Encoder =====
        e1 = self.conv1(x)            
        e2 = self.conv2(self.pool(e1))  
        e3 = self.conv3(self.pool(e2))  
        e4 = self.conv4(self.pool(e3))  
        e5 = self.conv4(self.pool(e4)) 
      
        b = self.bottleneck(e4)         

        # ===== Decoder =====
        d5_up = F.interpolate(b, size=e5.shape[-2:], mode='bilinear', align_corners=False)
        att_e5 = self.att4(d5_up, e5)
        d5 = self.upconv4(torch.cat([d5_up, att_e5], dim=1))

        d4_up = F.interpolate(d5, size=e4.shape[-2:], mode='bilinear', align_corners=False)
        att_e4 = self.att4(d4_up, e4)
        d4 = self.upconv4(torch.cat([d4_up, att_e4], dim=1))

        # d3 (uses e3)
        d3_up = F.interpolate(d4, size=e3.shape[-2:], mode='bilinear', align_corners=False)
        att_e3 = self.att3(d3_up, e3)
        d3 = self.upconv3(torch.cat([d3_up, att_e3], dim=1))

        # d2 (uses e2)
        d2_up = F.interpolate(d3, size=e2.shape[-2:], mode='bilinear', align_corners=False)
        att_e2 = self.att2(d2_up, e2)
        d2 = self.upconv2(torch.cat([d2_up, att_e2], dim=1))

        # d1 (shallowest, uses e1)
        d1_up = F.interpolate(d2, size=e1.shape[-2:], mode='bilinear', align_corners=False)
        att_e1 = self.att1(d1_up, e1)
        d1 = self.upconv1(torch.cat([d1_up, att_e1], dim=1))


        out = self.final_conv(d1)       # [B, 2, H, W]

        # [B, C, H, W] -> [B, H, W, C]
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