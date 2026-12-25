# -*- coding: utf-8 -*-  # noqa: UP009
import torch
import torch.nn.functional as F
from torch import nn

BSIZE = 9
BVCNT = BSIZE * BSIZE
FEATURE_CNT = 7
ACTION_CNT = BVCNT + 1  # 81マス + パス = 82


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class DualNetworkP2(nn.Module):
    def __init__(
        self, in_channels=FEATURE_CNT, num_actions=ACTION_CNT, num_blocks=5, channels=64
    ):
        super().__init__()
        # 入力層: [Batch, 7, 9, 9] -> [Batch, 64, 9, 9]
        self.conv_in = nn.Conv2d(
            in_channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.bn_in = nn.BatchNorm2d(channels)

        # 中間層: ResBlock
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

        # Policy Head (次の1手の予測)
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * BVCNT, num_actions)

        # Value Head (勝率予測)
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(1 * BVCNT, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x, temp=1.0):
        # [Batch, 81, 7] で渡されたら [Batch, 7, 9, 9] に自動変換
        if x.dim() == 3:
            b, _, c = x.shape
            x = x.view(b, BSIZE, BSIZE, c).permute(0, 3, 1, 2).contiguous()

        x = F.relu(self.bn_in(self.conv_in(x)))
        x = self.blocks(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)))
        p = p.view(p.size(0), -1)
        p = self.policy_fc(p)
        if temp != 1.0:
            p = p / temp

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)))
        v = v.view(v.size(0), -1)
        v = F.relu(self.value_fc1(v))
        v = torch.tanh(self.value_fc2(v)).view(-1)  # v2modelと同じ1次元出力に合わせる

        return p, v
