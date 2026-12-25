# -*- coding: utf-8 -*-
"""PyTorch implementation of the calculations in v2model.py."""
import torch
from torch import nn
from torch.nn import functional as F

FILTER_CNT = 96
BLOCK_CNT = 6
BSIZE = 9
BVCNT = BSIZE * BSIZE
FEATURE_CNT = 7


class ResidualBlock(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.conv0 = nn.Conv2d(input_size, FILTER_CNT, 3, padding=1, bias=True)
        self.conv1 = nn.Conv2d(FILTER_CNT, FILTER_CNT, 3, padding=1, bias=True)

    def forward(self, x, keep_prob=1.0):
        h = F.relu(self.conv0(x))
        h = self.conv1(h)
        if keep_prob < 1.0:
            h = F.dropout(h, p=1.0 - keep_prob, training=True)
        channels = x.shape[1]
        if channels < FILTER_CNT:
            x = F.pad(x, (0, 0, 0, 0, 0, FILTER_CNT - channels))
        elif channels > FILTER_CNT:
            x = x[:, :FILTER_CNT, :, :]
        return F.relu(h + x)


class DualNetworkPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([
            ResidualBlock(FEATURE_CNT if i == 0 else FILTER_CNT)
            for i in range(BLOCK_CNT)
        ])
        # Keras has a separate bias for every board position, not Conv2d bias.
        self.pfc_conv = nn.Conv2d(FILTER_CNT, 2, 1, bias=False)
        self.pfc_bias0 = nn.Parameter(torch.zeros(BSIZE, BSIZE, 2))
        self.pfc_fc = nn.Linear(BVCNT * 2, BVCNT + 1)
        self.vfc_conv = nn.Conv2d(FILTER_CNT, 1, 1, bias=False)
        self.vfc_bias0 = nn.Parameter(torch.zeros(BSIZE, BSIZE, 1))
        self.vfc_fc1 = nn.Linear(BVCNT, 256)
        self.vfc_fc2 = nn.Linear(256, 1)

    def forward(self, x, temp=1.0, dr=1.0, training=False):
        if temp <= 0:
            raise ValueError('temp must be greater than zero')
        if not 0.0 < dr <= 1.0:
            raise ValueError('dr must be in (0, 1]')
        # Match tf.reshape(x, [-1, 9, 9, 7]) then switch NHWC to NCHW.
        x = x.reshape(-1, BSIZE, BSIZE, FEATURE_CNT).permute(0, 3, 1, 2)
        for i, block in enumerate(self.blocks):
            keep_prob = 1.0 - (1.0 - dr) / BLOCK_CNT * i
            # v2model.py applies dropout according to dr, even if training=False.
            x = block(x, keep_prob)
        # Return to NHWC BEFORE flattening: TensorFlow reshapes NHWC tensors.
        p = self.pfc_conv(x).permute(0, 2, 3, 1)
        p = (p + self.pfc_bias0).reshape(-1, BVCNT * 2)
        policy = F.softmax(self.pfc_fc(p) / temp, dim=1)
        v = self.vfc_conv(x).permute(0, 2, 3, 1)
        v = (v + self.vfc_bias0).reshape(-1, BVCNT)
        v = F.relu(self.vfc_fc1(v))
        value = torch.tanh(self.vfc_fc2(v)).reshape(-1)
        return policy, value
