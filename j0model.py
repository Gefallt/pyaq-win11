import torch
import torch.nn.functional as F
from torch import nn

# 可能であれば j0board から定数を読み込む形にすると拡張しやすいです
# from j0board import BSIZE, BVCNT, FEATURE_CNT, ACTION_CNT
BSIZE = 9
BVCNT = BSIZE * BSIZE
FEATURE_CNT = 7
ACTION_CNT = BVCNT + 1  # 81マス + パス = 82


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out, inplace=True)


class J0DualNetwork(nn.Module):
    def __init__(
        self,
        in_channels: int = FEATURE_CNT,
        num_actions: int = ACTION_CNT,
        num_blocks: int = 5,
        channels: int = 64,
    ):
        super().__init__()
        # 入力層: [Batch, C, 9, 9] -> [Batch, 64, 9, 9]
        self.conv_in = nn.Conv2d(
            in_channels, channels, kernel_size=3, padding=1, bias=False
        )
        self.bn_in = nn.BatchNorm2d(channels)

        # 中間層: ResBlockの積み重ね
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

        # Policy Head (次の1手のロジット出力)
        self.policy_conv = nn.Conv2d(channels, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * BVCNT, num_actions)

        # Value Head (勝率予測: -1.0 〜 +1.0)
        self.value_conv = nn.Conv2d(channels, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(1 * BVCNT, 64)
        self.value_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor, temp: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        # [Batch, 81, C] で渡された場合は [Batch, C, 9, 9] に変換（既存コードとの互換用）
        if x.dim() == 3:
            b, _, c = x.shape
            x = x.view(b, BSIZE, BSIZE, c).permute(0, 3, 1, 2).contiguous()

        x = F.relu(self.bn_in(self.conv_in(x)), inplace=True)
        x = self.blocks(x)

        # Policy
        p = F.relu(self.policy_bn(self.policy_conv(x)), inplace=True)
        p = torch.flatten(p, 1)
        p = self.policy_fc(p)
        if temp != 1.0:
            p = p / temp

        # Value
        v = F.relu(self.value_bn(self.value_conv(x)), inplace=True)
        v = torch.flatten(v, 1)
        v = F.relu(self.value_fc1(v), inplace=True)
        v = torch.tanh(self.value_fc2(v)).squeeze(-1)

        return p, v

    @torch.no_grad()
    def predict(self, x: torch.Tensor, temp: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
        """対局・探索（MCTS）用の推論メソッド（確率値に変換して返す）"""
        self.eval()
        logits, value = self.forward(x, temp=temp)
        probs = F.softmax(logits, dim=-1)
        return probs, value
