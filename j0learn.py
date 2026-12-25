# -*- coding: utf-8 -*-  # noqa: UP009
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

# CPUの計算速度を上げる設定（PCのコア数に合わせて調整可）
torch.set_num_threads(4)

from j0model import J0DualNetwork
from j0sgf import import_sgf, sgf2feed


def learn_j0(
    lr_=1e-3, sgf_dir="sgf/", use_gpu=False, model_no=50, epochs=8, batch_size=64
):
    device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
    print(f"*** Using device: {device} ***")

    # 1. SGF読み込み
    sgf_list = import_sgf(sgf_dir)
    feature, move, result = sgf2feed(sgf_list)
    print("Data shapes:", feature.shape, move.shape, result.shape)

    N, _, C = feature.shape
    num_actions = move.shape[-1]

    # 2. テンソル変換
    x_tensor = (
        torch.tensor(feature, dtype=torch.float32)
        .view(N, 9, 9, C)
        .permute(0, 3, 1, 2)
        .contiguous()
    )
    if move.ndim == 2:
        y_move_tensor = torch.tensor(np.argmax(move, axis=1), dtype=torch.long)
    else:
        y_move_tensor = torch.tensor(move, dtype=torch.long)
    y_result_tensor = torch.tensor(result.reshape(-1), dtype=torch.float32)

    # 3. 学習用と検証用に分割
    dataset = TensorDataset(x_tensor, y_move_tensor, y_result_tensor)
    val_size = max(1, int(len(dataset) * 0.01))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # 4. モデル構築（p2model.py から読み込み）
    num_blocks = 5
    channels = 64
    model = J0DualNetwork(
        in_channels=C, num_actions=num_actions, num_blocks=num_blocks, channels=channels
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    criterion_policy = nn.CrossEntropyLoss()
    criterion_value = nn.MSELoss()

    # 5. 学習ループ
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for bx, by_move, by_res in train_loader:
            bx, by_move, by_res = bx.to(device), by_move.to(device), by_res.to(device)
            optimizer.zero_grad()
            pred_p, pred_v = model(bx)
            loss = criterion_policy(pred_p, by_move) + criterion_value(pred_v, by_res)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * bx.size(0)

        scheduler.step()
        train_loss /= train_size

        # 検証
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for bx, by_move, by_res in val_loader:
                bx, by_move, by_res = (
                    bx.to(device),
                    by_move.to(device),
                    by_res.to(device),
                )
                pred_p, pred_v = model(bx)
                val_loss += (
                    criterion_policy(pred_p, by_move) + criterion_value(pred_v, by_res)
                ).item() * bx.size(0)
                correct += (torch.argmax(pred_p, dim=1) == by_move).sum().item()

        val_loss /= val_size
        val_acc = correct / val_size * 100
        print(
            f"Epoch [{epoch + 1}/{epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | 一致率: {val_acc:.1f}%"
        )

    # 6. 保存
    if model_no == 50:
        save_file = "j0model.pt"
    elif model_no == 51:
        save_file = "j0model51.pt"
    else:
        save_file = f"j0model{model_no}.pt"

    torch.save(
        {
            "in_channels": C,
            "num_actions": num_actions,
            "num_blocks": num_blocks,
            "channels": channels,
            "model_state_dict": model.state_dict(),
        },
        save_file,
    )

    print("saved", save_file)


if __name__ == "__main__":
    learn_j0()
