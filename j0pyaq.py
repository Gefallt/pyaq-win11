#!/usr/bin/env python
# -*- coding: utf-8 -*-  # noqa: UP009
"""PyTorch self-play for j0PyAQ (v2 / DualNetworkP2 & DualNetworkPT compatible)."""

import argparse
import os
import sys
from collections import Counter

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import torch

from j0board import BVCNT, FEATURE_CNT, PASS, Board
from j0model import J0DualNetwork
from j0search import Tree as PtTree
from p1model import DualNetworkPT
from p2model import DualNetworkP2

# CPUでの推論を高速化
torch.set_num_threads(4)


class PyTorchTree(PtTree):
    """Keep J0search's tree search, supporting both J0DualNetwork and DualNetworkP2."""

    def set_sess(self, ckpt_path, use_gpu=False):
        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )
        if use_gpu and self.device.type != "cuda":
            sys.stderr.write("warning: CUDA unavailable; using CPU\n")

        checkpoint = torch.load(ckpt_path, map_location=self.device)

        # 1. 新モデル (J0DualNetwork / DualNetworkP2) の場合
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            self.is_p2 = True
            state_dict = checkpoint["model_state_dict"]
            # biasキーの有無で DualNetworkP2 と J0DualNetwork を判別
            NetClass = (
                DualNetworkP2 if "policy_conv.bias" in state_dict else J0DualNetwork
            )
            self.model = NetClass(
                in_channels=checkpoint.get("in_channels", FEATURE_CNT),
                num_actions=checkpoint.get("num_actions", BVCNT + 1),
                num_blocks=checkpoint.get("num_blocks", 5),
                channels=checkpoint.get("channels", 64),
            ).to(self.device)
            self.model.load_state_dict(state_dict, strict=True)
        # 2. 従来の p1model30k.pt (DualNetworkPT) の場合
        else:
            self.is_p2 = False
            self.model = DualNetworkPT().to(self.device)
            self.model.load_state_dict(checkpoint, strict=True)

        self.model.eval()

    def evaluate(self, b):
        x = np.asarray(b.feature(), dtype=np.float32).reshape(1, BVCNT, FEATURE_CNT)
        with torch.inference_mode():
            x_tensor = torch.from_numpy(x).to(self.device)
            if self.is_p2:
                # DualNetworkP2 は生の Logits を返すため Softmax で確率に変換する
                logits, value = self.model(x_tensor, temp=1.0)
                prob = torch.softmax(logits, dim=1)
            else:
                # DualNetworkPT は内部で Softmax 済みの確率を返す
                prob, value = self.model(
                    x_tensor,
                    temp=1.0,
                    dr=1.0,
                    training=False,
                )
        return prob.cpu().numpy(), value.cpu().numpy().reshape(-1)


def loop_key(b):
    return (b.color.tobytes(), b.turn)


def main():
    parser = argparse.ArgumentParser(description="PyTorch PyAQ self-play (J0)")
    parser.add_argument("--self", dest="self_play", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--model",
        type=int,
        choices=(50, 51, 52, 31, 32, 33, 34, 35),
        required=True,
        help="50: j0 vs j0, 51: j0 vs p2_30k, 52: p2_30k vs j0, 31: p1_30k vs p2, 32: p2 vs p1_30k, 33: p2_21 vs p2, 34: p2 vs p2_21",
    )
    parser.add_argument(
        "--games", type=int, default=1, help="Number of games (default: 1)"
    )
    parser.add_argument(
        "--byoyomi", type=float, default=1.0, help="Seconds per move (default: 1.0)"
    )
    parser.add_argument("--cpu", action="store_true", help="Use CPU (default)")
    args = parser.parse_args()

    if not args.self_play:
        parser.error("--self is required")

    # 対戦カードの組み合わせ
    if args.model == 50:
        black_model = "j0model.pt"
        white_model = "j0model.pt"
    elif args.model == 51:
        black_model = "j0model.pt"
        white_model = "p1model30k.pt"
    elif args.model == 52:
        black_model = "p1model30k.pt"
        white_model = "j0model.pt"
    elif args.model == 31:
        black_model = "p1model30k.pt"
        white_model = "p2model.pt"
    elif args.model == 32:
        black_model = "p2model.pt"
        white_model = "p1model30k.pt"
    elif args.model == 33:
        black_model = "p2model21.pt"
        white_model = "p2model.pt"
    elif args.model == 34:
        black_model = "p2model.pt"
        white_model = "p2model21.pt"
    elif args.model == 35:
        black_model = "p2model.pt"
        white_model = "p1model.pt"

    sys.stderr.write(
        f"\nBattle Mode {args.model}\n"
        f"Black={black_model}\n"
        f"White={white_model}\n"
        f"Games={args.games}, Byoyomi={args.byoyomi}s\n\n"
    )

    black_tree = PyTorchTree(black_model, use_gpu=False)
    white_tree = PyTorchTree(white_model, use_gpu=False)
    black_tree.byoyomi = args.byoyomi
    white_tree.byoyomi = args.byoyomi

    results = Counter()
    game_count = args.games

    for game_no in range(1, game_count + 1):
        sys.stderr.write(f"\n===== Game {game_no}/{game_count} =====\n")

        b = Board()
        black_tree.clear()
        white_tree.clear()

        seen = {loop_key(b)}
        loop_detected = False

        while b.move_cnt < BVCNT * 2:
            prev_move = b.prev_move
            tree = black_tree if b.turn == 1 else white_tree

            move, _ = tree.search(b, 0, clean=False)
            # 万が一探索木が違法手（すでに石がある場所など）を返した場合は PASS にフォールバックする
            # >>>20261223-1
            # if b.play(move, False) != 0:
            #    raise RuntimeError(f"Illegal move in game {game_no}: {move}")
            if b.play(move, False) != 0:
                sys.stderr.write(
                    f"Warning: Illegal move {move} in game {game_no}, fallback to PASS\n"
                )
                move = PASS
                b.play(move, False)
            # <<<20261223-1

            b.showboard()

            if prev_move == PASS and move == PASS:
                break

            key = loop_key(b)

            if key in seen:
                loop_detected = True
                sys.stderr.write(f"LOOP detected: Game {game_no}, move {b.move_cnt}\n")
                break

            seen.add(key)

        if loop_detected:
            results["Loop"] += 1
            sys.stderr.write(f"Game {game_no} result: Loop\n")
            continue

        score_list = []
        b_cpy = Board()

        for _ in range(256):
            b.copy(b_cpy)
            b_cpy.rollout(show_board=False)
            score_list.append(b_cpy.score())

        score = Counter(score_list).most_common(1)[0][0]

        if score > 0:
            results["Black"] += 1
            result_str = f"B+{abs(score):.1f}"
        elif score < 0:
            results["White"] += 1
            result_str = f"W+{abs(score):.1f}"
        else:
            results["Draw"] += 1
            result_str = "Draw"

        sys.stderr.write(f"Game {game_no} result: {result_str}\n")

    sys.stderr.write(
        "\n========== FINAL RESULTS ==========\n"
        f"Games : {game_count}\n"
        f"Black ({black_model}) : {results['Black']}\n"
        f"White ({white_model}) : {results['White']}\n"
        f"Draw  : {results['Draw']}\n"
        f"Loop  : {results['Loop']}\n"
        "===================================\n"
    )


if __name__ == "__main__":
    main()
