#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PyTorch self-play for PyAQ. Uses the existing v2search search algorithm."""

import argparse
from collections import Counter
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import torch
from board import Board, BVCNT, PASS, FEATURE_CNT
from p1model import DualNetworkPT
from v2search import Tree as KerasTree


class PyTorchTree(KerasTree):
    """Keep v2search's tree search, replacing only model loading/inference."""

    def set_sess(self, ckpt_path, use_gpu=False):
        self.device = torch.device(
            "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
        )
        if use_gpu and self.device.type != "cuda":
            sys.stderr.write("warning: CUDA unavailable; using CPU\n")
        self.model = DualNetworkPT().to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def evaluate(self, b):
        x = np.asarray(b.feature(), dtype=np.float32).reshape(
            1, BVCNT, FEATURE_CNT
        )
        with torch.inference_mode():
            prob, value = self.model(
                torch.from_numpy(x).to(self.device),
                temp=1.0,
                dr=1.0,
                training=False,
            )
        return prob.cpu().numpy(), value.cpu().numpy().reshape(-1)

# >>>
def loop_key(b):
    return (b.color.tobytes(), b.turn)
# <<<

def main():
    parser = argparse.ArgumentParser(description="PyTorch PyAQ self-play")
    parser.add_argument("--self", dest="self_play", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--model", type=int, choices=(30, 31), required=True)
    parser.add_argument("--cpu", action="store_true", help="Use CPU (default)")
    args = parser.parse_args()

    if not args.self_play:
        parser.error("--self is required")

    black_model = "p1model30k.pt" if args.model == 30 else "p1model.pt"
    white_model = "p1model30k.pt"
    sys.stderr.write(
        f"\nBattle Mode {args.model}\nBlack={black_model}\n"
        f"White={white_model}\n\n"
    )

    black_tree = PyTorchTree(black_model, use_gpu=False)
    white_tree = PyTorchTree(white_model, use_gpu=False)
    #b = Board()
    #while b.move_cnt < BVCNT * 2:
    #    prev_move = b.prev_move
    #    tree = black_tree if b.turn == 1 else white_tree
    #    move, _ = tree.search(b, 0, clean=False)
    #    b.play(move, False)
    #    b.showboard()
    #    if prev_move == PASS and move == PASS:
    #        break
    #score_list = []
    #b_cpy = Board()
    #for _ in range(256):
    #    b.copy(b_cpy)
    #    b_cpy.rollout(show_board=False)
    #    score_list.append(b_cpy.score())
    #score = Counter(score_list).most_common(1)[0][0]
    #if score == 0:
    #    result_str = "Draw"
    #else:
    #    result_str = "%s+%.1f" % ("B" if score > 0 else "W", abs(score))
    #sys.stderr.write(
    #    "result: %s [B=%s W=%s]\n" % (result_str, black_model, white_model)
    #)
    results = Counter()
    game_count = 100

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

            if b.play(move, False) != 0:
                raise RuntimeError(
                    f"Illegal move in game {game_no}: {move}"
                )

            b.showboard()

            if prev_move == PASS and move == PASS:
                break

            key = loop_key(b)

            if key in seen:
                loop_detected = True
                sys.stderr.write(
                    f"LOOP detected: Game {game_no}, "
                    f"move {b.move_cnt}\n"
                )
                break

            seen.add(key)

        if loop_detected:
            results["Loop"] += 1
            sys.stderr.write(
                f"Game {game_no} result: Loop\n"
            )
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

        sys.stderr.write(
            f"Game {game_no} result: {result_str}\n"
        )

    sys.stderr.write(
        "\n========== FINAL RESULTS ==========\n"
        f"Games : {game_count}\n"
        f"Black : {results['Black']}\n"
        f"White : {results['White']}\n"
        f"Draw  : {results['Draw']}\n"
        f"Loop  : {results['Loop']}\n"
        "===================================\n"
    )
    # <<< 2026/12/11 13:57

if __name__ == "__main__":
    main()
