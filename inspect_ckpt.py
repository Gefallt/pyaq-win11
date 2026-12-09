# -*- coding: utf-8 -*-
import numpy as np
import csv

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

from board import Board
from search import Tree

#
# ここだけ変更
#
CKPT_PATH = "model.ckpt"
# CKPT_PATH = "model30k.ckpt"


def print_header(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def inspect_checkpoint(path):
    print_header("CHECKPOINT VARIABLES")
    try:
        vars_ = tf.train.list_variables(path)
        print("checkpoint =", path)
        print("variable count =", len(vars_))
        print()
        for name, shape in vars_:
            print(f"{name:50} {shape}")
    except Exception as e:
        print("FAILED TO READ CHECKPOINT")
        print(type(e).__name__)
        print(e)
        return
    #
    # Tree生成
    #
    print_header("CREATE TREE")
    try:
        tree = Tree(
            ckpt_path=path,
            use_gpu=False
        )
        print("Tree created successfully")
    except Exception as e:
        print("Tree creation failed")
        print(type(e).__name__)
        print(e)
        return
    #
    # Board生成
    #
    print_header("CREATE BOARD")
    try:
        board = Board()
        print("move_cnt =", board.move_cnt)
    except Exception as e:
        print("Board creation failed")
        print(type(e).__name__)
        print(e)
        return
    #
    # evaluate確認
    #
    print_header("EVALUATE")
    try:
        policy, value = tree.evaluate(board)
        print("policy shape =", policy.shape)
        print("value shape  =", value.shape)
        print()
        print("policy sum   =", float(policy[0].sum()))
        print("policy min   =", float(policy[0].min()))
        print("policy max   =", float(policy[0].max()))
        print("policy argmax=", int(policy[0].argmax()))
        print()
        print("value =", float(value[0]))
    except Exception as e:
        print("evaluate failed")
        print(type(e).__name__)
        print(e)
        return
    #
    # search確認
    #
    print_header("SEARCH")
    try:
        move, win_rate = tree.search(
            board,
            time_=0.1
        )
        print()
        print("best move =", move)
        print("win rate  =", win_rate)
    except Exception as e:
        print("search failed")
        print(type(e).__name__)
        print(e)
        return
    #
    # graph内の変数確認
    #
    print_header("GRAPH VARIABLES")
    try:
        with tree.graph.as_default():
            vars_ = tf.global_variables()
            print("variable count =", len(vars_))
            print()
            for v in vars_:
                try:
                    shape = v.shape.as_list()
                except Exception:
                    shape = "?"
                print(f"{v.name:50} {shape}")
    except Exception as e:
        print("graph inspection failed")
        print(type(e).__name__)
        print(e)
    #
    # trainable variables
    #
    print_header("TRAIN VARIABLES")
    try:
        with tree.graph.as_default():
            vars_train = tf.get_collection("vars_train")
            print("train variable count =", len(vars_train))
            print()
            for v in vars_train:
                try:
                    shape = v.shape.as_list()
                except Exception:
                    shape = "?"
                print(f"{v.name:50} {shape}")
    except Exception as e:
        print("train variable inspection failed")
        print(type(e).__name__)
        print(e)
    #
    # train list  -> csv
    #
    #print_header("TRAIN LIST VARIABLES")
    reader = tf.train.NewCheckpointReader(path)
    for name, shape in tf.train.list_variables(path):
        arr = reader.get_tensor(name)
        total_params = 0
        csv_rows = []
        for name, shape in tf.train.list_variables(path):
            arr = reader.get_tensor(name)
            params = int(np.prod(arr.shape))
            total_params += params
            nan_count = int(np.isnan(arr).sum())
            inf_count = int(np.isinf(arr).sum())
            #print(name)
            #print("shape   =", arr.shape)
            #print("params  =", params)
            #print("min     =", float(arr.min()))
            #print("max     =", float(arr.max()))
            #print("mean    =", float(arr.mean()))
            #print("std     =", float(arr.std()))
            #print("nan     =", nan_count)
            #print("inf     =", inf_count)
            #print("sample  =", arr.flatten()[:10])
            #print()

            csv_rows.append([
                name,
                str(arr.shape),
                params,
                float(arr.min()),
                float(arr.max()),
                float(arr.mean()),
                float(arr.std()),
                nan_count,
                inf_count
            ])

    #
    # PARAMETER SUMMARY
    #    
    print_header("PARAMETER SUMMARY")
    print("total parameters =", total_params)

    #
    # fingerprint
    #    
    print_header("CHECKPOINT FINGERPRINT")
    fingerprint = 0.0
    for name, shape in tf.train.list_variables(path):
        arr = reader.get_tensor(name)
        fingerprint += float(arr.mean())
    print(fingerprint)

    # >>>
    csv_file = "modelckptcsv.csv"

    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "name",
            "shape",
            "params",
            "min",
            "max",
            "mean",
            "std",
            "nan",
            "inf"
        ])

        writer.writerows(csv_rows)
        
    print("saved :", csv_file)
# <<<

    print_header("SUCCESS")
    print("Checkpoint loaded and searched successfully.")


if __name__ == "__main__":

    inspect_checkpoint(CKPT_PATH)