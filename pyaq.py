#!/usr/bin/env python
# -*- coding: utf-8 -*-

from collections import Counter
import sys
# >>>
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
# <<<

from board import *
# ##import gtp

print("*** pyaq start ***")

if __name__ == "__main__":

    args = sys.argv

    #
    # launch mode
    #
    # 0 : gtp
    # 1 : self play
    # 2 : learn
    #
    launch_mode = 0

    byoyomi = 3.0
    main_time = 0.0

    quick = False
    random = False
    clean = False

    use_gpu = False      # True

    #
    # model number
    #
    # 0 : model.ckpt vs model.ckpt
    # 1 : model30k.ckpt vs model.ckpt
    # 2 : model.ckpt vs model30k.ckpt
    # 20: v2model.keras vs v2model.keras
    # 21: v2model30k.keras vs v2model.keras
    # 22: v2model.keras vs v2model30k.keras
    #
    model_no = 0
    #
    # argument parse
    #
    for arg in args:
        if arg.find("self") >= 0:
            launch_mode = 1
        elif arg.find("learn") >= 0:
            launch_mode = 2
        elif arg.find("quick") >= 0:
            quick = True
        elif arg.find("random") >= 0:
            random = True
        elif arg.find("clean") >= 0:
            clean = True
        elif arg.find("main_time") >= 0:
            main_time = float(arg[arg.find("=") + 1:])
        elif arg.find("byoyomi") >= 0:
            byoyomi = float(arg[arg.find("=") + 1:])
        elif arg.find("cpu") >= 0:
            use_gpu = False
        elif arg.find("model=") >= 0:
            model_no = int(arg.split("=")[1])
    #
    # GTP
    #
    if launch_mode == 0:
        import gtp
        gtp.call_gtp(
            main_time,
            byoyomi,
            quick,
            clean,
            use_gpu
        )
    #
    # Self Play
    #
    elif launch_mode == 1:
        if model_no >= 20:
            import v2search
        else:
            import search
        b = Board()
        #
        # random mode
        #
        if random:
            if model_no != 0:
                sys.stderr.write(
                    "warning: --model ignored in random mode\n"
                )
        else:
            #
            # model selection
            #
            if model_no == 1:
                black_model = "model30k.ckpt"
                white_model = "model.ckpt"
            elif model_no == 2:
                black_model = "model.ckpt"
                white_model = "model30k.ckpt"
            elif model_no == 20:
                black_model = "v2model.keras"
                white_model = "v2model.keras"
            elif model_no == 21:
                black_model = "v2model30k.keras"
                white_model = "v2model.keras"
            elif model_no == 22:
                black_model = "v2model.keras"
                white_model = "v2model30k.keras"
            else:
                black_model = "model.ckpt"
                white_model = "model.ckpt"
            #pppppppppppppppppppppppppppppppppppppppppppppp
            sys.stderr.write(
                "\nBattle Mode %d\n"
                "Black=%s\n"
                "White=%s\n\n"
                % (
                    model_no,
                    black_model,
                    white_model
                )
            )
            #ppppppppppppppppppppppppppppppppppppppppppppppp
            # 
            # black tree  
            #
            if black_model.endswith(".keras"):
                black_tree = v2search.Tree(
                    black_model,
                    use_gpu
                )
            else:
                black_tree = search.Tree(
                    black_model,
                    use_gpu
                )
            #
            # white tree
            #
            if white_model.endswith(".keras"):
                white_tree = v2search.Tree(
                    white_model,
                    use_gpu
                )
            else:
                white_tree = search.Tree(
                    white_model,
                    use_gpu
                )
        #LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL
        while b.move_cnt < BVCNT * 2:
            prev_move = b.prev_move
            #
            # random vs random
            #
            if random:

                move = b.random_play()
            #
            # quick mode
            #
            elif quick:
                tree = (
                    black_tree
                    if b.turn == 1
                    else white_tree
                )
                move, _ = tree.search(
                    b,
                    0,
                    clean=clean
                )
                b.play(move, False)
            #
            # normal search
            #
            else:
                if b.turn == 1:
                    move, _ = black_tree.search(
                        b,
                        0,
                        clean=clean
                    )
                else:
                    move, _ = white_tree.search(
                        b,
                        0,
                        clean=clean
                    )
                b.play(move, False)
            #?????????????????????????????????????????    
            b.showboard()
            if prev_move == PASS and move == PASS:
                break
        #LLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLLL
        score_list = []

        b_cpy = Board()
        for i in range(256):
            b.copy(b_cpy)
            b_cpy.rollout(
                show_board=False
            )
            score_list.append(
                b_cpy.score()
            )
        score = Counter(
            score_list
        ).most_common(1)[0][0]

        if score == 0:
            result_str = "Draw"
        else:
            winner = "B" if score > 0 else "W"
            result_str = "%s+%.1f" % (
                winner,
                abs(score)
            )
        if random:
            sys.stderr.write(
                "result: %s [random]\n"
                % result_str
            )
        else:
            sys.stderr.write(
                "result: %s [B=%s W=%s]\n"
                % (
                    result_str,
                    black_model,
                    white_model
                )
            )
    #
    # Learn
    #
    else:

        #
        # Keras version
        #
        if model_no >= 20:

            from v2learn import learn_v2

            learn_v2(
                lr_=3e-4,
                dr_=0.5,
                sgf_dir="sgf/",
                use_gpu=use_gpu,
                model_no=model_no
            )

        #
        # Original TF1 version
        #
        else:

            import learn

            learn.learn(
                3e-4,
                0.5,
                sgf_dir="sgf/",
                use_gpu=use_gpu,
                gpu_cnt=1
            )
