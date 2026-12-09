# v2learn.py

import numpy as np
import tensorflow as tf

print("*** eager =", tf.executing_eagerly())

from sgf import sgf2feed, import_sgf
from v2model import DualNetworkV2


def learn_v2(
    lr_=1e-4,
    dr_=0.5,
    sgf_dir="sgf/",
    use_gpu=False,
    gpu_cnt=1,
    model_no=20
):

    sgf_list = import_sgf(sgf_dir)

    feature, move, result = sgf2feed(sgf_list)

    feature = feature.astype(np.float32)
    move = move.astype(np.float32)
    result = result.astype(np.float32)

    model = DualNetworkV2()

    #
    # build
    #
    dummy = tf.zeros(
        [1, 81, feature.shape[-1]],
        dtype=tf.float32
    )
    model(dummy)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=lr_
        ),
        loss=[
            "categorical_crossentropy",
            "mse"
        ]
    )
    #PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP
    print(feature.shape)
    print(move.shape)
    print(result.shape)
    y = model(feature[:3])
    print(type(y))
    print(len(y))
    print(y[0])
    print(y[1])
    #print(y[0].shape)
    #print(y[1].shape)
    #pppppppppppppppppppppppppppppppppppppppppppppppppppp
    model.fit(
        feature,
        [move, result.reshape(-1, 1)],
        batch_size=128,
        epochs=10,
        validation_split=0.01
    )

    #
    # save
    #
    if model_no == 20:

        save_file = "v2model.keras"

    elif model_no == 21:

        save_file = "v2model21.keras"

    else:

        save_file = "v2model.keras"

    model.save(save_file)

    print("saved", save_file)
