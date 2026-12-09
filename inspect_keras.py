# inspect_keras.py
# -*- coding: utf-8 -*-

import numpy as np
import csv
from v2model import DualNetworkV2

print(DualNetworkV2)

import tensorflow as tf

KERAS_PATH = "v2model30k.keras"
# KERAS_PATH = "v2model.keras"

model = tf.keras.models.load_model(
    KERAS_PATH,
    custom_objects={
        "DualNetworkV2": DualNetworkV2
    },
    compile=False
)

def print_header(title):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)


def inspect_keras(path):

    print_header("LOAD MODEL")

    model = tf.keras.models.load_model(
        path,
        compile=False
    )

    print("model =", path)

    #
    # summary
    #
    print_header("MODEL SUMMARY")

    model.summary()

    #
    # layers
    #
    print_header("LAYERS")

    print("layer count =", len(model.layers))

    for layer in model.layers:

        try:
            shape = layer.output_shape
        except:
            shape = "?"

        print(
            f"{layer.name:40s} "
            f"{layer.__class__.__name__:20s} "
            f"{shape}"
        )

    #
    # weights
    #
    print_header("WEIGHTS")

    weights = model.weights

    print("weight count =", len(weights))
    print()

    total_params = 0
    fingerprint = 0.0

    csv_rows = []

    for w in weights:

        arr = w.numpy()

        params = int(np.prod(arr.shape))
        total_params += params

        mean = float(arr.mean())
        std = float(arr.std())

        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())

        fingerprint += mean

        print(
            f"{w.name:60s} "
            f"{str(arr.shape):20s}"
        )

        csv_rows.append([
            w.name,
            str(arr.shape),
            params,
            float(arr.min()),
            float(arr.max()),
            mean,
            std,
            nan_count,
            inf_count
        ])

    #
    # parameter summary
    #
    print_header("PARAMETER SUMMARY")

    print("total parameters =", total_params)

    #
    # fingerprint
    #
    print_header("MODEL FINGERPRINT")

    print(fingerprint)

    #
    # csv
    #
    # csv_file = "v2modelkerascsv.csv"
    csv_file = "v2model30kkerascsv.csv"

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

    print()
    print("saved :", csv_file)


if __name__ == "__main__":
    inspect_keras(KERAS_PATH)

