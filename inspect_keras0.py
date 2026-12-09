# -*- coding: utf-8 -*-

import numpy as np
import tensorflow as tf

from board import *
from v2model import *


MODEL_PATH = "v2model.keras"
###MODEL_PATH = "v2model30k.keras"

def header(title):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)
#
# 1. Keras File Load
#
header("LOAD KERAS MODEL")
loaded_model = None
try:
    loaded_model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "DualNetworkV2": DualNetworkV2,
        },
        compile=False
    )
    print("SUCCESS")
except Exception as e:
    print("FAILED")
    print(type(e).__name__)
    print(e)
#
# 2. Fresh Model Build
#
header("CREATE FRESH MODEL")
try:
    fresh_model = DualNetworkV2()
    x = tf.zeros(
        (
            1,
            BVCNT,
            FEATURE_CNT
        ),
        dtype=tf.float32
    )
    p, v = fresh_model(x)
    print("SUCCESS")
    print("policy shape =", p.shape)
    print("value shape  =", v.shape)
except Exception as e:
    print("FAILED")
    print(type(e).__name__)
    print(e)
    raise
#
# 3. Fresh Model Summary
#
header("FRESH MODEL SUMMARY")
fresh_model.summary(
    expand_nested=True,
    show_trainable=True
)
#
# 4. Fresh Model Layers
#
header("FRESH MODEL LAYERS")
for i, layer in enumerate(fresh_model.layers):
    print()
    print(f"[{i}]")
    print("name  =", layer.name)
    print("class =", layer.__class__.__name__)
    try:
        print(
            "params=",
            layer.count_params()
        )
    except:
        pass
#
# 5. Fresh Weight List
#
header("FRESH MODEL WEIGHTS")
total_params = 0
for i, w in enumerate(fresh_model.weights):
    cnt = int(np.prod(w.shape))
    total_params += cnt
    print(
        f"[{i:03}] "
        f"{w.name:50} "
        f"{tuple(w.shape)} "
        f"params={cnt}"
    )
print()
print("weight count =", len(fresh_model.weights))
print("total params =", total_params)
#
# 6. Fresh Forward Test
#
header("FRESH FORWARD TEST")
try:
    x = np.zeros(
        (
            1,
            BVCNT,
            FEATURE_CNT
        ),
        dtype=np.float32
    )
    policy, value = fresh_model(
        x,
        training=False
    )
    p = policy.numpy()
    v = value.numpy()
    print("policy shape =", p.shape)
    print("value shape  =", v.shape)
    print()
    print("policy sum   =", p.sum())
    print("policy min   =", p.min())
    print("policy max   =", p.max())
    print("policy argmax=", p.argmax())
    print()
    print("value =", float(v[0][0]))
except Exception as e:
    print(type(e).__name__)
    print(e)
#
# 7. Loaded Model Analysis
#
if loaded_model is not None:
    header("LOADED MODEL SUMMARY")
    loaded_model.summary(
        expand_nested=True,
        show_trainable=True
    )
    header("LOADED MODEL WEIGHTS")
    total_params = 0
    for i, w in enumerate(loaded_model.weights):
        cnt = int(np.prod(w.shape))
        total_params += cnt
        print(
            f"[{i:03}] "
            f"{w.name:50} "
            f"{tuple(w.shape)} "
            f"params={cnt}"
        )
    print()
    print("weight count =", len(loaded_model.weights))
    print("total params =", total_params)
    header("LOADED MODEL FORWARD TEST")
    try:
        x = np.zeros(
            (
                1,
                BVCNT,
                FEATURE_CNT
            ),
            dtype=np.float32
        )
        policy, value = loaded_model(
            x,
            training=False
        )
        p = policy.numpy()
        v = value.numpy()
        print("policy shape =", p.shape)
        print("value shape  =", v.shape)
        print()
        print("policy sum   =", p.sum())
        print("policy min   =", p.min())
        print("policy max   =", p.max())
        print("policy argmax=", p.argmax())
        print()
        ###print("value =", float(v[0][0]))
        print("value =", float(v[0]))
    except Exception as e:
        print(type(e).__name__)
        print(e)
#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
print(type(loaded_model)) 
print(loaded_model)
header("BOARD FORWARD TEST")
b = Board()
x = np.reshape(
    b.feature(),
    (1, BVCNT, FEATURE_CNT)
).astype(np.float32)

policy, value = loaded_model(
    x,
    training=False
)
p = policy.numpy()[0]
# ppppppppppppppppppppppppppppppppppppppppppppppp
print(type(value))
print(value.shape)
print(value.numpy())
# PPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP
#xx print("value =", float(value.numpy()[0][0]))
#xx print("value =", float(value.numpy()))
print("value =", float(np.asarray(value).squeeze()))
idx = np.argsort(p)[::-1]
for i in range(20):
    rv = idx[i]
    print(
        i,
        rv,
        p[rv]
    )
#<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
header("DONE")