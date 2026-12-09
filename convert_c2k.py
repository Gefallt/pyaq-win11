import tensorflow as tf
import numpy as np

from v2model import DualNetworkV2
from board import *

ckpt = "model30k.ckpt"

reader = tf.train.load_checkpoint(ckpt)

model = DualNetworkV2()

dummy = tf.zeros((1,BVCNT,FEATURE_CNT))
model(dummy)

#
# policy
#
model.pfc_weight0.assign(reader.get_tensor("pfc/weight0"))
model.pfc_bias0.assign(reader.get_tensor("pfc/bias0"))
model.pfc_weight1.assign(reader.get_tensor("pfc/weight1"))
model.pfc_bias1.assign(reader.get_tensor("pfc/bias1"))

#
# residual blocks
#
for i in range(6):
    getattr(model, f"res{i}_0-weight").assign(
        reader.get_tensor(f"res{i}_0/weight")
    )
    getattr(model, f"res{i}_0-bias").assign(
        reader.get_tensor(f"res{i}_0/bias")
    )
    getattr(model, f"res{i}_1-weight").assign(
        reader.get_tensor(f"res{i}_1/weight")
    )
    getattr(model, f"res{i}_1-bias").assign(
        reader.get_tensor(f"res{i}_1/bias")
    )

#
# value
#
model.vfc_weight0.assign(reader.get_tensor("vfc/weight0"))
model.vfc_bias0.assign(reader.get_tensor("vfc/bias0"))

model.vfc_weight1.assign(reader.get_tensor("vfc/weight1"))
model.vfc_bias1.assign(reader.get_tensor("vfc/bias1"))

model.vfc_weight2.assign(reader.get_tensor("vfc/weight2"))
model.vfc_bias2.assign(reader.get_tensor("vfc/bias2"))

model.save("v2model30k.keras")

print("saved v2model30k.keras")
