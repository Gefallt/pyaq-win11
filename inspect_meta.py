import tensorflow as tf

tf.compat.v1.disable_eager_execution()

meta_path = "model.ckpt.meta"

tf.compat.v1.reset_default_graph()

saver = tf.compat.v1.train.import_meta_graph(
    meta_path,
    clear_devices=True
)

print("===== Variables =====")

for v in tf.compat.v1.global_variables():
    print(v.name, v.shape)
