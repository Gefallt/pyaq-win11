# -*- coding: utf-8 -*-  # noqa: UP009

import tensorflow as tf

FILTER_CNT = 96
BLOCK_CNT = 6

w_wdt = 0.007
b_wdt = 0.015

BSIZE = 9
BVCNT = BSIZE * BSIZE
FEATURE_CNT = 7

#class DualNetworkV2(tf.keras.Model):
#
#    def __init__(self):
#        super().__init__()
@tf.keras.utils.register_keras_serializable()
class DualNetworkV2(tf.keras.Model):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.vars_train = []
        #
        # Policy Head
        #
        self.pfc_bias0 = self.add_weight(
            name="pfc-bias0",
            shape=(BSIZE, BSIZE, 2),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=b_wdt
            )
        )
        self.pfc_bias1 = self.add_weight(
            name="pfc-bias1",
            shape=(BVCNT + 1,),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=b_wdt
            )
        )
        self.pfc_weight0 = self.add_weight(
            name="pfc-weight0",
            shape=(1, 1, FILTER_CNT, 2),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=w_wdt
            )
        )
        self.pfc_weight1 = self.add_weight(
            name="pfc-weight1",
            shape=(BVCNT * 2, BVCNT + 1),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=w_wdt
            )
        )
        self.vars_train.extend([
            self.pfc_bias0,
            self.pfc_bias1,
            self.pfc_weight0,
            self.pfc_weight1
        ])
        #
        # Residual Blocks
        #
        for i in range(BLOCK_CNT):
            input_size = FEATURE_CNT if i == 0 else FILTER_CNT
            # block_0
            b0 = self.add_weight(
                name=f"res{i}_0-bias",
                shape=(FILTER_CNT,),
                initializer=tf.keras.initializers.RandomNormal(
                    mean=0.0,
                    stddev=b_wdt
                )
            )
            w0 = self.add_weight(
                name=f"res{i}_0-weight",
                shape=(3, 3, input_size, FILTER_CNT),
                initializer=tf.keras.initializers.RandomNormal(
                    mean=0.0,
                    stddev=w_wdt
                )
            )
            # block_1
            b1 = self.add_weight(
                name=f"res{i}_1-bias",
                shape=(FILTER_CNT,),
                initializer=tf.keras.initializers.RandomNormal(
                    mean=0.0,
                    stddev=b_wdt
                )
            )
            w1 = self.add_weight(
                name=f"res{i}_1-weight",
                shape=(3, 3, FILTER_CNT, FILTER_CNT),
                initializer=tf.keras.initializers.RandomNormal(
                    mean=0.0,
                    stddev=w_wdt
                )
            )
            setattr(self, f"res{i}_0-bias", b0)
            setattr(self, f"res{i}_0-weight", w0)
            setattr(self, f"res{i}_1-bias", b1)
            setattr(self, f"res{i}_1-weight", w1)
            self.vars_train.extend([b0, w0, b1, w1])
        #
        # Value Head
        #
        self.vfc_bias0 = self.add_weight(
            name="vfc-bias0",
            shape=(BSIZE, BSIZE, 1),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=b_wdt
            )
        )
        self.vfc_bias1 = self.add_weight(
            name="vfc-bias1",
            shape=(256,),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=b_wdt
            )
        )
        self.vfc_bias2 = self.add_weight(
            name="vfc-bias2",
            shape=(1,),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=b_wdt
            )
        )
        self.vfc_weight0 = self.add_weight(
            name="vfc-weight0",
            shape=(1, 1, FILTER_CNT, 1),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=w_wdt
            )
        )
        self.vfc_weight1 = self.add_weight(
            name="vfc-weight1",
            shape=(BVCNT, 256),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=w_wdt
            )
        )
        self.vfc_weight2 = self.add_weight(
            name="vfc-weight2",
            shape=(256, 1),
            initializer=tf.keras.initializers.RandomNormal(
                mean=0.0,
                stddev=w_wdt
            )
        )
        self.vars_train.extend([
            self.vfc_bias0,
            self.vfc_bias1,
            self.vfc_bias2,
            self.vfc_weight0,
            self.vfc_weight1,
            self.vfc_weight2
        ])

    def conv2d(self, x, w):

        return tf.nn.conv2d(
            x,
            w,
            strides=[1, 1, 1, 1],
            padding='SAME'
        )

    def res_block(
        self,
        x,
        input_size,
        middle_size,
        output_size,
        b0,
        w0,
        b1,
        w1,
        dr_block=1.0
    ):
        # AsItIs >>> 
        conv0 = tf.nn.relu(
            self.conv2d(x, w0) + b0
        )

        conv1 = self.conv2d(
            conv0,
            w1
        ) + b1
        # <<<
        #
        # TF1:
        # tf.nn.dropout(x, keep_prob)
        #
        # TF2:
        # tf.nn.dropout(x, rate)
        #
        if dr_block < 1.0:
            conv1 = tf.nn.dropout(
                conv1,
                rate=1.0 - dr_block
            )
        if input_size == output_size:
            x_add = x
        elif input_size < output_size:
            x_add = tf.pad(
                x,
                [[0, 0],
                 [0, 0],
                 [0, 0],
                 [0, output_size - input_size]]
            )
        else:
            x_add = tf.slice(
                x,
                [0, 0, 0, 0],
                [-1, BSIZE, BSIZE, output_size]
            )
        return tf.nn.relu(
            tf.add(conv1, x_add)
        )

    def call(
        self,
        x,
        temp=1.0,
        dr=1.0,
        training=False
    ):
        hi = []
        prev_h = tf.reshape(
            x,
            [-1, BSIZE, BSIZE, FEATURE_CNT]
        )
        #
        # Residual Blocks
        #
        for i in range(BLOCK_CNT):
            input_size = (
                FEATURE_CNT
                if i == 0
                else FILTER_CNT
            )
            dr_block = (
                1 - (1 - dr) / BLOCK_CNT * i
            )
            h = self.res_block(
                prev_h,
                input_size,
                FILTER_CNT,
                FILTER_CNT,
                getattr(self, f"res{i}_0-bias"),
                getattr(self, f"res{i}_0-weight"),
                getattr(self, f"res{i}_1-bias"),
                getattr(self, f"res{i}_1-weight"),
                dr_block
            )
            hi.append(h)
            prev_h = h
        #
        # Policy Head (AsItIs)
        #
        conv_pfc0 = tf.reshape(
            self.conv2d(
                hi[BLOCK_CNT - 1],
                self.pfc_weight0
            ) + self.pfc_bias0,
            [-1, BVCNT * 2]
        )
        conv_pfc1 = (
            tf.matmul(
                conv_pfc0,
                self.pfc_weight1
            )
            + self.pfc_bias1
        )
        policy = tf.nn.softmax(
            conv_pfc1 / temp,
            name="policy"
        )
        #
        # Value Head
        #
        conv_vfc0 = tf.reshape(
            self.conv2d(
                hi[BLOCK_CNT - 1],
                self.vfc_weight0
            ) + self.vfc_bias0,
            [-1, BVCNT]
        )
        conv_vfc1 = (
            tf.matmul(
                conv_vfc0,
                self.vfc_weight1
            )
            + self.vfc_bias1
        )
        relu_vfc1 = tf.nn.relu(
            conv_vfc1
        )
        conv_vfc2 = (
            tf.matmul(
                relu_vfc1,
                self.vfc_weight2
            )
            + self.vfc_bias2
        )
        value = tf.nn.tanh(
            tf.reshape(
                conv_vfc2,
                [-1]
            ),
            name="value"
        )
        return policy, value

    def save_vars(
        self,
        path="model.weights.h5"
    ):
        self.save_weights(path)

    def load_vars(
        self,
        path="model.weights.h5"
    ):
        self.load_weights(path)
    # >>>    
    def get_config(self):

        config = super().get_config()

        return config

    @classmethod
    def from_config(
        cls,
        config
    ):
        return cls(**config)
    # <<<