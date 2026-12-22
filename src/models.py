"""Capsule network layers and model builders (TensorFlow / Keras)."""
import tensorflow as tf
from tensorflow.keras import layers, models


# --------------------------------------------------------------------------
# Capsule building blocks (Sabour, Frosst & Hinton, 2017)
# --------------------------------------------------------------------------
def squash(s, axis=-1, eps=1e-7):
    sq = tf.reduce_sum(tf.square(s), axis=axis, keepdims=True)
    return (sq / (1.0 + sq)) * s / tf.sqrt(sq + eps)


class Squash(layers.Layer):
    def call(self, x):
        return squash(x)

    def compute_output_shape(self, input_shape):
        return input_shape


class CapsuleLayer(layers.Layer):
    """Fully-connected capsule layer with dynamic routing-by-agreement."""

    def __init__(self, num_capsules, dim_capsules, routings=3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.dim_capsules = dim_capsules
        self.routings = routings

    def build(self, input_shape):
        n_in, d_in = int(input_shape[1]), int(input_shape[2])
        self.W = self.add_weight(
            name="W", shape=(n_in, self.num_capsules, d_in, self.dim_capsules),
            initializer="glorot_uniform", trainable=True)
        super().build(input_shape)

    def call(self, x):                       # x: (B, N_in, D_in)
        u_hat = tf.einsum("bid,ijdk->bijk", x, self.W)   # (B, N_in, J, K)
        b = tf.zeros_like(u_hat[..., 0])                 # (B, N_in, J)
        v = None
        for r in range(self.routings):
            c = tf.nn.softmax(b, axis=2)
            s = tf.reduce_sum(c[..., None] * u_hat, axis=1)   # (B, J, K)
            v = squash(s)
            if r < self.routings - 1:
                b = b + tf.reduce_sum(u_hat * v[:, None, :, :], axis=-1)
        return v                                          # (B, J, K)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.num_capsules, self.dim_capsules)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(num_capsules=self.num_capsules,
                   dim_capsules=self.dim_capsules, routings=self.routings)
        return cfg


class Length(layers.Layer):
    """Capsule length = class-presence probability."""

    def call(self, x):
        return tf.sqrt(tf.reduce_sum(tf.square(x), axis=-1) + 1e-9)

    def compute_output_shape(self, input_shape):
        return input_shape[:-1]


def margin_loss(y_true, y_pred, m_plus=0.9, m_minus=0.1, lam=0.5):
    y_true = tf.cast(y_true, y_pred.dtype)
    left = y_true * tf.square(tf.maximum(0.0, m_plus - y_pred))
    right = lam * (1.0 - y_true) * tf.square(tf.maximum(0.0, y_pred - m_minus))
    return tf.reduce_mean(tf.reduce_sum(left + right, axis=-1))


# --------------------------------------------------------------------------
# Tabular models (input: vector of n_features)
# --------------------------------------------------------------------------
def build_tabular_capsnet(n_features, n_classes, primary_dim=8,
                          primary_channels=8, class_dim=16, routings=3):
    inp = layers.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.Conv1D(primary_channels * primary_dim, 3, padding="same")(x)
    x = layers.Reshape((n_features * primary_channels, primary_dim))(x)
    x = Squash()(x)                                       # primary capsules
    x = CapsuleLayer(n_classes, class_dim, routings)(x)   # class capsules
    out = Length()(x)
    return models.Model(inp, out, name="tabular_capsnet")


def build_tabular_cnn(n_features, n_classes):
    inp = layers.Input(shape=(n_features,))
    x = layers.Reshape((n_features, 1))(inp)
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="tabular_cnn")


# --------------------------------------------------------------------------
# Image models (input: 224x224x3, pixel values 0-255)
# --------------------------------------------------------------------------
def build_image_capsnet(n_classes, img_size=224, pretrained=True,
                        primary_dim=8, primary_channels=32, class_dim=16,
                        routings=3):
    """MobileNetV2 (ImageNet weights) feature extractor -> primary capsules
    -> class capsules with dynamic routing."""
    inp = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(inp)   # MobileNetV2 range
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights="imagenet" if pretrained else None,
        input_shape=(img_size, img_size, 3))
    x = base(x, training=False)                           # (7,7,1280)
    x = layers.Conv2D(primary_channels * primary_dim, 3, strides=2,
                      padding="valid")(x)                 # (3,3,256)
    h, w = int(x.shape[1]), int(x.shape[2])
    x = layers.Reshape((h * w * primary_channels, primary_dim))(x)
    x = Squash()(x)
    x = CapsuleLayer(n_classes, class_dim, routings)(x)
    out = Length()(x)
    return models.Model(inp, out, name="image_capsnet"), base


def build_image_cnn(n_classes, img_size=224):
    """Plain CNN trained from scratch (baseline)."""
    inp = layers.Input(shape=(img_size, img_size, 3))
    x = layers.Rescaling(1.0 / 255)(inp)
    for f in (32, 64, 128, 128):
        x = layers.Conv2D(f, 3, activation="relu", padding="same")(x)
        x = layers.MaxPooling2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return models.Model(inp, out, name="image_cnn")
