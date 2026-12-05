"""Explicit modern TensorFlow implementation inspired by the archived architecture.

Not numerically identical to the historical implementation: standard log-variance
sampling and per-sample BCE plus summed KL are used deliberately.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(shape, latent_dim=3):
    inputs = keras.Input(shape=shape)
    x = inputs
    for stride in (1, 2, 1):
        x = layers.Conv2D(64, 2, strides=stride, padding='same', activation='relu')(x)
    conv_shape = tuple(x.shape[1:])
    x = layers.Dense(16, activation='relu')(layers.Flatten()(x))
    mean = layers.Dense(latent_dim, name='z_mean')(x)
    logvar = layers.Dense(latent_dim, name='z_log_var')(x)
    encoder = keras.Model(inputs, [mean, logvar], name='encoder')
    z = keras.Input(shape=(latent_dim,))
    x = layers.Dense(16, activation='relu')(z)
    import math
    x = layers.Dense(math.prod(conv_shape), activation='relu')(x)
    x = layers.Reshape(conv_shape)(x)
    for stride in (1, 2):
        x = layers.Conv2DTranspose(64, 2, strides=stride, padding='same', activation='relu')(x)
    output = layers.Conv2DTranspose(1, 2, padding='same', activation='sigmoid')(x)
    decoder = keras.Model(z, output, name='decoder')
    return VAE(encoder, decoder)


class VAE(keras.Model):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder
        self.loss_tracker = keras.metrics.Mean(name='loss')
        self.rec_tracker = keras.metrics.Mean(name='reconstruction_loss')
        self.kl_tracker = keras.metrics.Mean(name='kl_loss')

    @property
    def metrics(self):
        return [self.loss_tracker, self.rec_tracker, self.kl_tracker]

    def call(self, x, training=False):
        mean, logvar = self.encoder(x, training=training)
        z = mean + tf.exp(.5 * logvar) * tf.random.normal(tf.shape(mean)) if training else mean
        return self.decoder(z, training=training)

    def components(self, x, training):
        mean, logvar = self.encoder(x, training=training)
        z = mean + tf.exp(.5 * logvar) * tf.random.normal(tf.shape(mean))
        y = self.decoder(z, training=training)
        rec = tf.reduce_mean(tf.reduce_sum(keras.losses.binary_crossentropy(x, y), axis=(1, 2)))
        kl = tf.reduce_mean(-.5 * tf.reduce_sum(1 + logvar - tf.square(mean) - tf.exp(logvar), axis=1))
        return rec, kl

    def step(self, data, training):
        x = keras.utils.unpack_x_y_sample_weight(data)[0]
        if training:
            with tf.GradientTape() as tape:
                rec, kl = self.components(x, True)
                loss = rec + kl
            self.optimizer.apply_gradients(zip(tape.gradient(loss, self.trainable_weights), self.trainable_weights))
        else:
            rec, kl = self.components(x, False)
            loss = rec + kl
        for metric, value in zip(self.metrics, (loss, rec, kl)):
            metric.update_state(value, sample_weight=tf.cast(tf.shape(x)[0], tf.float32))
        return {m.name: m.result() for m in self.metrics}

    def train_step(self, data):
        return self.step(data, True)

    def test_step(self, data):
        return self.step(data, False)
