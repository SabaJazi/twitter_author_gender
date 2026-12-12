import tensorflow as tf
import tensorflow_hub as hub
import tensorflow_text as text  # noqa: F401 (registers TF-Text ops for BERT)
from tensorflow.keras import layers


def build_bert_classifier(
    preprocess_url: str = "https://tfhub.dev/tensorflow/bert_en_uncased_preprocess/3",
    encoder_url: str = "https://tfhub.dev/tensorflow/bert_en_uncased_L-12_H-768_A-12/4",
    dropout_rate: float = 0.1,
) -> tf.keras.Model:
    """Build end-to-end TF-Hub BERT binary gender classification model."""
    text_input = tf.keras.layers.Input(shape=(), dtype=tf.string, name="text")
    preprocessor = hub.KerasLayer(preprocess_url, name="bert_preprocess")
    encoder = hub.KerasLayer(encoder_url, trainable=False, name="bert_encoder")

    encoder_outputs = encoder(preprocessor(text_input))
    pooled = layers.Dropout(dropout_rate, name="dropout")(encoder_outputs["pooled_output"])
    output = layers.Dense(1, activation="sigmoid", name="output")(pooled)

    model = tf.keras.Model(inputs=[text_input], outputs=[output], name="bert_gender_classifier")
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


class MultiKernelTextCNN(tf.keras.Model):
    """Parallel 1D CNN classifier operating on WordPiece token sequences."""

    def __init__(
        self,
        vocabulary_size: int,
        embedding_dim: int = 200,
        cnn_filters: int = 100,
        dense_units: int = 256,
        dropout_rate: float = 0.2,
    ):
        super().__init__(name="multi_kernel_text_cnn")
        self.embedding = layers.Embedding(vocabulary_size, embedding_dim)
        self.conv2 = layers.Conv1D(cnn_filters, kernel_size=2, padding="valid", activation="relu")
        self.conv3 = layers.Conv1D(cnn_filters, kernel_size=3, padding="valid", activation="relu")
        self.conv4 = layers.Conv1D(cnn_filters, kernel_size=4, padding="valid", activation="relu")
        self.pool = layers.GlobalMaxPool1D()
        self.dense = layers.Dense(dense_units, activation="relu")
        self.dropout = layers.Dropout(dropout_rate)
        self.classifier = layers.Dense(1, activation="sigmoid")

    def call(self, inputs, training=False):
        x = self.embedding(inputs)
        c2 = self.pool(self.conv2(x))
        c3 = self.pool(self.conv3(x))
        c4 = self.pool(self.conv4(x))
        merged = tf.concat([c2, c3, c4], axis=-1)
        x = self.dropout(self.dense(merged), training=training)
        return self.classifier(x)