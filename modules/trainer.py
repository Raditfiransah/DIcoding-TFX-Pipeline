"""
trainer.py
==========
Modul pelatihan model untuk komponen TFX Trainer.

Mendefinisikan arsitektur Deep Neural Network (DNN) multi-input yang
menangani campuran fitur numerik dan kategorikal, serta prosedur
pelatihannya melalui fungsi `run_fn`.

Arsitektur model:
    - Input numerik  : 3 fitur, di-flatten dan di-concatenate
    - Input kategori : 5 fitur, masing-masing melalui Embedding(dim=4)
    - Hidden layers  : Dense(128) → Dense(64) → Dense(32), aktivasi ReLU
    - Output layer   : Dense(1), aktivasi linear (regresi kontinu)

Serving signature:
    Menerima serialized tf.Example, mengembalikan prediksi salary
    yang telah didenormalisasi ke satuan USD.
"""

import glob

import tensorflow as tf
import tensorflow_transform as tft
from tfx.components.trainer.executor import TrainerFnArgs

# ---------------------------------------------------------------------------
# Konstanta fitur
# ---------------------------------------------------------------------------
LABEL_KEY = "salary"

NUMERIC_FEATURES = [
    "experience_years",
    "skills_count",
    "certifications",
]

# Kardinalitas vocabulary per fitur kategorikal (+ 1 OOV bucket)
CATEGORICAL_VOCAB_SIZES = {
    "job_title": 13,
    "education_level": 6,
    "company_size": 6,
    "location": 11,
    "remote_work": 4,
}

EMBEDDING_DIM = 4


# ---------------------------------------------------------------------------
# Fungsi utilitas
# ---------------------------------------------------------------------------
def filter_tfrecord_files(file_patterns) -> list[str]:
    """
    Menyaring daftar file pattern dan mengembalikan hanya file TFRecord.

    File non-TFRecord (JSON, PB, TXT, dll.) dieksklusi untuk menghindari
    error saat pembacaan dataset.

    Args:
        file_patterns: String path atau list of string path (mendukung glob).

    Returns:
        List path file TFRecord yang valid.
    """
    if isinstance(file_patterns, (list, tuple)):
        all_files = []
        for pattern in file_patterns:
            all_files.extend(glob.glob(pattern))
    else:
        all_files = glob.glob(file_patterns)

    non_tfrecord_extensions = (".json", ".pb", ".txt", ".index", ".metadata", ".pbtxt")
    return [f for f in all_files if not f.endswith(non_tfrecord_extensions)]


def build_dataset(file_patterns, feature_spec: dict, batch_size: int):
    """
    Membangun tf.data.Dataset dari file TFRecord GZIP.

    Args:
        file_patterns: Path atau list path file TFRecord.
        feature_spec: Spesifikasi fitur untuk parsing.
        batch_size: Ukuran batch.

    Returns:
        tf.data.Dataset yang telah di-batch dan di-prefetch.
    """
    tfrecord_files = filter_tfrecord_files(file_patterns)
    return tf.data.experimental.make_batched_features_dataset(
        tfrecord_files,
        batch_size=batch_size,
        features=feature_spec,
        reader=lambda files: tf.data.TFRecordDataset(files, compression_type="GZIP"),
        label_key=LABEL_KEY,
    ).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------------------
# Arsitektur model
# ---------------------------------------------------------------------------
def build_model(feature_spec: dict) -> tf.keras.Model:
    """
    Membangun model DNN multi-input dengan Keras Functional API.

    Args:
        feature_spec: Dictionary spesifikasi fitur (tanpa label).

    Returns:
        Model Keras yang telah dikompilasi dengan optimizer Adam,
        loss MSE, dan metrik MAE.
    """
    # Definisi input layer per fitur
    input_layers = {
        key: tf.keras.layers.Input(shape=spec.shape, name=key, dtype=spec.dtype)
        for key, spec in feature_spec.items()
    }

    # Cabang fitur numerik
    numeric_parts = [
        tf.keras.layers.Flatten()(input_layers[key])
        for key in NUMERIC_FEATURES
        if key in input_layers
    ]
    numeric_concat = tf.keras.layers.Concatenate()(numeric_parts)

    # Cabang fitur kategorikal dengan embedding
    embedding_parts = []
    for feature_key, vocab_size in CATEGORICAL_VOCAB_SIZES.items():
        if feature_key not in input_layers:
            continue
        flattened = tf.keras.layers.Flatten()(input_layers[feature_key])
        embedded = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=EMBEDDING_DIM,
            name=f"emb_{feature_key}",
        )(flattened)
        embedding_parts.append(tf.keras.layers.Flatten()(embedded))
    categorical_concat = tf.keras.layers.Concatenate()(embedding_parts)

    # Gabungkan semua fitur
    combined = tf.keras.layers.Concatenate()([numeric_concat, categorical_concat])

    # Hidden layers
    hidden = tf.keras.layers.Dense(128, activation="relu")(combined)
    hidden = tf.keras.layers.Dense(64, activation="relu")(hidden)
    hidden = tf.keras.layers.Dense(32, activation="relu")(hidden)

    # Output layer regresi
    output = tf.keras.layers.Dense(1, activation="linear")(hidden)

    model = tf.keras.Model(inputs=input_layers, outputs=output)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


# ---------------------------------------------------------------------------
# Serving signature
# ---------------------------------------------------------------------------
def make_serving_fn(model: tf.keras.Model, tf_transform_output: tft.TFTransformOutput,
                    salary_mean: float, salary_std: float):
    """
    Membuat fungsi serving yang menerima serialized tf.Example dan
    mengembalikan prediksi salary yang telah didenormalisasi ke USD.

    Args:
        model: Model Keras yang telah dilatih.
        tf_transform_output: Output dari komponen Transform.
        salary_mean: Rata-rata salary untuk denormalisasi.
        salary_std: Standar deviasi salary untuk denormalisasi.

    Returns:
        tf.function yang siap digunakan sebagai serving signature.
    """
    salary_mean_const = tf.constant(salary_mean, dtype=tf.float32)
    salary_std_const = tf.constant(salary_std, dtype=tf.float32)

    @tf.function(
        input_signature=[
            tf.TensorSpec(shape=[None], dtype=tf.string, name="examples")
        ]
    )
    def serve_tf_examples_fn(serialized_tf_examples):
        """Menerima serialized tf.Example dan mengembalikan prediksi salary (USD)."""
        raw_feature_spec = tf_transform_output.raw_feature_spec()
        raw_feature_spec.pop(LABEL_KEY, None)

        parsed_features = tf.io.parse_example(serialized_tf_examples, raw_feature_spec)
        transformed_features = model.tft_layer(parsed_features)
        transformed_features.pop(LABEL_KEY, None)

        predictions_normalized = model(transformed_features)
        predictions_usd = predictions_normalized * salary_std_const + salary_mean_const
        return {"outputs": predictions_usd}

    return serve_tf_examples_fn


# ---------------------------------------------------------------------------
# Fungsi pelatihan utama
# ---------------------------------------------------------------------------
def run_fn(fn_args: TrainerFnArgs) -> None:
    """
    Fungsi pelatihan utama yang dipanggil oleh komponen TFX Trainer.

    Alur:
        1. Memuat transform output dan feature spec.
        2. Membangun dataset train dan eval dari TFRecord.
        3. Membangun dan melatih model.
        4. Menyimpan model dengan custom serving signature.

    Args:
        fn_args: Argumen pelatihan yang disediakan oleh TFX Trainer,
                 termasuk path file, jumlah steps, dan custom_config.
    """
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_output)
    feature_spec = tf_transform_output.transformed_feature_spec().copy()
    label_spec = feature_spec.pop(LABEL_KEY)

    # Gabungkan kembali label untuk pembacaan dataset
    read_spec = {**feature_spec, LABEL_KEY: label_spec}

    batch_size = fn_args.custom_config.get("batch_size", 64)
    salary_mean = fn_args.custom_config.get("salary_mean", 145718.0)
    salary_std = fn_args.custom_config.get("salary_std", 37408.0)

    train_dataset = build_dataset(fn_args.train_files, read_spec, batch_size)
    eval_dataset = build_dataset(fn_args.eval_files, read_spec, batch_size)

    model = build_model(feature_spec)
    model.summary()

    model.fit(
        train_dataset,
        epochs=fn_args.custom_config.get("epochs", 10),
        steps_per_epoch=fn_args.train_steps,
        validation_data=eval_dataset,
        validation_steps=fn_args.eval_steps,
        verbose=1,
    )

    # Lampirkan transform layer ke model untuk serving
    model.tft_layer = tf_transform_output.transform_features_layer()

    serving_fn = make_serving_fn(model, tf_transform_output, salary_mean, salary_std)

    model.save(
        fn_args.serving_model_dir,
        save_format="tf",
        signatures={"serving_default": serving_fn},
    )
