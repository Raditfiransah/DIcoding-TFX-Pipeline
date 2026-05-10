"""
tuner.py
========
Modul hyperparameter optimization untuk komponen TFX Tuner.

Menggunakan algoritma Hyperband dari Keras Tuner untuk mencari
kombinasi hyperparameter terbaik sebelum pelatihan model final.

Hyperparameter yang dioptimasi:
    - units         : Ukuran hidden layer pertama {64, 128, 192, 256}
    - learning_rate : Learning rate Adam optimizer {1e-2, 1e-3, 1e-4}

Arsitektur model dalam tuner mengikuti pola proporsional:
    Dense(units) → Dense(units/2) → Dense(units/4) → Dense(1)
"""

import glob

import keras_tuner as kt
import tensorflow as tf
import tensorflow_transform as tft
from tfx.components.trainer.executor import TrainerFnArgs
from tfx.components.tuner.component import TunerFnResult

# ---------------------------------------------------------------------------
# Konstanta fitur
# ---------------------------------------------------------------------------
LABEL_KEY = "salary"

NUMERIC_FEATURES = [
    "experience_years",
    "skills_count",
    "certifications",
]

CATEGORICAL_VOCAB_SIZES = {
    "job_title": 13,
    "education_level": 6,
    "company_size": 6,
    "location": 11,
    "remote_work": 4,
}

EMBEDDING_DIM = 4

# Konfigurasi Hyperband
HYPERBAND_MAX_EPOCHS = 10
HYPERBAND_FACTOR = 3
MAX_TRIALS = 5


# ---------------------------------------------------------------------------
# Fungsi utilitas
# ---------------------------------------------------------------------------
def filter_tfrecord_files(file_patterns) -> list[str]:
    """
    Menyaring daftar file pattern dan mengembalikan hanya file TFRecord.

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


def build_dataset(file_patterns, feature_spec: dict, batch_size: int = 64):
    """
    Membangun tf.data.Dataset dari file TFRecord GZIP.

    Args:
        file_patterns: Path atau list path file TFRecord.
        feature_spec: Spesifikasi fitur untuk parsing.
        batch_size: Ukuran batch (default: 64).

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
# Pembangun model dengan hyperparameter
# ---------------------------------------------------------------------------
def build_tunable_model(hp: kt.HyperParameters, feature_spec: dict) -> tf.keras.Model:
    """
    Membangun model Keras dengan hyperparameter yang dapat di-tune.

    Ukuran hidden layer disusun secara proporsional:
        Dense(units) → Dense(units/2) → Dense(units/4)

    Args:
        hp: Objek HyperParameters dari Keras Tuner.
        feature_spec: Dictionary spesifikasi fitur (tanpa label).

    Returns:
        Model Keras yang telah dikompilasi.
    """
    units = hp.Int("units", min_value=64, max_value=256, step=64)
    learning_rate = hp.Choice("learning_rate", values=[1e-2, 1e-3, 1e-4])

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

    # Hidden layers proporsional berdasarkan nilai `units`
    hidden = tf.keras.layers.Dense(units, activation="relu")(combined)
    hidden = tf.keras.layers.Dense(units // 2, activation="relu")(hidden)
    hidden = tf.keras.layers.Dense(units // 4, activation="relu")(hidden)

    output = tf.keras.layers.Dense(1, activation="linear")(hidden)

    model = tf.keras.Model(inputs=input_layers, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


# ---------------------------------------------------------------------------
# Fungsi tuning utama
# ---------------------------------------------------------------------------
def tuner_fn(fn_args: TrainerFnArgs) -> TunerFnResult:
    """
    Fungsi tuning utama yang dipanggil oleh komponen TFX Tuner.

    Alur:
        1. Memuat transform output dan feature spec.
        2. Membangun dataset train dan eval.
        3. Menginisialisasi Hyperband tuner.
        4. Menjalankan pencarian hyperparameter.
        5. Mengembalikan tuner dengan best_hyperparameters.

    Args:
        fn_args: Argumen yang disediakan oleh TFX Tuner, termasuk
                 path file, jumlah steps, dan working directory.

    Returns:
        TunerFnResult berisi tuner dan fit_kwargs untuk Trainer.
    """
    tf_transform_output = tft.TFTransformOutput(fn_args.transform_graph_path)
    feature_spec = tf_transform_output.transformed_feature_spec().copy()
    label_spec = feature_spec.pop(LABEL_KEY)

    read_spec = {**feature_spec, LABEL_KEY: label_spec}

    train_dataset = build_dataset(fn_args.train_files, read_spec)
    eval_dataset = build_dataset(fn_args.eval_files, read_spec)

    tuner = kt.Hyperband(
        hypermodel=lambda hp: build_tunable_model(hp, feature_spec),
        objective=kt.Objective("val_mae", direction="min"),
        max_epochs=HYPERBAND_MAX_EPOCHS,
        factor=HYPERBAND_FACTOR,
        directory=fn_args.working_dir,
        project_name="salary_hyperband",
        overwrite=True,
    )
    tuner.oracle.max_trials = MAX_TRIALS

    tuner.search(
        train_dataset,
        validation_data=eval_dataset,
        steps_per_epoch=fn_args.train_steps,
        validation_steps=fn_args.eval_steps,
    )

    tuner.results_summary(num_trials=MAX_TRIALS)

    return TunerFnResult(
        tuner=tuner,
        fit_kwargs={
            "steps_per_epoch": fn_args.train_steps,
            "validation_steps": fn_args.eval_steps,
        },
    )
