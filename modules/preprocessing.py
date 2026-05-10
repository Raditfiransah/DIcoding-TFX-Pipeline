"""
preprocessing.py
================
Modul transformasi fitur untuk komponen TFX Transform.

Fungsi `preprocessing_fn` dieksekusi oleh Apache Beam dan menghasilkan
`transform_graph` yang menjamin konsistensi preprocessing antara fase
pelatihan dan serving (mencegah training-serving skew).

Transformasi yang diterapkan:
    - Fitur numerik  : Z-score normalization (mean=0, std=1)
    - Fitur kategori : Vocabulary encoding ke integer index
    - Label salary   : Z-score normalization (didenormalisasi saat serving)
"""

import tensorflow as tf
import tensorflow_transform as tft

# ---------------------------------------------------------------------------
# Konstanta fitur
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "experience_years",
    "skills_count",
    "certifications",
]

CATEGORICAL_FEATURES = [
    "job_title",
    "education_level",
    "company_size",
    "location",
    "remote_work",
]

LABEL_KEY = "salary"


# ---------------------------------------------------------------------------
# Fungsi utilitas
# ---------------------------------------------------------------------------
def transformed_name(key: str) -> str:
    """Mengembalikan nama fitur setelah transformasi (spasi diganti underscore)."""
    return key.replace(" ", "_")


# ---------------------------------------------------------------------------
# Fungsi preprocessing utama
# ---------------------------------------------------------------------------
def preprocessing_fn(inputs: dict) -> dict:
    """
    Fungsi transformasi fitur yang dieksekusi oleh komponen TFX Transform.

    Args:
        inputs: Dictionary berisi tensor fitur mentah dari dataset.

    Returns:
        Dictionary berisi tensor fitur yang telah ditransformasi,
        siap dikonsumsi oleh model.
    """
    outputs = {}

    # Normalisasi fitur numerik dengan z-score
    for feature_key in NUMERIC_FEATURES:
        out_key = transformed_name(feature_key)
        outputs[out_key] = tft.scale_to_z_score(
            tf.cast(inputs[feature_key], tf.float32)
        )

    # Encoding fitur kategorikal ke integer vocabulary index
    for feature_key in CATEGORICAL_FEATURES:
        out_key = transformed_name(feature_key)
        outputs[out_key] = tft.compute_and_apply_vocabulary(
            inputs[feature_key],
            vocab_filename=out_key,
            num_oov_buckets=1,
        )

    # Normalisasi label salary dengan z-score
    outputs[LABEL_KEY] = tft.scale_to_z_score(
        tf.cast(inputs[LABEL_KEY], tf.float32)
    )

    return outputs
