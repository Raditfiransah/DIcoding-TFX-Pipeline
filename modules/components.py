"""
components.py
=============
Job Salary Prediction — TFX Pipeline dengan Apache Beam Runner.

Nama    : Radit Firansah
Username: raditfiransah

Pipeline ini mengimplementasikan end-to-end MLOps pipeline menggunakan
TensorFlow Extended (TFX) yang dijalankan dengan Apache Beam sebagai
orkestrator, menggantikan InteractiveContext yang hanya cocok untuk
eksperimen di Jupyter Notebook.

Komponen Pipeline:
    1.  CsvExampleGen    — Ingest dan split dataset
    2.  StatisticsGen    — Hitung statistik deskriptif
    3.  SchemaGen        — Inferensi skema data
    4.  ExampleValidator — Deteksi anomali data
    5.  Transform        — Preprocessing & feature engineering
    6.  Tuner            — Hyperparameter optimization
    7.  Trainer          — Pelatihan model neural network
    8.  Resolver         — Resolusi model baseline terbaru
    9.  Evaluator        — Evaluasi & validasi model
    10. Pusher           — Deployment model ke serving directory

Cara menjalankan (dari root workspace):
    python modules/components.py
"""

import os
import logging

import pandas as pd
import tensorflow_model_analysis as tfma

from tfx.components import (
    CsvExampleGen,
    StatisticsGen,
    SchemaGen,
    ExampleValidator,
    Transform,
    Trainer,
    Tuner,
    Evaluator,
    Pusher,
)
from tfx.dsl.components.common.resolver import Resolver
from tfx.dsl.input_resolution.strategies.latest_blessed_model_strategy import (
    LatestBlessedModelStrategy,
)
from tfx.orchestration import metadata, pipeline
from tfx.orchestration.beam.beam_dag_runner import BeamDagRunner
from tfx.proto import example_gen_pb2, pusher_pb2, trainer_pb2
from tfx.types import Channel
from tfx.types.standard_artifacts import Model, ModelBlessing

# ---------------------------------------------------------------------------
# Konfigurasi logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Konstanta path
# ---------------------------------------------------------------------------
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PIPELINE_ROOT = os.path.join(ROOT_DIR, "raditfiransah_pipeline", "pipeline_root")
DATA_ROOT     = os.path.join(ROOT_DIR, "raditfiransah_pipeline", "data")
METADATA_PATH = os.path.join(ROOT_DIR, "raditfiransah_pipeline", "metadata.db")
SERVING_DIR   = os.path.join(ROOT_DIR, "raditfiransah-deployment", "Models")

MODULES_DIR           = os.path.join(ROOT_DIR, "modules")
TRANSFORM_MODULE_FILE = os.path.join(MODULES_DIR, "preprocessing.py")
TRAINER_MODULE_FILE   = os.path.join(MODULES_DIR, "trainer.py")
TUNER_MODULE_FILE     = os.path.join(MODULES_DIR, "tuner.py")

SOURCE_CSV    = os.path.join(ROOT_DIR, "data", "job_salary_prediction_dataset.csv")
PIPELINE_NAME = "raditfiransah_salary_pipeline"


# ---------------------------------------------------------------------------
# Konstanta konfigurasi model
# ---------------------------------------------------------------------------
TRAIN_NUM_STEPS = 10_000
EVAL_NUM_STEPS = 1_000
TUNER_TRAIN_STEPS = 500
TUNER_EVAL_STEPS = 100
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
UNITS = 256
DROPOUT = 0.3
L2_REG = 0.001
EMBEDDING_DIM = 8

# Threshold evaluasi: 60% dari standar deviasi salary
MAE_THRESHOLD_RATIO = 0.60
# Threshold perubahan model: 2% dari standar deviasi salary
MAE_CHANGE_RATIO = 0.02


# ---------------------------------------------------------------------------
# Persiapan data
# ---------------------------------------------------------------------------
def prepare_data() -> tuple[float, float]:
    """
    Memuat dataset mentah, membersihkan kolom yang tidak relevan,
    dan menyimpannya ke direktori data pipeline.

    Kolom `industry` dihapus karena memiliki korelasi sangat rendah
    terhadap target variabel `salary` berdasarkan hasil EDA.

    Returns:
        Tuple (salary_mean, salary_std) dari dataset yang telah dibersihkan.
    """
    os.makedirs(PIPELINE_ROOT, exist_ok=True)
    os.makedirs(DATA_ROOT, exist_ok=True)

    logger.info("Memuat dataset dari: %s", SOURCE_CSV)
    dataframe = pd.read_csv(SOURCE_CSV)

    logger.info("Shape dataset awal: %s", dataframe.shape)
    logger.info("Total missing values: %d", dataframe.isnull().sum().sum())

    # Hapus kolom noise berdasarkan hasil EDA
    dataframe = dataframe.drop(columns=["industry"])
    logger.info("Kolom setelah pembersihan: %s", dataframe.columns.tolist())

    salary_mean = float(dataframe["salary"].mean())
    salary_std = float(dataframe["salary"].std())
    logger.info("Salary — mean: $%.2f | std: $%.2f", salary_mean, salary_std)

    dest_csv = os.path.join(DATA_ROOT, "data.csv")
    dataframe.to_csv(dest_csv, index=False)
    logger.info("Dataset tersimpan di: %s", dest_csv)

    return salary_mean, salary_std


# ---------------------------------------------------------------------------
# Pembuatan komponen pipeline
# ---------------------------------------------------------------------------
def create_example_gen() -> CsvExampleGen:
    """
    Membuat komponen CsvExampleGen dengan split 80% train / 20% eval
    menggunakan hash-based splitting untuk konsistensi deterministik.
    """
    split_config = example_gen_pb2.SplitConfig(
        splits=[
            example_gen_pb2.SplitConfig.Split(name="train", hash_buckets=8),
            example_gen_pb2.SplitConfig.Split(name="eval", hash_buckets=2),
        ]
    )
    output_config = example_gen_pb2.Output(split_config=split_config)
    return CsvExampleGen(input_base=DATA_ROOT, output_config=output_config)


def create_statistics_gen(example_gen: CsvExampleGen) -> StatisticsGen:
    """Membuat komponen StatisticsGen untuk menghitung statistik deskriptif."""
    return StatisticsGen(examples=example_gen.outputs["examples"])


def create_schema_gen(statistics_gen: StatisticsGen) -> SchemaGen:
    """Membuat komponen SchemaGen untuk inferensi skema data otomatis."""
    return SchemaGen(statistics=statistics_gen.outputs["statistics"])


def create_example_validator(
    statistics_gen: StatisticsGen,
    schema_gen: SchemaGen,
) -> ExampleValidator:
    """Membuat komponen ExampleValidator untuk deteksi anomali data."""
    return ExampleValidator(
        statistics=statistics_gen.outputs["statistics"],
        schema=schema_gen.outputs["schema"],
    )


def create_transform(
    example_gen: CsvExampleGen,
    schema_gen: SchemaGen,
) -> Transform:
    """
    Membuat komponen Transform yang mengeksekusi preprocessing_fn
    dari modul preprocessing.py menggunakan Apache Beam.
    """
    return Transform(
        examples=example_gen.outputs["examples"],
        schema=schema_gen.outputs["schema"],
        module_file=TRANSFORM_MODULE_FILE,
    )


def create_tuner(transform: Transform) -> Tuner:
    """
    Membuat komponen Tuner untuk hyperparameter optimization
    menggunakan algoritma Hyperband dengan 5 trial maksimal.
    """
    return Tuner(
        module_file=TUNER_MODULE_FILE,
        examples=transform.outputs["transformed_examples"],
        transform_graph=transform.outputs["transform_graph"],
        train_args=trainer_pb2.TrainArgs(num_steps=TUNER_TRAIN_STEPS),
        eval_args=trainer_pb2.EvalArgs(num_steps=TUNER_EVAL_STEPS),
    )


def create_trainer(
    transform: Transform,
    schema_gen: SchemaGen,
    tuner: Tuner,
    salary_mean: float,
    salary_std: float,
) -> Trainer:
    """
    Membuat komponen Trainer dengan konfigurasi model final.
    Statistik salary diteruskan sebagai custom_config untuk
    keperluan denormalisasi prediksi saat serving.

    Args:
        transform: Komponen Transform yang telah dijalankan.
        schema_gen: Komponen SchemaGen yang telah dijalankan.
        tuner: Komponen Tuner yang telah dijalankan.
        salary_mean: Rata-rata salary dari dataset.
        salary_std: Standar deviasi salary dari dataset.
    """
    return Trainer(
        module_file=TRAINER_MODULE_FILE,
        custom_config={
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "units": UNITS,
            "dropout": DROPOUT,
            "l2_reg": L2_REG,
            "embedding_dim": EMBEDDING_DIM,
            "salary_mean": salary_mean,
            "salary_std": salary_std,
        },
        transformed_examples=transform.outputs["transformed_examples"],
        schema=schema_gen.outputs["schema"],
        transform_graph=transform.outputs["transform_graph"],
        hyperparameters=tuner.outputs["best_hyperparameters"],
        train_args=trainer_pb2.TrainArgs(num_steps=TRAIN_NUM_STEPS),
        eval_args=trainer_pb2.EvalArgs(num_steps=EVAL_NUM_STEPS),
    )


def create_model_resolver() -> Resolver:
    """
    Membuat komponen Resolver untuk mengambil model baseline terbaru
    yang telah mendapatkan status blessed dari siklus pipeline sebelumnya.
    """
    return Resolver(
        strategy_class=LatestBlessedModelStrategy,
        model=Channel(type=Model),
        model_blessing=Channel(type=ModelBlessing),
    ).with_id("latest_blessed_model_resolver")


def build_mae_threshold(salary_std: float) -> tfma.MetricThreshold:
    """
    Membangun threshold MAE untuk evaluasi model.

    Threshold dihitung secara dinamis:
    - Upper bound  : 60% dari standar deviasi salary
    - Change bound : 2%  dari standar deviasi salary

    Args:
        salary_std: Standar deviasi salary dari dataset.

    Returns:
        tfma.MetricThreshold yang siap digunakan oleh Evaluator.
    """
    mae_upper_bound = MAE_THRESHOLD_RATIO * salary_std
    mae_change_bound = MAE_CHANGE_RATIO * salary_std

    logger.info("MAE upper bound  : $%.2f", mae_upper_bound)
    logger.info("MAE change bound : $%.2f", mae_change_bound)

    return tfma.MetricThreshold(
        value_threshold=tfma.GenericValueThreshold(
            upper_bound={"value": mae_upper_bound}
        ),
        change_threshold=tfma.GenericChangeThreshold(
            direction=tfma.MetricDirection.LOWER_IS_BETTER,
            absolute={"value": mae_change_bound},
        ),
    )


def build_eval_config(mae_threshold: tfma.MetricThreshold) -> tfma.EvalConfig:
    """
    Membangun konfigurasi evaluasi TFMA dengan slicing per segmen data.

    Model dievaluasi secara keseluruhan dan per segmen:
    job_title, location, education_level, company_size.

    Args:
        mae_threshold: Threshold MAE yang telah dikonfigurasi.

    Returns:
        tfma.EvalConfig yang siap digunakan oleh Evaluator.
    """
    return tfma.EvalConfig(
        model_specs=[
            tfma.ModelSpec(
                label_key="salary",
                prediction_key="outputs",
                signature_name="serving_default",
            )
        ],
        slicing_specs=[
            tfma.SlicingSpec(),
            tfma.SlicingSpec(feature_keys=["job_title"]),
            tfma.SlicingSpec(feature_keys=["location"]),
            tfma.SlicingSpec(feature_keys=["education_level"]),
            tfma.SlicingSpec(feature_keys=["company_size"]),
        ],
        metrics_specs=[
            tfma.MetricsSpec(
                metrics=[
                    tfma.MetricConfig(
                        class_name="MeanAbsoluteError",
                        threshold=mae_threshold,
                    ),
                    tfma.MetricConfig(class_name="MeanSquaredError"),
                    tfma.MetricConfig(class_name="ExampleCount"),
                ]
            )
        ],
    )


def create_evaluator(
    example_gen: CsvExampleGen,
    trainer: Trainer,
    model_resolver: Resolver,
    eval_config: tfma.EvalConfig,
) -> Evaluator:
    """
    Membuat komponen Evaluator.

    Selalu menyertakan baseline_model dari Resolver. Pada eksekusi
    pertama pipeline, Resolver mengembalikan channel kosong sehingga
    TFX secara otomatis berjalan dalam mode first-run (hanya validasi
    nilai absolut MAE).

    Args:
        example_gen: Komponen CsvExampleGen.
        trainer: Komponen Trainer yang telah dijalankan.
        model_resolver: Komponen Resolver untuk baseline model.
        eval_config: Konfigurasi evaluasi TFMA.
    """
    return Evaluator(
        examples=example_gen.outputs["examples"],
        model=trainer.outputs["model"],
        baseline_model=model_resolver.outputs["model"],
        eval_config=eval_config,
    )


def create_pusher(trainer: Trainer, evaluator: Evaluator) -> Pusher:
    """
    Membuat komponen Pusher untuk men-deploy model ke serving directory.
    Model hanya di-push apabila mendapatkan status BLESSED dari Evaluator.

    Args:
        trainer: Komponen Trainer yang telah dijalankan.
        evaluator: Komponen Evaluator yang telah dijalankan.
    """
    push_destination = pusher_pb2.PushDestination(
        filesystem=pusher_pb2.PushDestination.Filesystem(
            base_directory=SERVING_DIR
        )
    )
    return Pusher(
        model=trainer.outputs["model"],
        model_blessing=evaluator.outputs["blessing"],
        push_destination=push_destination,
    )


# ---------------------------------------------------------------------------
# Perakitan pipeline
# ---------------------------------------------------------------------------
def build_pipeline(salary_mean: float, salary_std: float) -> pipeline.Pipeline:
    """
    Merakit seluruh komponen TFX menjadi satu pipeline yang kohesif.

    Args:
        salary_mean: Rata-rata salary untuk konfigurasi Trainer.
        salary_std: Standar deviasi salary untuk konfigurasi threshold evaluasi.

    Returns:
        Objek tfx.orchestration.pipeline.Pipeline yang siap dijalankan.
    """
    # Inisialisasi semua komponen
    example_gen = create_example_gen()
    statistics_gen = create_statistics_gen(example_gen)
    schema_gen = create_schema_gen(statistics_gen)
    example_validator = create_example_validator(statistics_gen, schema_gen)
    transform = create_transform(example_gen, schema_gen)
    tuner = create_tuner(transform)
    trainer = create_trainer(transform, schema_gen, tuner, salary_mean, salary_std)
    model_resolver = create_model_resolver()
    mae_threshold = build_mae_threshold(salary_std)
    eval_config = build_eval_config(mae_threshold)
    evaluator = create_evaluator(example_gen, trainer, model_resolver, eval_config)
    pusher = create_pusher(trainer, evaluator)

    components = [
        example_gen,
        statistics_gen,
        schema_gen,
        example_validator,
        transform,
        tuner,
        trainer,
        model_resolver,
        evaluator,
        pusher,
    ]

    return pipeline.Pipeline(
        pipeline_name=PIPELINE_NAME,
        pipeline_root=PIPELINE_ROOT,
        components=components,
        metadata_connection_config=metadata.sqlite_metadata_connection_config(
            METADATA_PATH
        ),
        enable_cache=True,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    """Titik masuk utama: mempersiapkan data, merakit, dan menjalankan pipeline."""
    logger.info("=" * 60)
    logger.info("Memulai pipeline: %s", PIPELINE_NAME)
    logger.info("=" * 60)

    salary_mean, salary_std = prepare_data()

    tfx_pipeline = build_pipeline(salary_mean, salary_std)

    logger.info("Menjalankan pipeline dengan Apache Beam runner...")
    BeamDagRunner().run(tfx_pipeline)

    logger.info("=" * 60)
    logger.info("Pipeline selesai.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
