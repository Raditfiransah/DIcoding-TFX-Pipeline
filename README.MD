# Submission 1: Job Salary Prediction Pipeline
Nama: Radit Firansah

Username dicoding: raditfiransah

## Deskripsi
- **Dataset**: **Job Salary Prediction Dataset**  
  Dataset publik yang diambil dari Kaggle: [Job Salary Prediction Dataset](https://www.kaggle.com/datasets/nalisha/job-salary-prediction-dataset). Dataset ini berisi sekitar 250.000 data rekam jejak pekerjaan dengan berbagai atribut seperti jabatan (`job_title`), tingkat pendidikan (`education_level`), lokasi (`location`), ukuran perusahaan (`company_size`), pengalaman dalam tahun (`experience_years`), jumlah keahlian (`skills_count`), jumlah sertifikasi (`certifications`), dan status kerja jarak jauh (`remote_work`).

- **Masalah**:  
  Adanya kebingungan dan ketidakpastian yang signifikan dalam menentukan standar gaji yang adil pada bidang IT. Tanpa adanya sistem penentuan remunerasi yang terstandardisasi, baik pencari kerja maupun rekruter sering kali menghadapi ketimpangan gaji. Ketidakpastian ini diperparah oleh variasi faktor penting seperti perbedaan geografis (lokasi), skala bisnis perusahaan, tingkat pendidikan formal, serta pengalaman kerja yang tidak diukur secara objektif. Masalah ini menyebabkan kesulitan dalam membuat keputusan penawaran gaji yang kompetitif dan merata.

  Oleh karena itu, model ini berpotensi untuk dikembangkan lebih lanjut dengan fokus pada satu negara tertentu, kemudian diperdalam hingga ke tingkat wilayah yang lebih kecil seperti provinsi, kota, atau kawasan industri. Pendekatan ini diharapkan mampu menghasilkan prediksi gaji yang lebih detail, akurat, dan kontekstual, sehingga dapat mencerminkan perbedaan standar gaji di setiap wilayah secara lebih realistis.

- **Solusi machine learning**:  
  Membangun sistem prediksi berbasis **Machine Learning (Regression)** menggunakan framework **TFX (TensorFlow Extended)** secara end-to-end. Solusi ini memproses input dari berbagai faktor pekerjaan untuk menghasilkan estimasi nilai gaji tahunan (annual salary) dalam USD yang adil dan akurat. Pipeline MLOps yang dibangun mencakup validasi data otomatis (`CsvExampleGen`, `StatisticsGen`, `SchemaGen`, `ExampleValidator`), preprocessing data yang konsisten (`Transform`), pelatihan model (`Trainer`), pencarian hiperparameter (`Tuner`), evaluasi ketat (`Evaluator`), serta otomatisasi perilisan model (`Pusher`) untuk didistribusikan ke environment produksi via **TensorFlow Serving** di Docker.

- **Metode pengolahan**:  
  Data diproses dan ditransformasikan menggunakan modul `Transform` (tft) untuk memastikan konsistensi antara data pelatihan dan data inference:
  1. **Data Cleaning**: Menghapus kolom `industry` berdasarkan hasil exploratory data analysis (EDA) karena memiliki korelasi yang sangat rendah (noise) terhadap target gaji.
  2. **Numeric Scaling**: Fitur numerik (`experience_years`, `skills_count`, `certifications`) dinormalisasi menggunakan teknik Z-score normalization (`tft.scale_to_z_score`) untuk menyelaraskan skala nilai.
  3. **Categorical Encoding**: Fitur kategorikal (`job_title`, `location`, `education_level`, `company_size`, `remote_work`) ditransformasikan menjadi index numerik (integer vocabulary index) menggunakan `tft.compute_and_apply_vocabulary`.
  4. **Target Normalization**: Label target (`salary`) ditransformasikan menggunakan Z-score normalization agar distribusi data target lebih stabil selama proses pelatihan model, kemudian di-denormalisasi kembali saat inference.

- **Arsitektur model**:  
  Model prediksi dibangun menggunakan framework **Keras Functional API** dengan arsitektur **Deep Neural Network (DNN)** yang terdiri dari komponen berikut:
  - **Input Layer**: Mendefinisikan `tf.keras.layers.Input` yang terpisah untuk setiap fitur numerik dan kategorikal berdasarkan skema data.
  - **Embedding Layer**: Setiap fitur kategorikal dipetakan ke dalam representasi vektor padat (dense vector) berdimensi 4 menggunakan `tf.keras.layers.Embedding` untuk menangkap hubungan semantik antar nilai kategori.
  - **Concatenation Layer**: Menggabungkan hasil perataan (flattening) dari seluruh embedding layer dan fitur numerik menjadi satu vektor fitur utama.
  - **Hidden Layers**: Terdiri dari 3 Dense hidden layers yang disusun secara sekuensial dengan masing-masing unit sebanyak **128**, **64**, dan **32** neuron. Ketiga layer ini menggunakan fungsi aktivasi **ReLU** untuk menangkap pola non-linear.
  - **Output Layer**: Satu unit neuron tunggal pada output layer dengan fungsi aktivasi **Linear** untuk memprediksi nilai kontinu target gaji tahunan (continuous output regression).

- **Metrik evaluasi**:  
  Model dievaluasi menggunakan dua metrik performa utama:
  - **Mean Absolute Error (MAE)**: Merupakan metrik evaluasi utama untuk mengukur besaran rata-rata absolut dari kesalahan prediksi model dalam satuan mata uang (USD). Model divalidasi dengan ambang batas (threshold) MAE absolut yang ketat, yaitu **$22,444.77 USD** (setara dengan 0.60 * Standard Deviation dari data evaluasi).
  - **Mean Squared Error (MSE)**: Digunakan sebagai fungsi loss (loss function) selama proses optimasi model untuk memberikan penalti yang lebih tinggi pada prediksi yang melenceng jauh dari nilai aktual.

- **Performa model**:  
  Berdasarkan proses evaluasi yang dilakukan menggunakan komponen `Evaluator` terhadap dataset evaluasi (eval set), model dinyatakan **LOLOS EVALUASI (BLESSED)** dan layak dideploy ke tahap produksi. Model menghasilkan performa nilai **MAE Aktual sebesar $4,027.64 USD**, yang berarti performa model berada jauh di bawah batas ambang kesalahan (threshold) yang ditentukan sebesar $22,444.77 USD.

- **Opsi Deployment**

  Model di-deploy menggunakan **TensorFlow Serving** yang dikemas dalam Docker image dan di-host di platform **Railway**. Image dibangun dengan multi-stage build untuk memastikan versioning model yang konsisten, kemudian dipublikasikan ke Docker Hub sebagai `raditfiransah/job-salary-model:latest`. Railway secara otomatis menarik image tersebut dan menjalankannya sebagai container produksi yang dapat diakses secara publik.

  Endpoint yang tersedia:
  - **Status model**: `GET /v1/models/salary-model`
  - **Prediksi**: `POST /v1/models/salary-model:predict`
  - **Metrics**: `GET /monitoring/prometheus/metrics`

- **Web App**

  Model serving dapat diakses melalui tautan berikut:

  **[https://job-salary-model-production.up.railway.app](https://job-salary-model-production.up.railway.app)**

  Contoh request prediksi via REST API:

  ```bash
  curl -X POST https://job-salary-model-production.up.railway.app/v1/models/salary-model:predict \
    -H "Content-Type: application/json" \
    -d '{
      "instances": [{
        "job_title": ["Data Scientist"],
        "education_level": ["Master"],
        "location": ["USA"],
        "company_size": ["Large"],
        "remote_work": ["Yes"],
        "experience_years": [5],
        "skills_count": [10],
        "certifications": [2]
      }]
    }'
  ```

- **Monitoring**

  Monitoring model dilakukan menggunakan **Prometheus** dan **Grafana** yang berjalan secara lokal via Docker Compose (`raditfiransah-monitoring/`). Prometheus melakukan scrape metrik langsung dari endpoint native TF Serving di Railway setiap 15 detik.

  Endpoint metrik: `https://job-salary-model-production.up.railway.app/monitoring/prometheus/metrics`

  Metrik utama yang dipantau:

  | Metrik | Query PromQL | Keterangan |
  |--------|-------------|------------|
  | **Total Request** | `:tensorflow:serving:request_count{model_name="salary-model", status="OK"}` | Jumlah total request yang berhasil diproses model |
  | **Request Rate** | `rate(:tensorflow:serving:request_count{model_name="salary-model"}[5m]) * 60` | Tren jumlah request per menit dalam 5 menit terakhir |
  | **Request Latency P95** | `histogram_quantile(0.95, rate(:tensorflow:serving:request_latency_bucket{model_name="salary-model", API="predict", entrypoint="REST"}[5m])) / 1000` | Latency end-to-end REST API pada persentil ke-95 (ms) |
  | **Runtime Latency P95** | `histogram_quantile(0.95, rate(:tensorflow:serving:runtime_latency_bucket{model_name="salary-model", API="Predict", runtime="TF1"}[5m])) / 1000` | Latency murni inference TF runtime pada persentil ke-95 (ms) |
