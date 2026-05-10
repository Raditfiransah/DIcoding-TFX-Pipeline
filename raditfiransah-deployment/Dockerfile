# ============================================================
# raditfiransah/job-salary-model
# ============================================================

# --- Stage 1: Normalisasi versi model ---
FROM busybox:1.36 AS model-normalizer

COPY Models/ /tmp/models/

RUN VERSIONED_DIR=$(ls /tmp/models/ | sort -n | head -1) && \
    echo "Normalizing version: $VERSIONED_DIR -> 1" && \
    cp -r /tmp/models/$VERSIONED_DIR /model_v1

# --- Stage 2: TF Serving image final ---
FROM tensorflow/serving:2.13.0

ENV MODEL_NAME=salary-model
ENV MODEL_BASE_PATH=/models

COPY --from=model-normalizer /model_v1 ${MODEL_BASE_PATH}/${MODEL_NAME}/1/

COPY monitoring_config.txt /etc/tf_serving/monitoring_config.txt

ENV PORT=8501
ENV MONITORING_CONFIG=/etc/tf_serving/monitoring_config.txt

ENTRYPOINT ["/bin/sh", "-c", \
    "/usr/bin/tensorflow_model_server \
    --port=8500 \
    --rest_api_port=${PORT} \
    --model_name=${MODEL_NAME} \
    --model_base_path=${MODEL_BASE_PATH}/${MODEL_NAME} \
    --monitoring_config_file=${MONITORING_CONFIG}"]

EXPOSE ${PORT}