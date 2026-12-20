FROM de-spark:3.5.3-delta3.2.1

USER root

WORKDIR /ml

# Dépendances supplémentaires requises par Spark MLlib (numpy) et l'analyse DS
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    pandas==2.2.3

# Préparation des répertoires de cache Ivy et sorties ML
RUN mkdir -p /tmp/.ivy2 /ml/lakehouse/ml /ml/artifacts/models /ml/artifacts/reports \
    && chmod -R 777 /tmp/.ivy2 /ml/lakehouse /ml/artifacts

ENV PYTHONPATH=/ml
ENV PYSPARK_PYTHON=python3
ENV PYSPARK_DRIVER_PYTHON=python3

