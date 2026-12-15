FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ make python3 python3-numpy python3-h5py ca-certificates && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY include ./include
COPY src ./src
COPY Makefile pyproject.toml paley_core.py spherical_index.py ./
COPY integrations/sisap/run_sisap.py ./run_sisap.py

# Strictly pure C++17 CPU build (0 GPU, 8 vCPU / 24 GB RAM SISAP container profile)
RUN make clean && make

ENTRYPOINT ["python3", "/app/run_sisap.py"]
