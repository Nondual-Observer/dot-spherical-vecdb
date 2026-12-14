FROM ann-benchmarks

RUN apt-get update && apt-get install -y --no-install-recommends \
    git g++ make python3-psutil ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch v2.2.1 https://github.com/Nondual-Observer/dot-spherical-vecdb.git /home/app/dot-spherical-vecdb && \
    cd /home/app/dot-spherical-vecdb && \
    make clean && make && \
    cp /home/app/dot-spherical-vecdb/integrations/ann_benchmarks/module.py /home/app/ann_benchmarks/algorithms/dot_spherical_vecdb.py

ENV PYTHONPATH="/home/app:/home/app/dot-spherical-vecdb:${PYTHONPATH}"

RUN python3 -c "import ann_benchmarks.algorithms.dot_spherical_vecdb as m; print('ann-benchmarks adapter OK:', m.DotSphericalVecDB)"
