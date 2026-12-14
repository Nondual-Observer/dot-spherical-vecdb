FROM ann-benchmarks

WORKDIR /home/app/dot-spherical-vecdb
COPY sph_vecdb_neon.cpp sph_index_ext.hpp Makefile paley_core.py spherical_index.py ./
COPY integrations/ann_benchmarks/module.py ./ann_module.py

RUN make clean && make && \
    cp ann_module.py /home/app/ann_benchmarks/algorithms/dot_spherical_vecdb.py && \
    PYTHONPATH=/home/app:/home/app/dot-spherical-vecdb python3 -c "import dot_spherical_vecdb; print('ann-benchmarks adapter OK:', dot_spherical_vecdb)"

ENV PYTHONPATH="/home/app:/home/app/dot-spherical-vecdb:${PYTHONPATH}"
