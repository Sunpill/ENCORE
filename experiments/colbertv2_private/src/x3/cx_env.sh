#!/bin/bash
# Environment of the published ColBERTv2 build (run_native_campaign.py stage()), plus this job's paths.
export CX_ROOT=/encore/runs/colbert_x3_0930
export CX_SRC=$CX_ROOT/src
export CX_PY=/encore/base/micromamba/envs/encbench/bin/python
export CX_GEOM_PY=/encore/base/micromamba/envs/encbench/bin/python
CX_FAISS=/encore/runs/campaign_0915/native_colbertv2_20260915_221131/faiss_gpu_env
export PYTHONPATH=$CX_FAISS/lib/python3.11/site-packages
export LD_LIBRARY_PATH=$CX_FAISS/lib
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1
export GPU5=GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe
export GPU6=GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528
export GPU7=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
export CX_CPUS=32-47,96-111
export CX_FLOOR_KB=$((80*1024*1024))

cx_free_ok() {
  local avail
  avail=$(df --output=avail -k /encore | tail -1)
  [ "$avail" -ge "$CX_FLOOR_KB" ]
}
