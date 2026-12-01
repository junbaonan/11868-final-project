#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$run/toolkit/debs"
apt-get download cuda-nvcc-12-9=12.9.86-1 cuda-nvvm-12-9=12.9.86-1 cuda-crt-12-9=12.9.86-1 \
    cuda-cudart-dev-12-9=12.9.79-1 cuda-cudart-12-9=12.9.79-1 cuda-cccl-12-9=12.9.27-1 \
    cuda-driver-dev-12-9=12.9.79-1 cuda-cupti-dev-12-9=12.9.79-1 cuda-cupti-12-9=12.9.79-1 \
    cuda-cuobjdump-12-9=12.9.82-1 cuda-profiler-api-12-9=12.9.79-1 \
    libcurand-dev-12-9=10.3.10.19-1 libcurand-12-9=10.3.10.19-1
sha256sum ./*.deb > "$run/toolkit/debs.sha256"
for package in ./*.deb; do dpkg-deb -x "$package" "$run/toolkit/root"; done
for header in cublasLt.h cublas_v2.h cublas_api.h; do
    cp --update=none "/usr/local/cuda-12.8/include/$header" "$CUDA_HOME/include/$header"
done
(cd "$CUDA_HOME/include" && sha256sum cublasLt.h cublas_v2.h cublas_api.h) > "$run/toolkit/supplemental-headers.sha256"
