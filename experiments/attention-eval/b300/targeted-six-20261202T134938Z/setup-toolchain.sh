#!/usr/bin/env bash
set -euo pipefail
p=/root/targeted-six-pinned.Ravvry
repo=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64
mkdir -p "$p/debs" "$p/toolkit" "$p/course-headers"
if [[ ! -s "$p/nvidia-packages" ]]; then
    curl -fsSL "$repo/Packages.gz" | gzip -dc > "$p/nvidia-packages"
fi
cd "$p/debs"
python - "$p/nvidia-packages" > packages.sha256 <<'PY'
import sys
versions = {
    'cuda-cccl-12-9': '12.9.27', 'cuda-crt-12-9': '12.9.86',
    'cuda-cudart-12-9': '12.9.79', 'cuda-cudart-dev-12-9': '12.9.79',
    'cuda-driver-dev-12-9': '12.9.79', 'cuda-nvcc-12-9': '12.9.86',
    'cuda-nvvm-12-9': '12.9.86', 'cuda-cupti-13-2': '13.2.86',
    'cuda-cupti-dev-13-2': '13.2.86',
    'cuda-cudart-dev-13-2': '13.2.86', 'cuda-driver-dev-13-2': '13.2.86',
    'cuda-crt-13-2': '13.2.86',
}
found = set()
for block in open(sys.argv[1]).read().split('\n\n'):
    fields = dict(line.split(': ', 1) for line in block.splitlines()
                  if ': ' in line and not line.startswith(' '))
    name = fields.get('Package')
    if name in versions and fields['Version'] == versions[name] + '-1':
        print(fields['SHA256'], fields['Filename'].removeprefix('./'))
        found.add(name)
assert found == versions.keys()
PY
while read -r hash file; do
    curl --retry 3 -fsSLO "$repo/$file"
done < packages.sha256
sha256sum -c packages.sha256
for deb in ./*.deb; do
    dpkg-deb -x "$deb" "$p/toolkit"
done
for header in cublas_api.h cublas_v2.h cublasLt.h /usr/local/cuda-12.8/include/curand*.h; do
    cp -L "/usr/local/cuda-12.8/include/${header##*/}" "$p/course-headers/"
done
