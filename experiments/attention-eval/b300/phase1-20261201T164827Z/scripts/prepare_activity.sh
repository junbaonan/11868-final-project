#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$run/toolkit/activity-debs"
cd "$run/toolkit/activity-debs"
apt-get download cuda-cupti-13-2=13.2.86-1 cuda-cupti-dev-13-2=13.2.86-1 \
    cuda-cudart-dev-13-2=13.2.86-1 cuda-driver-dev-13-2=13.2.86-1 cuda-crt-13-2=13.2.86-1
sha256sum ./*.deb > "$run/toolkit/activity-debs.sha256"
for package in ./*.deb; do dpkg-deb -x "$package" "$run/toolkit/root"; done
