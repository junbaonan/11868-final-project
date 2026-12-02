#!/usr/bin/env bash
set -euo pipefail
priv=${1:?private root}
case "${2:?nsys or ncu}" in
    nsys) package='nsight-systems-2025.6.3=2025.6.3.541-256337736014v0' ;;
    ncu) package='nsight-compute-2026.1.1=2026.1.1.2-1' ;;
    *) exit 2 ;;
esac
cd "$priv/downloads"
apt-get download "$package"
deb=( "${package%%=*}"_"${package#*=}"_*.deb )
[[ ${#deb[@]} == 1 ]]
sha256sum "${deb[0]}"
dpkg-deb -x "${deb[0]}" "$priv/tools"
