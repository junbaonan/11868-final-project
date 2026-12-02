#!/usr/bin/env bash
# Package volatile experimental evidence without re-downloadable toolkits or a venv.
set -euo pipefail
umask 077
priv=${1:?private root}
cd "$priv"
name=$(basename "$priv")
archive="${priv%/*}/$name-private-evidence.tar.gz"
sha256sum -c SHA256SUMS-private > /dev/null
awk '$2 !~ /^downloads\//' SHA256SUMS-private > SHA256SUMS-portable
{
    cut -c67- SHA256SUMS-portable
    printf '%s\n' SHA256SUMS-portable SHA256SUMS-private
} | tar -czf "$archive.tmp" -T -
mv "$archive.tmp" "$archive"
(
    cd "${archive%/*}"
    sha256sum "${archive##*/}" > "${archive##*/}.sha256"
)
tar -tzf "$archive" | wc -l
du -h "$archive"
