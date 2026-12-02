"""Create the portable, deterministic benchmark source archive and manifest."""

import argparse
import gzip
import hashlib
import io
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SUFFIXES = {".sh", ".py", ".cu", ".h", ".json", ".md", ".txt"}
TREES = ("benchmark_attention_targeted", "baseline/hw4/minitorch", "baseline/hw4/src")
FILES = ("src/flash_attention.cu", "benchmark_attention/adapters.py",
         "benchmark_forward/memory_profile.py", "benchmark_forward/memory_trace.cpp",
         "experiments/pytorch_sdpa.py", "experiments/validate_flash_attention_backward.py")


def archive(run):
    paths = {ROOT / path for path in FILES}
    for tree in TREES:
        paths.update(p for p in (ROOT / tree).rglob("*") if p.is_file() and p.suffix in SUFFIXES)
    entries = {str(path.relative_to(ROOT)): path.read_bytes() for path in sorted(paths)}
    source_list = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                          for name, data in entries.items())
    entries["SOURCES.sha256"] = source_list.encode()
    path = run / "targeted-six-source.tar.gz"
    with path.open("xb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with tarfile.open(fileobj=zipped, mode="w") as tar:
            for name, data in sorted(entries.items()):
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    (run / "SOURCES.sha256").write_text(source_list)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (run / f"{path.name}.sha256").write_text(f"{digest}  {path.name}\n")
    print(digest, path)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("run", type=Path)
    archive(arg.parse_args().run)
