#!/usr/bin/env bash
# Build the study corpus from files already on the machine (nothing is downloaded).
set -euo pipefail
out=${1:-corpus}
mkdir -p "$out"
tar cf "$out/go-net.tar" --sort=name --mtime=@0 --owner=0 --group=0 -C /usr/local/go/src net
tar cf "$out/go-crypto.tar" --sort=name --mtime=@0 --owner=0 --group=0 -C /usr/local/go/src crypto
cp /usr/local/go/bin/gofmt "$out/gofmt.elf"
cp /opt/google-cloud-sdk/platform/gsutil/third_party/apitools/apitools/gen/testdata/compute/compute_2025-01-01-preview.json "$out/compute.json"
(cd /usr/lib/python3.12 && tar cf - --sort=name --mtime=@0 --owner=0 --group=0 ./*.py) > "$out/py-stdlib.tar"
python3 -c "import random,sys; r=random.Random(47); sys.stdout.buffer.write(r.randbytes(1<<20))" > "$out/noise.bin"
ls -l "$out"
