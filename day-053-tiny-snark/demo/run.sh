#!/usr/bin/env bash
# End-to-end demo: prove knowledge of a MiMC-7 preimage with tiny-snark,
# verify it with tiny-snark and with snarkjs, show that tampering fails,
# then check a snarkjs-made proof with tiny-snark.
# Set SNARKJS to a local snarkjs binary to skip npx.
set -uo pipefail
cd "$(dirname "$0")/.."
cargo build --release -q
B=$PWD/target/release/tiny-snark
SNARKJS=${SNARKJS:-"npx --yes snarkjs@0.7.6"}
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT

echo "== circuit: MiMC7(x) = h, x private"
$B mimc --preimage 1234567890 --out "$W"
echo "== setup"
$B setup --circuit "$W/mimc.json" --out "$W/keys"
echo "== prove"
$B prove --pk "$W/keys/pk.bin" --witness "$W/mimc_witness.json" --out "$W/proof.json"
echo "== verify with tiny-snark"
$B verify --vk "$W/keys/vk.json" --proof "$W/proof.json" --public "$W/public.json"
echo "== verify with snarkjs"
$SNARKJS groth16 verify "$W/keys/vk.json" "$W/public.json" "$W/proof.json" \
  || echo "snarkjs rejected the proof or is not installed"

echo "== soundness: each of these must say INVALID or refuse"
python3 - "$W" <<'PY'
import json, sys
w = sys.argv[1]
pub = json.load(open(f"{w}/public.json"))
json.dump([str(int(pub[0]) + 1)], open(f"{w}/wrong_public.json", "w"))
p = json.load(open(f"{w}/proof.json"))
p["pi_a"] = ["1", "2", "1"]
json.dump(p, open(f"{w}/tampered_proof.json", "w"))
z = json.load(open(f"{w}/mimc_witness.json"))
z[2] = "1234567891"
json.dump(z, open(f"{w}/wrong_witness.json", "w"))
PY
echo -n "wrong public input: "; $B verify --vk "$W/keys/vk.json" --proof "$W/proof.json" --public "$W/wrong_public.json"
echo -n "tampered proof:     "; $B verify --vk "$W/keys/vk.json" --proof "$W/tampered_proof.json" --public "$W/public.json"
echo -n "wrong witness:      "; $B prove --pk "$W/keys/pk.bin" --witness "$W/wrong_witness.json" --out "$W/p2.json" 2>&1

echo "== a proof made by snarkjs, checked by tiny-snark"
F=tests/fixtures/snarkjs
$B verify --vk $F/vk.json --proof $F/proof.json --public $F/public.json
