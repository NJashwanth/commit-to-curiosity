"""Run tiny-25519's Ed25519 edge cases through other libraries.

    go run ./cmd/t25519 cases -json > /tmp/cases.json
    python3 oracle/verify_cases.py /tmp/cases.json

Columns: Python cryptography (its bundled OpenSSL), PyNaCl (libsodium),
the system openssl command line, and Node's crypto (its bundled OpenSSL).
A library that is missing is shown as "n/a".
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile

SPKI_PREFIX = bytes.fromhex("302a300506032b6570032100")  # Ed25519 SubjectPublicKeyInfo header


def v_cryptography(pub, msg, sig):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        key = Ed25519PublicKey.from_public_bytes(pub)
    except ValueError:
        return False
    try:
        key.verify(sig, msg)
        return True
    except InvalidSignature:
        return False


def v_pynacl(pub, msg, sig):
    import nacl.exceptions
    import nacl.signing

    try:
        nacl.signing.VerifyKey(pub).verify(msg, sig)
        return True
    except (nacl.exceptions.BadSignatureError, nacl.exceptions.ValueError, ValueError):
        return False


def v_openssl_cli(pub, msg, sig):
    import base64

    with tempfile.TemporaryDirectory() as d:
        pem = os.path.join(d, "pub.pem")
        der = base64.encodebytes(SPKI_PREFIX + pub).decode()
        with open(pem, "w") as f:
            f.write("-----BEGIN PUBLIC KEY-----\n" + der + "-----END PUBLIC KEY-----\n")
        mf, sf = os.path.join(d, "msg"), os.path.join(d, "sig")
        open(mf, "wb").write(msg)
        open(sf, "wb").write(sig)
        r = subprocess.run(
            ["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", pem, "-rawin", "-in", mf, "-sigfile", sf],
            capture_output=True,
            text=True,
        )
        return r.returncode == 0 and "Signature Verified Successfully" in r.stdout


NODE_SCRIPT = r"""
const crypto = require('crypto');
const cases = JSON.parse(require('fs').readFileSync(process.argv[1], 'utf8'));
const prefix = Buffer.from('302a300506032b6570032100', 'hex');
const out = cases.map(c => {
  try {
    const key = crypto.createPublicKey({key: Buffer.concat([prefix, Buffer.from(c.pub, 'hex')]), format: 'der', type: 'spki'});
    return crypto.verify(null, Buffer.from(c.msg, 'hex'), key, Buffer.from(c.sig, 'hex'));
  } catch (e) { return false; }
});
console.log(JSON.stringify({version: `Node ${process.version} crypto (OpenSSL ${process.versions.openssl})`, out}));
"""


def node_verdicts(path):
    if not shutil.which("node"):
        return None, None
    r = subprocess.run(["node", "-e", NODE_SCRIPT, path], capture_output=True, text=True)
    if r.returncode != 0:
        return None, None
    j = json.loads(r.stdout)
    return j["version"], j["out"]


def versions():
    v = {}
    try:
        import cryptography
        from cryptography.hazmat.backends.openssl import backend

        v["cryptography"] = f"cryptography {cryptography.__version__} ({backend.openssl_version_text()})"
    except ImportError:
        pass
    try:
        import nacl

        v["pynacl"] = f"PyNaCl {nacl.__version__} (libsodium)"
    except ImportError:
        pass
    if shutil.which("openssl"):
        v["openssl"] = subprocess.run(["openssl", "version"], capture_output=True, text=True).stdout.strip()
    return v


def main():
    path = sys.argv[1]
    cases = json.load(open(path))
    ver = versions()
    node_ver, node_out = node_verdicts(path)
    cols = []
    if "cryptography" in ver:
        cols.append(("OpenSSL (py)", v_cryptography))
    if "pynacl" in ver:
        cols.append(("libsodium", v_pynacl))
    if "openssl" in ver:
        cols.append(("openssl CLI", v_openssl_cli))
    names = [c for c, _ in cols] + (["Node"] if node_out else [])
    rules = ["go", "rfc8032", "zip215", "strict"]
    for k, s in ver.items():
        print(f"- {s}")
    if node_ver:
        print(f"- {node_ver}")
    print()
    header = f"| case | {' | '.join(rules)} | {' | '.join(names)} |"
    print(header)
    print("|" + "---|" * (1 + len(rules) + len(names)))
    results = []
    for i, c in enumerate(cases):
        pub, msg, sig = (bytes.fromhex(c[k]) for k in ("pub", "msg", "sig"))
        row = [c["expect"][r] for r in rules]
        lib = [f(pub, msg, sig) for _, f in cols]
        if node_out:
            lib.append(node_out[i])
        results.append({"name": c["name"], "rules": dict(zip(rules, row)), "libs": dict(zip(names, lib))})
        mark = lambda b: "accept" if b else "reject"
        print(f"| {c['name']} | {' | '.join(map(mark, row))} | {' | '.join(map(mark, lib))} |")
    if len(sys.argv) > 2:
        json.dump(results, open(sys.argv[2], "w"), indent=2)


if __name__ == "__main__":
    main()
