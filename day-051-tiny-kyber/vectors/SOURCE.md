# NIST ACVP ML-KEM vectors

These two files are copied unchanged from the `internalProjection.json` files in
the public NIST ACVP-Server repository (github.com/usnistgov/ACVP-Server),
under `gen-val/json-files/ML-KEM-keyGen-FIPS203/` and
`gen-val/json-files/ML-KEM-encapDecap-FIPS203/`, fetched 2026-12-29. An
internal projection carries both the inputs and the expected outputs.

- keyGen: 25 cases each for ML-KEM-512, 768 and 1024 (d, z to ek, dk).
- encapDecap: 25 encapsulation cases per level (ek, m to c, k), 10
  decapsulation cases per level (half valid, half with a modified ciphertext
  that must give the implicit rejection key), and 10 encapsulation key checks
  and 10 decapsulation key checks per level.
