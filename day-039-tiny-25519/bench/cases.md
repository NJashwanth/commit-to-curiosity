# Ed25519 edge cases across verifiers

Made with `go run ./cmd/t25519 cases -json > /tmp/cases.json && python3 oracle/verify_cases.py /tmp/cases.json`.

- cryptography 51.0.1 (OpenSSL 4.1.1 1 Dec 2026)
- PyNaCl 1.6.2 (libsodium)
- OpenSSL 3.0.13 30 Jan 2024 (Library: OpenSSL 3.0.13 30 Jan 2024)
- Node v22.23.5 crypto (OpenSSL 3.5.9)

| case | go | rfc8032 | zip215 | strict | OpenSSL (py) | libsodium | openssl CLI | Node |
|---|---|---|---|---|---|---|---|---|
| honest | accept | accept | accept | accept | accept | accept | accept | accept |
| wrong message | reject | reject | reject | reject | reject | reject | reject | reject |
| S + L | reject | reject | reject | reject | reject | reject | reject | reject |
| small A and R, S = 0, k = 5 mod 8 | accept | accept | accept | reject | accept | reject | accept | accept |
| small A and R, S = 0, other k | reject | accept | accept | reject | reject | reject | reject | reject |
| mixed-order A, k = 0 mod 8 | accept | accept | accept | accept | accept | accept | accept | accept |
| mixed-order A, k != 0 mod 8 | reject | accept | accept | reject | reject | reject | reject | reject |
| mixed-order R | reject | accept | accept | reject | reject | reject | reject | reject |
| identity public key | accept | accept | accept | reject | accept | reject | accept | accept |
| non-canonical A (y = p + 1) | accept | reject | accept | reject | accept | reject | accept | accept |
| negative-zero A | accept | reject | accept | reject | accept | reject | accept | accept |
| non-canonical R (y = p + 1) | reject | reject | accept | reject | reject | reject | reject | reject |
| A not on the curve | reject | reject | reject | reject | reject | reject | reject | reject |
| R not on the curve | reject | reject | reject | reject | reject | reject | reject | reject |
