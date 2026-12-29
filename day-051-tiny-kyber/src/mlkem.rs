//! ML-KEM itself (FIPS 203, Algorithms 16 to 21): K-PKE wrapped in the
//! Fujisaki-Okamoto transform, with the input checks of section 7 and a
//! decapsulation that never branches on secret data.

use std::fmt;
use std::hint::black_box;

use crate::encode::modulus_check;
use crate::kpke;
use crate::params::Params;
use crate::sampling::{g, h, j};

/// Why an input was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Encapsulation key is not 384k + 32 bytes.
    EkLength,
    /// Encapsulation key holds a 12-bit value of q or more.
    EkModulus,
    /// Decapsulation key is not 768k + 96 bytes.
    DkLength,
    /// H(ek) stored in the decapsulation key does not match ek.
    DkHash,
    /// Ciphertext is not 32 (du k + dv) bytes.
    CtLength,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Error::EkLength => "encapsulation key has the wrong length",
            Error::EkModulus => "encapsulation key fails the modulus check",
            Error::DkLength => "decapsulation key has the wrong length",
            Error::DkHash => "decapsulation key fails the hash check",
            Error::CtLength => "ciphertext has the wrong length",
        };
        f.write_str(s)
    }
}

impl std::error::Error for Error {}

/// Fill a buffer from the operating system's random source.
pub fn os_random(buf: &mut [u8]) {
    use std::io::Read;
    let mut f = std::fs::File::open("/dev/urandom").expect("open /dev/urandom");
    f.read_exact(buf).expect("read /dev/urandom");
}

/// ML-KEM.KeyGen_internal (Algorithm 16): dk = dk_pke || ek || H(ek) || z.
pub fn keygen_internal(p: &Params, d: &[u8; 32], z: &[u8; 32]) -> (Vec<u8>, Vec<u8>) {
    let (ek, dk_pke) = kpke::keygen(p, d);
    let mut dk = dk_pke;
    dk.extend_from_slice(&ek);
    dk.extend_from_slice(&h(&ek));
    dk.extend_from_slice(z);
    (ek, dk)
}

/// ML-KEM.KeyGen (Algorithm 19) with fresh randomness.
pub fn keygen(p: &Params) -> (Vec<u8>, Vec<u8>) {
    let mut d = [0u8; 32];
    let mut z = [0u8; 32];
    os_random(&mut d);
    os_random(&mut z);
    keygen_internal(p, &d, &z)
}

/// The encapsulation key check of section 7.2: type check and modulus check.
pub fn check_ek(p: &Params, ek: &[u8]) -> Result<(), Error> {
    if ek.len() != p.ek_len() {
        return Err(Error::EkLength);
    }
    if !modulus_check(&ek[..384 * p.k]) {
        return Err(Error::EkModulus);
    }
    Ok(())
}

/// The decapsulation key check of section 7.3: type check and hash check.
pub fn check_dk(p: &Params, dk: &[u8]) -> Result<(), Error> {
    if dk.len() != p.dk_len() {
        return Err(Error::DkLength);
    }
    let ek = &dk[384 * p.k..768 * p.k + 32];
    let stored = &dk[768 * p.k + 32..768 * p.k + 64];
    if !ct_eq(&h(ek), stored) {
        return Err(Error::DkHash);
    }
    Ok(())
}

/// ML-KEM.Encaps_internal (Algorithm 17): (K, r) = G(m || H(ek)) and
/// c = K-PKE.Encrypt(ek, m, r). Returns (shared secret, ciphertext).
pub fn encaps_internal(p: &Params, ek: &[u8], m: &[u8; 32]) -> Result<([u8; 32], Vec<u8>), Error> {
    check_ek(p, ek)?;
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(m);
    buf[32..].copy_from_slice(&h(ek));
    let (k, r) = g(&buf);
    let c = kpke::encrypt(p, ek, m, &r);
    Ok((k, c))
}

/// ML-KEM.Encaps (Algorithm 20) with a fresh random message.
pub fn encaps(p: &Params, ek: &[u8]) -> Result<([u8; 32], Vec<u8>), Error> {
    let mut m = [0u8; 32];
    os_random(&mut m);
    encaps_internal(p, ek, &m)
}

/// ML-KEM.Decaps (Algorithms 18 and 21). Decrypts, re-encrypts, and returns
/// either K' or the implicit rejection key J(z || c), picked with a mask
/// built from a full-length comparison rather than an `if`.
pub fn decaps(p: &Params, dk: &[u8], c: &[u8]) -> Result<[u8; 32], Error> {
    if c.len() != p.ct_len() {
        return Err(Error::CtLength);
    }
    check_dk(p, dk)?;
    let k = p.k;
    let dk_pke = &dk[..384 * k];
    let ek_pke = &dk[384 * k..768 * k + 32];
    let hh = &dk[768 * k + 32..768 * k + 64];
    let z = &dk[768 * k + 64..];

    let m2 = kpke::decrypt(p, dk_pke, c);
    let mut buf = [0u8; 64];
    buf[..32].copy_from_slice(&m2);
    buf[32..].copy_from_slice(hh);
    let (k2, r2) = g(&buf);

    let mut zc = Vec::with_capacity(32 + c.len());
    zc.extend_from_slice(z);
    zc.extend_from_slice(c);
    let k_bar = j(&zc);

    let c2 = kpke::encrypt(p, ek_pke, &m2, &r2);
    // mask = 0xff when c == c2, 0x00 otherwise.
    let mask = eq_mask(c, &c2);
    Ok(select(mask, &k2, &k_bar))
}

/// 0xff if a == b else 0x00, looking at every byte.
pub fn eq_mask(a: &[u8], b: &[u8]) -> u8 {
    debug_assert_eq!(a.len(), b.len());
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b) {
        diff |= x ^ y;
    }
    let diff = black_box(diff) as u16;
    // diff - 1 underflows into bit 8 exactly when diff == 0.
    ((diff.wrapping_sub(1) >> 8) & 0xff) as u8
}

/// Constant-time equality on equal-length byte strings.
pub fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && eq_mask(a, b) == 0xff
}

/// Pick a where mask = 0xff and b where mask = 0x00, byte by byte.
pub fn select(mask: u8, a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mask = black_box(mask);
    let mut out = [0u8; 32];
    for i in 0..32 {
        out[i] = (a[i] & mask) | (b[i] & !mask);
    }
    out
}

/// Which parameter set a key or ciphertext of this length belongs to.
pub fn params_for_ek(len: usize) -> Option<Params> {
    crate::params::ALL.into_iter().find(|p| p.ek_len() == len)
}

/// Parameter set for a decapsulation key length.
pub fn params_for_dk(len: usize) -> Option<Params> {
    crate::params::ALL.into_iter().find(|p| p.dk_len() == len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{ALL, ML_KEM_512, ML_KEM_768};

    fn seed(label: &[u8], i: u32) -> [u8; 32] {
        let mut v = label.to_vec();
        v.extend_from_slice(&i.to_le_bytes());
        h(&v)
    }

    #[test]
    fn a_thousand_seeds_agree_per_level() {
        for p in ALL {
            for i in 0..1000 {
                let (ek, dk) = keygen_internal(&p, &seed(b"d", i), &seed(b"z", i));
                let (k, c) = encaps_internal(&p, &ek, &seed(b"m", i)).unwrap();
                assert_eq!(decaps(&p, &dk, &c).unwrap(), k, "{} seed {i}", p.name);
            }
        }
    }

    #[test]
    fn tampered_ciphertext_gives_the_implicit_rejection_key() {
        for p in ALL {
            let z = seed(b"z", 7);
            let (ek, dk) = keygen_internal(&p, &seed(b"d", 7), &z);
            let (k, c) = encaps_internal(&p, &ek, &seed(b"m", 7)).unwrap();
            for pos in [0, c.len() / 2, c.len() - 1] {
                let mut bad = c.clone();
                bad[pos] ^= 1;
                let got = decaps(&p, &dk, &bad).unwrap();
                let mut zc = z.to_vec();
                zc.extend_from_slice(&bad);
                assert_eq!(got, j(&zc));
                assert_ne!(got, k);
            }
        }
    }

    #[test]
    fn malformed_lengths_are_rejected() {
        let p = ML_KEM_768;
        let (ek, dk) = keygen(&p);
        let (_, c) = encaps(&p, &ek).unwrap();
        assert_eq!(encaps(&p, &ek[..ek.len() - 1]).unwrap_err(), Error::EkLength);
        assert_eq!(encaps(&ML_KEM_512, &ek).unwrap_err(), Error::EkLength);
        assert_eq!(decaps(&p, &dk, &c[1..]).unwrap_err(), Error::CtLength);
        let mut long = c.clone();
        long.push(0);
        assert_eq!(decaps(&p, &dk, &long).unwrap_err(), Error::CtLength);
        assert_eq!(decaps(&p, &dk[1..], &c).unwrap_err(), Error::DkLength);
        assert_eq!(check_dk(&p, &dk), Ok(()));
        assert_eq!(check_ek(&p, &ek), Ok(()));
    }

    #[test]
    fn modulus_and_hash_checks_fire() {
        let p = ML_KEM_512;
        let (ek, dk) = keygen_internal(&p, &[1; 32], &[2; 32]);
        let mut bad_ek = ek.clone();
        bad_ek[0] = 0xff;
        bad_ek[1] |= 0x0f; // first coefficient 4095
        assert_eq!(check_ek(&p, &bad_ek), Err(Error::EkModulus));
        let mut bad_dk = dk.clone();
        bad_dk[768 * p.k + 40] ^= 0x80;
        assert_eq!(check_dk(&p, &bad_dk), Err(Error::DkHash));
        let (_, c) = encaps_internal(&p, &ek, &[3; 32]).unwrap();
        assert_eq!(decaps(&p, &bad_dk, &c), Err(Error::DkHash));
    }

    #[test]
    fn masks_and_selection() {
        assert_eq!(eq_mask(b"abc", b"abc"), 0xff);
        assert_eq!(eq_mask(b"abc", b"abd"), 0x00);
        assert_eq!(eq_mask(&[0x80], &[0x00]), 0x00);
        assert!(ct_eq(b"", b""));
        assert!(!ct_eq(b"a", b"ab"));
        let a = [1u8; 32];
        let b = [2u8; 32];
        assert_eq!(select(0xff, &a, &b), a);
        assert_eq!(select(0x00, &a, &b), b);
    }

    #[test]
    fn lookup_by_length_and_error_text() {
        for p in ALL {
            assert_eq!(params_for_ek(p.ek_len()), Some(p));
            assert_eq!(params_for_dk(p.dk_len()), Some(p));
        }
        assert_eq!(params_for_ek(5), None);
        assert_eq!(params_for_dk(5), None);
        for e in [Error::EkLength, Error::EkModulus, Error::DkLength, Error::DkHash, Error::CtLength] {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn fresh_keys_differ() {
        let (ek1, _) = keygen(&ML_KEM_512);
        let (ek2, _) = keygen(&ML_KEM_512);
        assert_ne!(ek1, ek2);
    }
}
