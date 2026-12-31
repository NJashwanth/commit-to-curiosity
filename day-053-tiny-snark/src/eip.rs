//! The Ethereum precompiles for BN254 (EIP-196 ecAdd and ecMul, EIP-197
//! ecPairing), used here as an external test oracle for the curve and
//! pairing code.
//!
//! Encoding: big-endian 32-byte field elements, G1 as (x, y), G2 as
//! (x_im, x_re, y_im, y_re), (0, 0) for the point at infinity. Short input
//! is right-padded with zeros, extra input is ignored (add and mul).

use crate::bigint;
use crate::curve::{G1Affine, G2Affine};
use crate::field::Fp;
use crate::pairing::pairing_check;
use crate::tower::Fp2;

#[derive(Debug, PartialEq, Eq)]
pub enum PrecompileError {
    InvalidFieldElement,
    NotOnCurve,
    NotInSubgroup,
    InvalidLength,
}

fn padded(input: &[u8], n: usize) -> Vec<u8> {
    let mut v = input[..input.len().min(n)].to_vec();
    v.resize(n, 0);
    v
}

fn read_fp(b: &[u8]) -> Result<Fp, PrecompileError> {
    Fp::from_canonical(bigint::from_be_bytes(b)).ok_or(PrecompileError::InvalidFieldElement)
}

pub fn decode_g1(b: &[u8]) -> Result<G1Affine, PrecompileError> {
    let x = read_fp(&b[0..32])?;
    let y = read_fp(&b[32..64])?;
    if x == Fp::ZERO && y == Fp::ZERO {
        return Ok(G1Affine::identity());
    }
    G1Affine::new(x, y).ok_or(PrecompileError::NotOnCurve)
}

pub fn decode_g2(b: &[u8]) -> Result<G2Affine, PrecompileError> {
    let x = Fp2::new(read_fp(&b[32..64])?, read_fp(&b[0..32])?);
    let y = Fp2::new(read_fp(&b[96..128])?, read_fp(&b[64..96])?);
    if x == Fp2::new(Fp::ZERO, Fp::ZERO) && y == x {
        return Ok(G2Affine::identity());
    }
    let p = G2Affine::new(x, y).ok_or(PrecompileError::NotOnCurve)?;
    if !p.is_in_subgroup() {
        return Err(PrecompileError::NotInSubgroup);
    }
    Ok(p)
}

pub fn encode_g1(p: &G1Affine) -> [u8; 64] {
    let mut out = [0u8; 64];
    if !p.infinity {
        out[..32].copy_from_slice(&bigint::to_be_bytes(&p.x.to_canonical()));
        out[32..].copy_from_slice(&bigint::to_be_bytes(&p.y.to_canonical()));
    }
    out
}

/// EIP-196 ecAdd (address 0x06).
pub fn ec_add(input: &[u8]) -> Result<[u8; 64], PrecompileError> {
    let b = padded(input, 128);
    let p = decode_g1(&b[0..64])?;
    let q = decode_g1(&b[64..128])?;
    Ok(encode_g1(&p.to_projective().add_affine(&q).to_affine()))
}

/// EIP-196 ecMul (address 0x07). The scalar is any 256-bit integer.
pub fn ec_mul(input: &[u8]) -> Result<[u8; 64], PrecompileError> {
    let b = padded(input, 96);
    let p = decode_g1(&b[0..64])?;
    let k = bigint::from_be_bytes(&b[64..96]);
    Ok(encode_g1(&p.to_projective().mul_bigint(&k).to_affine()))
}

/// EIP-197 ecPairing (address 0x08): 32-byte 1 if prod e(P_i, Q_i) = 1.
pub fn ec_pairing(input: &[u8]) -> Result<[u8; 32], PrecompileError> {
    if input.len() % 192 != 0 {
        return Err(PrecompileError::InvalidLength);
    }
    let mut pairs = Vec::new();
    for chunk in input.chunks(192) {
        pairs.push((decode_g1(&chunk[..64])?, decode_g2(&chunk[64..])?));
    }
    let mut out = [0u8; 32];
    if pairing_check(&pairs) {
        out[31] = 1;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curve::{CurveParams, G1};
    use crate::field::Field;

    fn hex(s: &str) -> Vec<u8> {
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap()).collect()
    }

    fn vectors(name: &str) -> Vec<(String, Vec<u8>, Vec<u8>)> {
        let path = format!("{}/vectors/{}.json", env!("CARGO_MANIFEST_DIR"), name);
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        v.as_array()
            .unwrap()
            .iter()
            .map(|t| {
                (
                    t["Name"].as_str().unwrap().to_string(),
                    hex(t["Input"].as_str().unwrap()),
                    hex(t["Expected"].as_str().unwrap()),
                )
            })
            .collect()
    }

    #[test]
    fn eip196_ec_add_vectors() {
        let vs = vectors("bn256Add");
        assert_eq!(vs.len(), 16);
        for (name, input, expected) in vs {
            assert_eq!(ec_add(&input).unwrap().to_vec(), expected, "{name}");
        }
    }

    #[test]
    fn eip196_ec_mul_vectors() {
        let vs = vectors("bn256ScalarMul");
        assert_eq!(vs.len(), 19);
        for (name, input, expected) in vs {
            assert_eq!(ec_mul(&input).unwrap().to_vec(), expected, "{name}");
        }
    }

    #[test]
    fn eip197_ec_pairing_vectors() {
        let vs = vectors("bn256Pairing");
        assert_eq!(vs.len(), 14);
        for (name, input, expected) in vs {
            assert_eq!(ec_pairing(&input).unwrap().to_vec(), expected, "{name}");
        }
    }

    #[test]
    fn pairing_failure_cases() {
        // a valid input whose check fails: e(G1, G2) alone
        let g1 = encode_g1(&G1::generator().to_affine());
        let g2 = G2Affine::generator();
        let mut b = g1.to_vec();
        for c in [g2.x.c1, g2.x.c0, g2.y.c1, g2.y.c0] {
            b.extend_from_slice(&bigint::to_be_bytes(&c.to_canonical()));
        }
        assert_eq!(ec_pairing(&b).unwrap()[31], 0);
        assert_eq!(ec_pairing(&b[..191]), Err(PrecompileError::InvalidLength));
        // swapping the Fp2 halves gives a point off the twist
        let mut swapped = g1.to_vec();
        for c in [g2.x.c0, g2.x.c1, g2.y.c0, g2.y.c1] {
            swapped.extend_from_slice(&bigint::to_be_bytes(&c.to_canonical()));
        }
        assert_eq!(ec_pairing(&swapped), Err(PrecompileError::NotOnCurve));
        // an on-curve twist point outside the order-r subgroup, found by search
        let mut found = false;
        for i in 1..50u64 {
            let x = Fp2::new(Fp::from_u64(i), Fp::ONE);
            let rhs = x.square() * x + crate::curve::G2Params::b();
            if let Some(y) = rhs.sqrt() {
                let mut enc = g1.to_vec();
                for c in [x.c1, x.c0, y.c1, y.c0] {
                    enc.extend_from_slice(&bigint::to_be_bytes(&c.to_canonical()));
                }
                assert_eq!(ec_pairing(&enc), Err(PrecompileError::NotInSubgroup));
                found = true;
                break;
            }
        }
        assert!(found);
    }

    #[test]
    fn invalid_inputs_are_rejected() {
        // (1, 3) is not on the curve
        let mut b = vec![0u8; 128];
        b[31] = 1;
        b[63] = 3;
        assert_eq!(ec_add(&b), Err(PrecompileError::NotOnCurve));
        // x = p is not a field element
        let mut b = vec![0u8; 96];
        b[..32].copy_from_slice(&bigint::to_be_bytes(&Fp::MODULUS));
        assert_eq!(ec_mul(&b), Err(PrecompileError::InvalidFieldElement));
        // G2 point not on the twist
        let mut g2 = vec![0u8; 128];
        g2[31] = 1;
        assert_eq!(decode_g2(&g2), Err(PrecompileError::NotOnCurve));
        assert!(decode_g2(&[0u8; 128]).unwrap().infinity);
        // 2G via mul and via add agree
        let g = encode_g1(&G1::generator().to_affine());
        let mut m = g.to_vec();
        m.extend_from_slice(&bigint::to_be_bytes(&[2, 0, 0, 0]));
        let mut a = g.to_vec();
        a.extend_from_slice(&g);
        assert_eq!(ec_mul(&m).unwrap(), ec_add(&a).unwrap());
    }
}
