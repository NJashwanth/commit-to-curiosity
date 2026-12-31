//! File formats.
//!
//! JSON follows snarkjs so its tools can read our output:
//! - verification_key.json and proof.json as written by `snarkjs groth16`
//!   (points as decimal strings in projective form, G1 [x, y, "1"], G2
//!   [[x_c0, x_c1], [y_c0, y_c1], ["1", "0"]], curve "bn128")
//! - public.json and witness.json as arrays of decimal strings, the witness
//!   in wire order (1, public..., private...) like `snarkjs wtns export json`
//! - circuits in the layout of `snarkjs r1cs export json`
//!
//! The proving key is a compact binary file of our own (pk.bin).

use crate::curve::{Affine, CurveParams, G1Affine, G2Affine, G1Params, G2Params};
use crate::field::{Field, Fp, Fr};
use crate::groth16::{Proof, ProvingKey, VerifyingKey};
use crate::r1cs::{Constraint, Lc, R1cs};
use crate::tower::Fp2;
use serde_json::{json, Value};
use std::collections::HashMap;

pub type IoResult<T> = Result<T, String>;

fn dec(v: &Value) -> IoResult<String> {
    match v {
        Value::String(s) => Ok(s.clone()),
        Value::Number(n) if n.is_u64() => Ok(n.to_string()),
        _ => Err(format!("expected a decimal number, got {v}")),
    }
}

pub fn parse_fr(v: &Value) -> IoResult<Fr> {
    let s = dec(v)?;
    Fr::from_dec(&s).ok_or_else(|| format!("not a field element below r: {s}"))
}

fn parse_fp(v: &Value) -> IoResult<Fp> {
    let s = dec(v)?;
    Fp::from_dec(&s).ok_or_else(|| format!("not a field element below p: {s}"))
}

fn arr(v: &Value, n: usize) -> IoResult<&Vec<Value>> {
    match v.as_array() {
        Some(a) if a.len() == n => Ok(a),
        _ => Err(format!("expected an array of {n}, got {v}")),
    }
}

// ------------------------------------------------------------ points

pub fn g1_to_json(p: &G1Affine) -> Value {
    if p.infinity {
        json!(["0", "1", "0"])
    } else {
        json!([p.x.to_dec(), p.y.to_dec(), "1"])
    }
}

pub fn g2_to_json(p: &G2Affine) -> Value {
    if p.infinity {
        json!([["0", "0"], ["1", "0"], ["0", "0"]])
    } else {
        json!([[p.x.c0.to_dec(), p.x.c1.to_dec()], [p.y.c0.to_dec(), p.y.c1.to_dec()], ["1", "0"]])
    }
}

fn affine_from_projective<C: CurveParams>(x: C::F, y: C::F, z: C::F) -> IoResult<Affine<C>> {
    if z.is_zero() {
        return Ok(Affine::identity());
    }
    // snarkjs writes affine points with z = 1; accept any z as X/Z, Y/Z
    let zi = z.inverse().unwrap();
    Affine::new(x * zi, y * zi).ok_or_else(|| "point is not on the curve".to_string())
}

pub fn g1_from_json(v: &Value) -> IoResult<G1Affine> {
    let a = arr(v, 3)?;
    affine_from_projective::<G1Params>(parse_fp(&a[0])?, parse_fp(&a[1])?, parse_fp(&a[2])?)
}

fn fp2_from_json(v: &Value) -> IoResult<Fp2> {
    let a = arr(v, 2)?;
    Ok(Fp2::new(parse_fp(&a[0])?, parse_fp(&a[1])?))
}

pub fn g2_from_json(v: &Value) -> IoResult<G2Affine> {
    let a = arr(v, 3)?;
    let p = affine_from_projective::<G2Params>(fp2_from_json(&a[0])?, fp2_from_json(&a[1])?, fp2_from_json(&a[2])?)?;
    if !p.is_in_subgroup() {
        return Err("G2 point is not in the order-r subgroup".into());
    }
    Ok(p)
}

// ------------------------------------------------------------ keys and proofs

pub fn vk_to_json(vk: &VerifyingKey) -> Value {
    json!({
        "protocol": "groth16",
        "curve": "bn128",
        "nPublic": vk.ic.len() - 1,
        "vk_alpha_1": g1_to_json(&vk.alpha_g1),
        "vk_beta_2": g2_to_json(&vk.beta_g2),
        "vk_gamma_2": g2_to_json(&vk.gamma_g2),
        "vk_delta_2": g2_to_json(&vk.delta_g2),
        "IC": vk.ic.iter().map(g1_to_json).collect::<Vec<_>>(),
    })
}

fn check_header(v: &Value) -> IoResult<()> {
    if v["protocol"] != "groth16" {
        return Err("protocol must be groth16".into());
    }
    if v["curve"] != "bn128" {
        return Err("curve must be bn128 (BN254)".into());
    }
    Ok(())
}

pub fn vk_from_json(v: &Value) -> IoResult<VerifyingKey> {
    check_header(v)?;
    let ic = v["IC"].as_array().ok_or("missing IC")?.iter().map(g1_from_json).collect::<IoResult<Vec<_>>>()?;
    if ic.is_empty() {
        return Err("IC must not be empty".into());
    }
    if let Some(n) = v["nPublic"].as_u64() {
        if n as usize + 1 != ic.len() {
            return Err("nPublic does not match IC".into());
        }
    }
    Ok(VerifyingKey {
        alpha_g1: g1_from_json(&v["vk_alpha_1"])?,
        beta_g2: g2_from_json(&v["vk_beta_2"])?,
        gamma_g2: g2_from_json(&v["vk_gamma_2"])?,
        delta_g2: g2_from_json(&v["vk_delta_2"])?,
        ic,
    })
}

pub fn proof_to_json(p: &Proof) -> Value {
    json!({
        "pi_a": g1_to_json(&p.a),
        "pi_b": g2_to_json(&p.b),
        "pi_c": g1_to_json(&p.c),
        "protocol": "groth16",
        "curve": "bn128",
    })
}

pub fn proof_from_json(v: &Value) -> IoResult<Proof> {
    check_header(v)?;
    Ok(Proof { a: g1_from_json(&v["pi_a"])?, b: g2_from_json(&v["pi_b"])?, c: g1_from_json(&v["pi_c"])? })
}

pub fn frs_to_json(xs: &[Fr]) -> Value {
    Value::Array(xs.iter().map(|x| Value::String(x.to_dec())).collect())
}

pub fn frs_from_json(v: &Value) -> IoResult<Vec<Fr>> {
    v.as_array().ok_or("expected an array of decimal strings")?.iter().map(parse_fr).collect()
}

// ------------------------------------------------------------ circuits

fn lc_to_json(lc: &Lc) -> Value {
    let mut m = serde_json::Map::new();
    for (i, c) in lc {
        m.insert(i.to_string(), Value::String(c.to_dec()));
    }
    Value::Object(m)
}

fn lc_from_json(v: &Value, nvars: usize) -> IoResult<Lc> {
    let m = v.as_object().ok_or("linear combination must be an object")?;
    let mut lc: Lc = Vec::with_capacity(m.len());
    for (k, c) in m {
        let i: usize = k.parse().map_err(|_| format!("bad wire index {k}"))?;
        if i >= nvars {
            return Err(format!("wire {i} out of range"));
        }
        lc.push((i, parse_fr(c)?));
    }
    lc.sort_by_key(|t| t.0);
    Ok(lc)
}

/// The `snarkjs r1cs export json` layout. Public wires are written as
/// public inputs (nOutputs 0).
pub fn r1cs_to_json(r: &R1cs) -> Value {
    json!({
        "n8": 32,
        "prime": Fr::MODULUS_DEC,
        "nVars": r.num_vars(),
        "nOutputs": 0,
        "nPubInputs": r.num_public,
        "nPrvInputs": r.num_private,
        "nLabels": r.num_vars(),
        "nConstraints": r.constraints.len(),
        "constraints": r.constraints.iter()
            .map(|c| json!([lc_to_json(&c.a), lc_to_json(&c.b), lc_to_json(&c.c)]))
            .collect::<Vec<_>>(),
    })
}

pub fn r1cs_from_json(v: &Value) -> IoResult<R1cs> {
    if let Some(p) = v.get("prime") {
        if dec(p)? != Fr::MODULUS_DEC {
            return Err("circuit is not over the BN254 scalar field".into());
        }
    }
    let get = |k: &str| v[k].as_u64().map(|x| x as usize).ok_or(format!("missing {k}"));
    let nvars = get("nVars")?;
    let npub = get("nOutputs").unwrap_or(0) + get("nPubInputs")?;
    if nvars < 1 + npub {
        return Err("nVars too small".into());
    }
    let mut constraints = Vec::new();
    for c in v["constraints"].as_array().ok_or("missing constraints")? {
        let a = arr(c, 3)?;
        constraints.push(Constraint {
            a: lc_from_json(&a[0], nvars)?,
            b: lc_from_json(&a[1], nvars)?,
            c: lc_from_json(&a[2], nvars)?,
        });
    }
    Ok(R1cs { num_public: npub, num_private: nvars - 1 - npub, constraints })
}

// ------------------------------------------------------------ snarkjs binaries

/// iden3 binary container: 4-byte magic, u32 version, u32 section count,
/// then (u32 type, u64 size, bytes) per section. All little-endian.
fn bin_file(magic: &[u8; 4], version: u32, sections: &[(u32, Vec<u8>)]) -> Vec<u8> {
    let mut out = magic.to_vec();
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    for (t, data) in sections {
        out.extend_from_slice(&t.to_le_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn parse_bin_file<'a>(b: &'a [u8], magic: &[u8; 4]) -> IoResult<HashMap<u32, &'a [u8]>> {
    if b.len() < 12 || &b[..4] != magic {
        return Err(format!("not a {} file", String::from_utf8_lossy(magic)));
    }
    let n = u32::from_le_bytes(b[8..12].try_into().unwrap());
    let mut pos = 12;
    let mut out = HashMap::new();
    for _ in 0..n {
        if pos + 12 > b.len() {
            return Err("truncated section header".into());
        }
        let t = u32::from_le_bytes(b[pos..pos + 4].try_into().unwrap());
        let size = u64::from_le_bytes(b[pos + 4..pos + 12].try_into().unwrap()) as usize;
        pos += 12;
        if size > b.len() - pos {
            return Err("truncated section".into());
        }
        out.insert(t, &b[pos..pos + size]);
        pos += size;
    }
    Ok(out)
}

struct Cursor<'a>(&'a [u8], usize);
impl Cursor<'_> {
    fn bytes(&mut self, n: usize) -> IoResult<&[u8]> {
        if self.1 + n > self.0.len() {
            return Err("truncated section".into());
        }
        self.1 += n;
        Ok(&self.0[self.1 - n..self.1])
    }
    fn u32(&mut self) -> IoResult<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> IoResult<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn fr(&mut self) -> IoResult<Fr> {
        Fr::from_le_bytes(self.bytes(32)?).ok_or_else(|| "value not below r".into())
    }
    fn prime(&mut self) -> IoResult<()> {
        if self.u32()? != 32 || self.bytes(32)? != Fr::modulus_le_bytes() {
            return Err("file is not over the BN254 scalar field".into());
        }
        Ok(())
    }
}

/// The circom/snarkjs `.r1cs` format (version 1).
pub fn r1cs_to_bin(r: &R1cs) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(&32u32.to_le_bytes());
    h.extend_from_slice(&Fr::modulus_le_bytes());
    for x in [r.num_vars(), 0, r.num_public, r.num_private] {
        h.extend_from_slice(&(x as u32).to_le_bytes());
    }
    h.extend_from_slice(&(r.num_vars() as u64).to_le_bytes());
    h.extend_from_slice(&(r.constraints.len() as u32).to_le_bytes());
    let mut c = Vec::new();
    for k in &r.constraints {
        for lc in [&k.a, &k.b, &k.c] {
            c.extend_from_slice(&(lc.len() as u32).to_le_bytes());
            for (i, v) in lc {
                c.extend_from_slice(&(*i as u32).to_le_bytes());
                c.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut m = Vec::new();
    for i in 0..r.num_vars() as u64 {
        m.extend_from_slice(&i.to_le_bytes());
    }
    bin_file(b"r1cs", 1, &[(1, h), (2, c), (3, m)])
}

pub fn r1cs_from_bin(b: &[u8]) -> IoResult<R1cs> {
    let s = parse_bin_file(b, b"r1cs")?;
    let mut h = Cursor(s.get(&1).ok_or("missing r1cs header")?, 0);
    h.prime()?;
    let nvars = h.u32()? as usize;
    let npub = h.u32()? as usize + h.u32()? as usize;
    let _nprv = h.u32()?;
    let _nlabels = h.u64()?;
    let m = h.u32()? as usize;
    if nvars < 1 + npub {
        return Err("nVars too small".into());
    }
    let mut c = Cursor(s.get(&2).ok_or("missing r1cs constraints")?, 0);
    let lc = |c: &mut Cursor| -> IoResult<Lc> {
        let n = c.u32()? as usize;
        let mut out = Vec::with_capacity(n.min(1 << 16));
        for _ in 0..n {
            let i = c.u32()? as usize;
            if i >= nvars {
                return Err(format!("wire {i} out of range"));
            }
            out.push((i, c.fr()?));
        }
        out.sort_by_key(|t: &(usize, Fr)| t.0);
        Ok(out)
    };
    let mut constraints = Vec::with_capacity(m.min(1 << 20));
    for _ in 0..m {
        constraints.push(Constraint { a: lc(&mut c)?, b: lc(&mut c)?, c: lc(&mut c)? });
    }
    Ok(R1cs { num_public: npub, num_private: nvars - 1 - npub, constraints })
}

/// The snarkjs `.wtns` format (version 2).
pub fn witness_to_wtns(z: &[Fr]) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(&32u32.to_le_bytes());
    h.extend_from_slice(&Fr::modulus_le_bytes());
    h.extend_from_slice(&(z.len() as u32).to_le_bytes());
    let mut d = Vec::with_capacity(32 * z.len());
    for x in z {
        d.extend_from_slice(&x.to_le_bytes());
    }
    bin_file(b"wtns", 2, &[(1, h), (2, d)])
}

pub fn witness_from_wtns(b: &[u8]) -> IoResult<Vec<Fr>> {
    let s = parse_bin_file(b, b"wtns")?;
    let mut h = Cursor(s.get(&1).ok_or("missing wtns header")?, 0);
    h.prime()?;
    let n = h.u32()? as usize;
    let mut d = Cursor(s.get(&2).ok_or("missing wtns data")?, 0);
    (0..n).map(|_| d.fr()).collect()
}

// ------------------------------------------------------------ pk.bin

const MAGIC: &[u8; 8] = b"TSNKPK01";

struct Writer(Vec<u8>);
impl Writer {
    fn u64(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn fp(&mut self, x: &Fp) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn fr(&mut self, x: &Fr) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
    fn g1(&mut self, p: &G1Affine) {
        self.0.push(p.infinity as u8);
        self.fp(&p.x);
        self.fp(&p.y);
    }
    fn g2(&mut self, p: &G2Affine) {
        self.0.push(p.infinity as u8);
        for c in [p.x.c0, p.x.c1, p.y.c0, p.y.c1] {
            self.fp(&c);
        }
    }
    fn g1s(&mut self, v: &[G1Affine]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|p| self.g1(p));
    }
    fn g2s(&mut self, v: &[G2Affine]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|p| self.g2(p));
    }
    fn lc(&mut self, lc: &Lc) {
        self.u64(lc.len() as u64);
        for (i, c) in lc {
            self.u64(*i as u64);
            self.fr(c);
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}
impl Reader<'_> {
    fn take(&mut self, n: usize) -> IoResult<&[u8]> {
        if self.pos + n > self.b.len() {
            return Err("proving key is truncated".into());
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u64(&mut self) -> IoResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self) -> IoResult<usize> {
        let n = self.u64()? as usize;
        if n > self.b.len() {
            return Err("bad length in proving key".into());
        }
        Ok(n)
    }
    fn fp(&mut self) -> IoResult<Fp> {
        Fp::from_le_bytes(self.take(32)?).ok_or_else(|| "bad Fp in proving key".into())
    }
    fn fr(&mut self) -> IoResult<Fr> {
        Fr::from_le_bytes(self.take(32)?).ok_or_else(|| "bad Fr in proving key".into())
    }
    fn g1(&mut self) -> IoResult<G1Affine> {
        let inf = self.take(1)?[0] != 0;
        let (x, y) = (self.fp()?, self.fp()?);
        if inf {
            return Ok(G1Affine::identity());
        }
        G1Affine::new(x, y).ok_or_else(|| "G1 point off the curve in proving key".into())
    }
    fn g2(&mut self) -> IoResult<G2Affine> {
        let inf = self.take(1)?[0] != 0;
        let c: Vec<Fp> = (0..4).map(|_| self.fp()).collect::<IoResult<_>>()?;
        if inf {
            return Ok(G2Affine::identity());
        }
        G2Affine::new(Fp2::new(c[0], c[1]), Fp2::new(c[2], c[3]))
            .ok_or_else(|| "G2 point off the curve in proving key".into())
    }
    fn g1s(&mut self) -> IoResult<Vec<G1Affine>> {
        let n = self.len()?;
        (0..n).map(|_| self.g1()).collect()
    }
    fn g2s(&mut self) -> IoResult<Vec<G2Affine>> {
        let n = self.len()?;
        (0..n).map(|_| self.g2()).collect()
    }
    fn lc(&mut self) -> IoResult<Lc> {
        let n = self.len()?;
        (0..n).map(|_| Ok((self.u64()? as usize, self.fr()?))).collect()
    }
}

pub fn pk_to_bytes(pk: &ProvingKey) -> Vec<u8> {
    let mut w = Writer(MAGIC.to_vec());
    let r = &pk.r1cs;
    w.u64(r.num_public as u64);
    w.u64(r.num_private as u64);
    w.u64(r.constraints.len() as u64);
    for c in &r.constraints {
        w.lc(&c.a);
        w.lc(&c.b);
        w.lc(&c.c);
    }
    w.g1(&pk.vk.alpha_g1);
    w.g2(&pk.vk.beta_g2);
    w.g2(&pk.vk.gamma_g2);
    w.g2(&pk.vk.delta_g2);
    w.g1s(&pk.vk.ic);
    w.g1(&pk.beta_g1);
    w.g1(&pk.delta_g1);
    w.g1s(&pk.a_query);
    w.g1s(&pk.b_g1_query);
    w.g2s(&pk.b_g2_query);
    w.g1s(&pk.h_query);
    w.g1s(&pk.l_query);
    w.0
}

pub fn pk_from_bytes(b: &[u8]) -> IoResult<ProvingKey> {
    if b.len() < 8 || &b[..8] != MAGIC {
        return Err("not a tiny-snark proving key".into());
    }
    let mut r = Reader { b, pos: 8 };
    let num_public = r.len()?;
    let num_private = r.len()?;
    let m = r.len()?;
    let mut constraints = Vec::with_capacity(m);
    for _ in 0..m {
        constraints.push(Constraint { a: r.lc()?, b: r.lc()?, c: r.lc()? });
    }
    let nvars = 1 + num_public + num_private;
    for c in &constraints {
        for (i, _) in c.a.iter().chain(&c.b).chain(&c.c) {
            if *i >= nvars {
                return Err("wire index out of range in proving key".into());
            }
        }
    }
    let vk = VerifyingKey {
        alpha_g1: r.g1()?,
        beta_g2: r.g2()?,
        gamma_g2: r.g2()?,
        delta_g2: r.g2()?,
        ic: r.g1s()?,
    };
    let pk = ProvingKey {
        vk,
        beta_g1: r.g1()?,
        delta_g1: r.g1()?,
        a_query: r.g1s()?,
        b_g1_query: r.g1s()?,
        b_g2_query: r.g2s()?,
        h_query: r.g1s()?,
        l_query: r.g1s()?,
        r1cs: R1cs { num_public, num_private, constraints },
    };
    if r.pos != b.len() {
        return Err("trailing bytes in proving key".into());
    }
    let ok = pk.a_query.len() == nvars
        && pk.b_g1_query.len() == nvars
        && pk.b_g2_query.len() == nvars
        && pk.l_query.len() == num_private
        && pk.vk.ic.len() == num_public + 1;
    if !ok {
        return Err("proving key sizes do not match its circuit".into());
    }
    Ok(pk)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::groth16::{prove, setup, verify};
    use crate::mimc::preimage_circuit;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn round_trips() {
        let mut rng = StdRng::seed_from_u64(50);
        let (r1cs, z) = preimage_circuit(Fr::from_u64(5), Fr::ZERO);
        let r2 = r1cs_from_json(&r1cs_to_json(&r1cs)).unwrap();
        assert_eq!(r2, r1cs);
        let pk = setup(&r1cs, &mut rng).unwrap();
        let pk2 = pk_from_bytes(&pk_to_bytes(&pk)).unwrap();
        assert_eq!(pk2, pk);
        let vk2 = vk_from_json(&vk_to_json(&pk.vk)).unwrap();
        assert_eq!(vk2, pk.vk);
        let proof = prove(&pk, &z, &mut rng).unwrap();
        let p2 = proof_from_json(&proof_to_json(&proof)).unwrap();
        assert_eq!(p2, proof);
        let public = frs_from_json(&frs_to_json(&z[1..2])).unwrap();
        assert!(verify(&vk2, &public, &p2));
        // infinity encodings
        assert!(g1_from_json(&g1_to_json(&G1Affine::identity())).unwrap().infinity);
        assert!(g2_from_json(&g2_to_json(&G2Affine::identity())).unwrap().infinity);
        let mut w = Writer(vec![]);
        w.g1(&G1Affine::identity());
        w.g2(&G2Affine::identity());
        let mut rd = Reader { b: &w.0, pos: 0 };
        assert!(rd.g1().unwrap().infinity && rd.g2().unwrap().infinity);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(parse_fr(&json!(Fr::MODULUS_DEC)).is_err());
        assert!(parse_fr(&json!(7)).is_ok());
        assert!(parse_fr(&json!(-7)).is_err());
        assert!(parse_fr(&json!(null)).is_err());
        assert!(g1_from_json(&json!(["1", "3", "1"])).is_err());
        assert!(g1_from_json(&json!(["1", "2"])).is_err());
        // G1 with z != 1 is normalized: (2, 4, 2) is (1, 2)
        assert_eq!(g1_from_json(&json!(["2", "4", "2"])).unwrap(), G1Affine::generator());
        let mut p = proof_to_json(&Proof {
            a: G1Affine::generator(),
            b: G2Affine::generator(),
            c: G1Affine::generator(),
        });
        p["curve"] = json!("bls12381");
        assert!(proof_from_json(&p).is_err());
        p["protocol"] = json!("plonk");
        assert!(proof_from_json(&p).is_err());
        assert!(vk_from_json(&json!({"protocol": "groth16", "curve": "bn128", "IC": []})).is_err());
        assert!(frs_from_json(&json!({})).is_err());
        assert!(r1cs_from_json(&json!({"prime": "7", "nVars": 1})).is_err());
        assert!(r1cs_from_json(&json!({"nVars": 1, "nPubInputs": 1, "constraints": []})).is_err());
        assert!(r1cs_from_json(&json!({"nVars": 2, "nPubInputs": 0, "constraints": [[{"5": "1"}, {}, {}]]})).is_err());
        assert!(r1cs_from_json(&json!({"nVars": 2, "nPubInputs": 0, "constraints": [[{"x": "1"}, {}, {}]]})).is_err());
        assert!(r1cs_from_json(&json!({"nVars": 2, "nPubInputs": 0, "constraints": [[[], {}, {}]]})).is_err());
        assert!(pk_from_bytes(b"nope").is_err());
        assert!(pk_from_bytes(b"TSNKPK01").is_err());
        // a G2 point on the twist but outside the subgroup
        let x = Fp2::new(Fp::from_u64(1), Fp::ONE);
        let mut found = false;
        for i in 1..50u64 {
            let x = Fp2::new(Fp::from_u64(i), x.c1);
            if let Some(y) = (x.square() * x + G2Params::b()).sqrt() {
                let bad = G2Affine::new_unchecked(x, y);
                assert!(g2_from_json(&g2_to_json(&bad)).is_err());
                found = true;
                break;
            }
        }
        assert!(found);
    }

    #[test]
    fn snarkjs_binary_formats_round_trip() {
        let (r1cs, z) = preimage_circuit(Fr::from_u64(9), Fr::from_u64(1));
        let b = r1cs_to_bin(&r1cs);
        assert_eq!(&b[..4], b"r1cs");
        assert_eq!(r1cs_from_bin(&b).unwrap(), r1cs);
        let w = witness_to_wtns(&z);
        assert_eq!(witness_from_wtns(&w).unwrap(), z);
        assert!(r1cs_from_bin(&w).is_err());
        assert!(witness_from_wtns(&b).is_err());
        assert!(witness_from_wtns(&w[..w.len() - 1]).is_err());
        assert!(r1cs_from_bin(&b[..100]).is_err());
        assert!(r1cs_from_bin(&b[..14]).is_err());
        // a different prime in the header
        let mut other = w.clone();
        other[24] ^= 1;
        assert!(witness_from_wtns(&other).is_err());
        // header claiming more public wires than wires
        let bad = bin_file(b"r1cs", 1, &[(1, {
            let mut h = 32u32.to_le_bytes().to_vec();
            h.extend_from_slice(&Fr::modulus_le_bytes());
            for x in [1u32, 0, 3, 0] { h.extend_from_slice(&x.to_le_bytes()); }
            h.extend_from_slice(&1u64.to_le_bytes());
            h.extend_from_slice(&0u32.to_le_bytes());
            h
        }), (2, vec![])]);
        assert!(r1cs_from_bin(&bad).is_err());
        // wire index out of range
        let mut r2 = r1cs.clone();
        r2.constraints[0].a.push((r1cs.num_vars(), Fr::ONE));
        assert!(r1cs_from_bin(&r1cs_to_bin(&r2)).is_err());
        assert!(r1cs_from_bin(&bin_file(b"r1cs", 1, &[])).is_err());
    }

    #[test]
    fn truncated_or_corrupt_proving_keys_fail_cleanly() {
        let mut rng = StdRng::seed_from_u64(51);
        let (r1cs, _) = preimage_circuit(Fr::from_u64(5), Fr::ZERO);
        let pk = setup(&r1cs, &mut rng).unwrap();
        let bytes = pk_to_bytes(&pk);
        for cut in [9, 40, bytes.len() / 2, bytes.len() - 1] {
            assert!(pk_from_bytes(&bytes[..cut]).is_err());
        }
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(pk_from_bytes(&extra).is_err());
        // flipping a byte inside a point coordinate puts it off the curve
        let mut bad = bytes.clone();
        let n = bad.len();
        bad[n - 10] ^= 1;
        assert!(pk_from_bytes(&bad).is_err());
    }
}
