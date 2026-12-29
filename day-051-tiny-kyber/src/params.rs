//! The three ML-KEM parameter sets from FIPS 203, Table 2.

/// Degree of every polynomial: R_q = Z_q[X] / (X^256 + 1).
pub const N: usize = 256;
/// The prime modulus q = 3329 = 13 * 2^8 + 1.
pub const Q: u16 = 3329;

/// One ML-KEM parameter set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    /// Human readable name, for example "ML-KEM-768".
    pub name: &'static str,
    /// Module rank: vectors have k polynomials, the matrix is k x k.
    pub k: usize,
    /// CBD parameter for the secret s and the encryption noise y.
    pub eta1: usize,
    /// CBD parameter for the error terms e1 and e2.
    pub eta2: usize,
    /// Bits per coefficient of the compressed u.
    pub du: usize,
    /// Bits per coefficient of the compressed v.
    pub dv: usize,
}

/// ML-KEM-512, security category 1.
pub const ML_KEM_512: Params = Params { name: "ML-KEM-512", k: 2, eta1: 3, eta2: 2, du: 10, dv: 4 };
/// ML-KEM-768, security category 3.
pub const ML_KEM_768: Params = Params { name: "ML-KEM-768", k: 3, eta1: 2, eta2: 2, du: 10, dv: 4 };
/// ML-KEM-1024, security category 5.
pub const ML_KEM_1024: Params = Params { name: "ML-KEM-1024", k: 4, eta1: 2, eta2: 2, du: 11, dv: 5 };

/// All three sets, smallest first.
pub const ALL: [Params; 3] = [ML_KEM_512, ML_KEM_768, ML_KEM_1024];

impl Params {
    /// Look a set up by level (512, 768, 1024) or by its full name.
    pub fn from_name(s: &str) -> Option<Params> {
        let t = s.trim().to_ascii_uppercase();
        let t = t.strip_prefix("ML-KEM-").unwrap_or(&t);
        match t {
            "512" => Some(ML_KEM_512),
            "768" => Some(ML_KEM_768),
            "1024" => Some(ML_KEM_1024),
            _ => None,
        }
    }

    /// Encapsulation key size: 384k + 32 bytes.
    pub const fn ek_len(&self) -> usize {
        384 * self.k + 32
    }

    /// Decapsulation key size: 768k + 96 bytes.
    pub const fn dk_len(&self) -> usize {
        768 * self.k + 96
    }

    /// Ciphertext size: 32 (du k + dv) bytes.
    pub const fn ct_len(&self) -> usize {
        32 * (self.du * self.k + self.dv)
    }

    /// Shared secret size, always 32 bytes.
    pub const fn ss_len(&self) -> usize {
        32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_match_fips_203_table_3() {
        assert_eq!((ML_KEM_512.ek_len(), ML_KEM_512.dk_len(), ML_KEM_512.ct_len()), (800, 1632, 768));
        assert_eq!((ML_KEM_768.ek_len(), ML_KEM_768.dk_len(), ML_KEM_768.ct_len()), (1184, 2400, 1088));
        assert_eq!((ML_KEM_1024.ek_len(), ML_KEM_1024.dk_len(), ML_KEM_1024.ct_len()), (1568, 3168, 1568));
        for p in ALL {
            assert_eq!(p.ss_len(), 32);
        }
    }

    #[test]
    fn lookup_by_name() {
        assert_eq!(Params::from_name("512"), Some(ML_KEM_512));
        assert_eq!(Params::from_name("ml-kem-768"), Some(ML_KEM_768));
        assert_eq!(Params::from_name(" ML-KEM-1024 "), Some(ML_KEM_1024));
        assert_eq!(Params::from_name("2048"), None);
        assert_eq!(Params::from_name(""), None);
    }
}
