//! Version chains. Each committed version carries the commit timestamp of the
//! transaction that created it (`begin`, like PostgreSQL's xmin) and of the
//! one that replaced it (`end`, like xmax).

/// Transaction identifier. 0 is reserved for the initial (empty) state.
pub type TxnId = u64;
/// Commit timestamp. A snapshot is the last commit timestamp it can see.
pub type Ts = u64;

/// The pseudo transaction that "wrote" every key's initial, absent version.
pub const INIT_TXN: TxnId = 0;
/// End timestamp of a version that has not been replaced.
pub const TS_INF: Ts = Ts::MAX;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants() {
        assert_eq!(INIT_TXN, 0);
        assert!(TS_INF > 1 << 60);
    }
}
