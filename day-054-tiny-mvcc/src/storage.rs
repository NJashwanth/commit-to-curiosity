//! Sharded key map of version chains.

/// Default number of shards.
pub const DEFAULT_SHARDS: usize = 16;

#[cfg(test)]
mod tests {
    #[test]
    fn shards_power_of_two() {
        assert!(super::DEFAULT_SHARDS.is_power_of_two());
    }
}
