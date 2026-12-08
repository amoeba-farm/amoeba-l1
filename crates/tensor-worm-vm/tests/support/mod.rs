use tensor_worm_vm::abi::*;

/// Encode an upload using its actual section digests. Tests can corrupt individual bytes afterwards.
pub fn image(mut header: WormHeader, code: &[u8], weights: &[u8]) -> Vec<u8> {
    header.code_len = code.len().try_into().unwrap();
    header.weights_len = weights.len().try_into().unwrap();
    header.bytecode_hash = code_hash(code);
    header.weights_hash = weights_hash(weights);
    [header.to_bytes().as_slice(), code, weights].concat()
}
pub fn header(id: u64) -> WormHeader {
    WormHeader {
        worm_id: id,
        owner_account: std::array::from_fn(|i| i as u8),
        staked_amba: 9,
        max_position_notional: 1000,
        max_drawdown_bps: 1250,
        tier: 1,
        active: 1,
        state_len: 3,
        peak_equity: 100,
        ..Default::default()
    }
}
