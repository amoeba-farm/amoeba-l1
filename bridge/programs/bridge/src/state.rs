//! Account layouts (borsh, fixed sizes). Each starts with a kind byte, so
//! one kind of account is never read as another.
use crate::{Attester, BridgeError};
use borsh::{BorshDeserialize, BorshSerialize};
use solana_program::program_error::ProgramError;

pub const KIND_CONFIG: u8 = 1;
pub const KIND_MINT_STATE: u8 = 2;
pub const KIND_LEDGER: u8 = 3;

/// The most attesters a set holds (and that one release can count).
pub const MAX_ATTESTERS: usize = 16;

/// `["config"]`: who governs the bridge and who signs releases.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub kind: u8,
    pub bump: u8,
    pub vault_authority_bump: u8,
    /// Registers mints and changes the attester set (in production the
    /// governance controller's PDA).
    pub authority: [u8; 32],
    /// Bumped by every `SetAttesters`; part of every release message.
    pub set_version: u64,
    /// The weight a release needs.
    pub threshold: u32,
    pub attesters: Vec<Attester>,
}

/// kind, bump, vault_authority_bump, authority, set_version, threshold, the
/// Vec's length and `MAX_ATTESTERS` entries of 34 bytes.
pub const CONFIG_LEN: usize = 1 + 1 + 1 + 32 + 8 + 4 + 4 + MAX_ATTESTERS * 34;

/// `["mint-state", mint]`: a registered mint, its vault and its totals.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct MintState {
    pub kind: u8,
    pub bump: u8,
    pub vault_bump: u8,
    pub decimals: u8,
    pub mint: [u8; 32],
    /// Classic SPL Token or Token-2022: the mint's owner.
    pub token_program: [u8; 32],
    pub vault: [u8; 32],
    /// Every unit ever counted into a ledger of this mint.
    pub deposited_total: u64,
    /// Every unit ever paid out of the vault.
    pub released_total: u64,
}

pub const MINT_STATE_LEN: usize = 4 + 32 * 3 + 8 * 2;

/// `["ledger", mint, recipient]`: one L1 account's two counters for a mint.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct Ledger {
    pub kind: u8,
    pub bump: u8,
    pub mint: [u8; 32],
    pub recipient: [u8; 32],
    /// Only grows: every unit ever deposited for this account.
    pub deposited: u64,
    /// Only grows: every unit ever released for this account (the L1's
    /// committed outbound total it last paid up to).
    pub released: u64,
}

pub const LEDGER_LEN: usize = 2 + 32 * 2 + 8 * 2;

/// Reads a state of `kind` from the start of `data` (trailing bytes ignored).
pub fn read<T: BorshDeserialize>(data: &[u8], kind: u8) -> Result<T, ProgramError> {
    if data.first() != Some(&kind) {
        return Err(BridgeError::InvalidAccount.into());
    }
    T::deserialize(&mut &data[..]).map_err(|_| BridgeError::InvalidAccount.into())
}

/// Writes `value` over the start of `data`, which must hold it.
pub fn write<T: BorshSerialize>(value: &T, data: &mut [u8]) -> Result<(), ProgramError> {
    let bytes = value
        .try_to_vec()
        .map_err(|_| ProgramError::from(BridgeError::InvalidAccount))?;
    let dst = data
        .get_mut(..bytes.len())
        .ok_or(BridgeError::InvalidAccount)?;
    dst.copy_from_slice(&bytes);
    Ok(())
}

/// Checks an attester set and its threshold: 1 to `MAX_ATTESTERS` distinct
/// keys, each of weight at least 1, threshold from 1 to the total weight.
pub fn check_set(attesters: &[Attester], threshold: u32) -> Result<(), BridgeError> {
    if attesters.is_empty() || attesters.len() > MAX_ATTESTERS {
        return Err(BridgeError::BadAttesterSet);
    }
    let mut total = 0u32;
    for (i, a) in attesters.iter().enumerate() {
        if a.weight == 0 {
            return Err(BridgeError::BadAttesterSet);
        }
        if attesters[..i].iter().any(|b| b.key == a.key) {
            return Err(BridgeError::DuplicateAttester);
        }
        total += u32::from(a.weight);
    }
    if threshold == 0 || threshold > total {
        return Err(BridgeError::BadThreshold);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn a(k: u8, weight: u16) -> Attester {
        Attester {
            key: [k; 32],
            weight,
        }
    }

    #[test]
    fn sizes_hold_the_largest_states() {
        let c = Config {
            kind: KIND_CONFIG,
            bump: 1,
            vault_authority_bump: 2,
            authority: [3; 32],
            set_version: u64::MAX,
            threshold: u32::MAX,
            attesters: (0..MAX_ATTESTERS as u8).map(|k| a(k, u16::MAX)).collect(),
        };
        assert_eq!(c.try_to_vec().unwrap().len(), CONFIG_LEN);
        let m = MintState {
            kind: KIND_MINT_STATE,
            bump: 0,
            vault_bump: 0,
            decimals: 6,
            mint: [0; 32],
            token_program: [0; 32],
            vault: [0; 32],
            deposited_total: 0,
            released_total: 0,
        };
        assert_eq!(m.try_to_vec().unwrap().len(), MINT_STATE_LEN);
        let l = Ledger {
            kind: KIND_LEDGER,
            bump: 0,
            mint: [0; 32],
            recipient: [0; 32],
            deposited: 0,
            released: 0,
        };
        assert_eq!(l.try_to_vec().unwrap().len(), LEDGER_LEN);
        let mut buf = vec![0u8; LEDGER_LEN];
        write(&l, &mut buf).unwrap();
        assert_eq!(read::<Ledger>(&buf, KIND_LEDGER).unwrap(), l);
        assert!(read::<Ledger>(&buf, KIND_CONFIG).is_err());
    }

    #[test]
    fn attester_sets() {
        assert_eq!(check_set(&[], 1), Err(BridgeError::BadAttesterSet));
        assert_eq!(check_set(&[a(1, 0)], 1), Err(BridgeError::BadAttesterSet));
        let many: Vec<_> = (0..=MAX_ATTESTERS as u8).map(|k| a(k, 1)).collect();
        assert_eq!(check_set(&many, 1), Err(BridgeError::BadAttesterSet));
        assert_eq!(check_set(&many[..MAX_ATTESTERS], 16), Ok(()));
        assert_eq!(
            check_set(&[a(1, 1), a(2, 1), a(1, 3)], 1),
            Err(BridgeError::DuplicateAttester)
        );
        let w = [a(1, 1), a(2, 2), a(3, 3), a(4, 4)];
        assert_eq!(check_set(&w, 0), Err(BridgeError::BadThreshold));
        assert_eq!(check_set(&w, 11), Err(BridgeError::BadThreshold));
        assert_eq!(check_set(&w, 10), Ok(()));
        assert_eq!(check_set(&w, 7), Ok(()));
    }
}
