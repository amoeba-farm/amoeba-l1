//! Account layouts (borsh, fixed sizes). Each starts with a kind byte, so
//! one kind of account is never read as another. The config, mint state and
//! ledger begin exactly as `amoeba_bridge`'s, so its readers read them.
use crate::{Attester, BridgeError};
use borsh::{BorshDeserialize, BorshSerialize};
use solana_program::program_error::ProgramError;

pub const KIND_CONFIG: u8 = 1;
pub const KIND_MINT_STATE: u8 = 2;
pub const KIND_LEDGER: u8 = 3;
pub const KIND_ENTRY: u8 = 4;

/// The most attesters a set holds (and that one release can count).
pub const MAX_ATTESTERS: usize = 16;

/// `["config"]`, its first [`BRIDGE_CONFIG_LEN`] bytes: `amoeba_bridge`'s
/// config, who governs the program and who signs releases.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct Config {
    pub kind: u8,
    pub bump: u8,
    /// The bump of `["carryover"]`, every vault's owner (254 on mainnet).
    pub vault_authority_bump: u8,
    /// Registers mints, adds entries, seals, changes the attester set.
    pub authority: [u8; 32],
    /// Bumped by every `SetAttesters`; part of every release message.
    pub set_version: u64,
    /// The weight a release needs.
    pub threshold: u32,
    pub attesters: Vec<Attester>,
}

/// kind, bump, vault_authority_bump, authority, set_version, threshold, the
/// Vec's length and `MAX_ATTESTERS` entries of 34 bytes.
pub const BRIDGE_CONFIG_LEN: usize = 1 + 1 + 1 + 32 + 8 + 4 + 4 + MAX_ATTESTERS * 34;

/// `["config"]` from byte [`BRIDGE_CONFIG_LEN`]: the carryover's totals.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Carry {
    /// The mint of the entries (the first AddEntry's); zero before it.
    pub mint: [u8; 32],
    /// 1 once sealed: no more entries.
    pub sealed: u8,
    pub entries: u32,
    /// The sum of every entry's amount.
    pub entitled_total: u64,
    /// The sum of the claimed entries' amounts.
    pub claimed_total: u64,
}

pub const CARRY_LEN: usize = 32 + 1 + 4 + 8 + 8;
pub const CONFIG_LEN: usize = BRIDGE_CONFIG_LEN + CARRY_LEN;

/// `["mint-state", mint]`: a registered mint, its vault and its totals.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct MintState {
    pub kind: u8,
    pub bump: u8,
    /// The vault's bump at `["vault", mint]`; 0 for an adopted vault.
    pub vault_bump: u8,
    pub decimals: u8,
    pub mint: [u8; 32],
    /// Classic SPL Token or Token-2022: the mint's owner.
    pub token_program: [u8; 32],
    pub vault: [u8; 32],
    /// Every unit ever counted into a ledger of this mint (deposits and
    /// claims).
    pub deposited_total: u64,
    /// Every unit ever paid out of the vault.
    pub released_total: u64,
}

pub const MINT_STATE_LEN: usize = 4 + 32 * 3 + 8 * 2;

/// `["ledger", mint, recipient]`: one L1 account's counters for a mint.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct Ledger {
    pub kind: u8,
    pub bump: u8,
    pub mint: [u8; 32],
    pub recipient: [u8; 32],
    /// Only grows: every unit ever deposited or claimed for this account.
    pub deposited: u64,
    /// Only grows: every unit ever released for this account (the L1's
    /// committed outbound total it last paid up to).
    pub released: u64,
    /// Only grows: the part of `deposited` that claims brought in as stake.
    pub staked: u64,
    /// The latest staked claim's Solana unstake start (unix seconds), 0 if it
    /// was not unbonding.
    pub unbond_ts: u64,
}

pub const LEDGER_LEN: usize = 2 + 32 * 2 + 8 * 4;

/// `["entry", owner]`: one staker's entitlement.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub kind: u8,
    pub bump: u8,
    /// The Solana wallet that may claim it.
    pub owner: [u8; 32],
    pub amount: u64,
    /// The part of `amount` that arrives staked.
    pub staked: u64,
    pub unbond_ts: u64,
    /// The L1 account it was claimed to; zero until claimed.
    pub recipient: [u8; 32],
}

pub const ENTRY_LEN: usize = 2 + 32 + 8 * 3 + 32;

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

/// The config's two parts.
pub fn read_config(data: &[u8]) -> Result<(Config, Carry), ProgramError> {
    let c = read(data, KIND_CONFIG)?;
    let tail = data
        .get(BRIDGE_CONFIG_LEN..)
        .ok_or(BridgeError::InvalidAccount)?;
    let k = Carry::deserialize(&mut &tail[..]).map_err(|_| BridgeError::InvalidAccount)?;
    Ok((c, k))
}

/// Writes both parts; the attester region is cleared first, so a smaller
/// set leaves no old entry behind.
pub fn write_config(c: &Config, k: &Carry, data: &mut [u8]) -> Result<(), ProgramError> {
    if data.len() < CONFIG_LEN {
        return Err(BridgeError::InvalidAccount.into());
    }
    data[..BRIDGE_CONFIG_LEN].fill(0);
    write(c, &mut data[..BRIDGE_CONFIG_LEN])?;
    write(k, &mut data[BRIDGE_CONFIG_LEN..])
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
            vault_authority_bump: 254,
            authority: [3; 32],
            set_version: u64::MAX,
            threshold: u32::MAX,
            attesters: (0..MAX_ATTESTERS as u8).map(|k| a(k, u16::MAX)).collect(),
        };
        assert_eq!(c.try_to_vec().unwrap().len(), BRIDGE_CONFIG_LEN);
        let k = Carry {
            mint: [9; 32],
            sealed: 1,
            entries: 9,
            entitled_total: 5,
            claimed_total: 4,
        };
        assert_eq!(k.try_to_vec().unwrap().len(), CARRY_LEN);
        let mut buf = vec![0u8; CONFIG_LEN];
        write_config(&c, &k, &mut buf).unwrap();
        assert_eq!(read_config(&buf).unwrap(), (c.clone(), k.clone()));
        // A smaller set: its fields as amoeba_bridge's, the carryover's after.
        let small = Config {
            attesters: vec![a(1, 1)],
            ..c
        };
        write_config(&small, &k, &mut buf).unwrap();
        assert_eq!(read_config(&buf).unwrap(), (small, k));
        assert_eq!(
            &buf[43..51],
            &[u8::MAX, u8::MAX, u8::MAX, u8::MAX, 1, 0, 0, 0]
        );
        assert!(buf[51 + 34..BRIDGE_CONFIG_LEN].iter().all(|&b| b == 0));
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
            deposited: 1,
            released: 2,
            staked: 3,
            unbond_ts: 4,
        };
        let bytes = l.try_to_vec().unwrap();
        assert_eq!(bytes.len(), LEDGER_LEN);
        // amoeba_bridge's readers: deposited and released at 66 and 74.
        assert_eq!(
            &bytes[66..82],
            &[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]
        );
        let e = Entry {
            kind: KIND_ENTRY,
            bump: 0,
            owner: [1; 32],
            amount: 1,
            staked: 1,
            unbond_ts: 2,
            recipient: [3; 32],
        };
        assert_eq!(e.try_to_vec().unwrap().len(), ENTRY_LEN);
        assert!(read::<Ledger>(&bytes, KIND_ENTRY).is_err());
    }

    #[test]
    fn attester_sets() {
        use BridgeError as E;
        assert_eq!(check_set(&[], 1), Err(E::BadAttesterSet));
        assert_eq!(check_set(&[a(1, 0)], 1), Err(E::BadAttesterSet));
        let many: Vec<_> = (0..=MAX_ATTESTERS as u8).map(|k| a(k, 1)).collect();
        assert_eq!(check_set(&many, 1), Err(E::BadAttesterSet));
        assert_eq!(check_set(&many[..MAX_ATTESTERS], 16), Ok(()));
        assert_eq!(
            check_set(&[a(1, 1), a(2, 1), a(1, 3)], 1),
            Err(E::DuplicateAttester)
        );
        let w = [a(1, 1), a(2, 1), a(3, 1), a(4, 1)];
        assert_eq!(check_set(&w, 0), Err(E::BadThreshold));
        assert_eq!(check_set(&w, 5), Err(E::BadThreshold));
        assert_eq!(check_set(&w, 3), Ok(()));
    }
}
