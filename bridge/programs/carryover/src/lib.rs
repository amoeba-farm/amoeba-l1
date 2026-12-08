//! Amoeba carryover v2 (`amoeba_carryover`): the in-place upgrade of the
//! mainnet carryover program `6EkSbgEH4S2iRsQsrUSeZ2gcc4TDtGy9KqJkaniJE3K5`,
//! which becomes the Amoeba bridge on Solana
//! (`tensor/release/docs/bridge.md`, section 5.2).
//!
//! v1 only holds the retired futures stake pool's AMBA: a Token-2022 vault
//! owned by the PDA `["carryover"]` (bump 254 on mainnet), with no
//! instruction that moves it. v2 keeps the program id, that PDA and that
//! vault, and is two things in one program:
//!
//! - **The bridge**, as `amoeba_bridge` (`bridge/programs/bridge`), with its
//!   instructions (tags 0 to 4), accounts and release message. One
//!   difference: every vault's owner is `["carryover"]`. `RegisterMint`
//!   adopts an existing vault of that owner (the AMBA vault) or creates one at
//!   `["vault", mint]` (USDC). For every mint and L1 account a
//!   [`state::Ledger`] keeps counters that only grow: `deposited`
//!   and `released`. Now it also has `staked`, the part of `deposited` that
//!   a claim brought in as stake, and `unbond_ts`.
//! - **The carryover** (tags 5 to 7): the stakers' entries, written once by
//!   the authority before `Seal` (`["entry", owner]`). `Claim` is signed by
//!   the entry's Solana owner, who names an L1 account. The amount goes to
//!   that account's ledger of the carryover mint as a deposit, its `staked`
//!   part as stake.
//!
//! For every mint: vault amount >= `deposited_total - released_total`, plus,
//! for the carryover mint once sealed, the unclaimed entitlements
//! (`entitled_total - claimed_total`).
//!
//! Not audited.
pub mod processor;
pub mod state;

use borsh::{BorshDeserialize, BorshSerialize};
use solana_program::{
    instruction::{AccountMeta, Instruction},
    program_error::ProgramError,
    pubkey::Pubkey,
};

/// Custom error codes are `ERROR_BASE + BridgeError`, as `amoeba_bridge`'s,
/// apart from the token programs' own small codes that a failed transfer
/// returns.
pub const ERROR_BASE: u32 = 0xB000;

/// `amoeba_bridge`'s errors (the same codes), then the carryover's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BridgeError {
    InvalidInstruction = 1,
    /// An account is not the one this instruction needs (address, owner,
    /// kind, program id or state).
    InvalidAccount,
    /// A required signature is missing, or the signer is not the authority
    /// (or not the entry's owner).
    Unauthorized,
    AlreadyInitialized,
    /// No attesters, more than [`state::MAX_ATTESTERS`], or a zero weight.
    BadAttesterSet,
    /// The same attester key twice in a set.
    DuplicateAttester,
    /// Threshold 0, or above the set's total weight.
    BadThreshold,
    AlreadyRegistered,
    /// A token account or mint of another mint, or not a valid mint.
    WrongMint,
    /// The token program is not the mint's.
    WrongTokenProgram,
    /// Amount 0 (or nothing arrived in the vault).
    ZeroAmount,
    Overflow,
    /// An Ed25519 signature-verify instruction whose offsets point outside its
    /// own data or into another instruction, or that holds no signature.
    MalformedSignatureInstruction,
    /// An Ed25519 instruction verifies a message other than this release's.
    WrongMessage,
    /// A signature on this release by a key that is not a current attester.
    UnknownAttester,
    /// One attester's signature counted twice.
    AttesterCountedTwice,
    /// The attesters' weight is below the threshold.
    InsufficientWeight,
    /// `outbound_total_after - amount` is not the ledger's `released`: already
    /// paid (a replay) or a release skipped.
    OutOfOrder,
    /// The vault (or the mint's deposits less releases) holds less than the
    /// release.
    InsufficientVault,
    /// A token account check failed (state, owner, balance after a move).
    Custody,
    // ---- the carryover's
    /// AddEntry or Seal after Seal.
    Sealed,
    /// Claim before Seal.
    NotSealed,
    /// AddEntry for an owner who already has an entry.
    EntryExists,
    /// An entry with `staked > amount`, or an unbond time without stake.
    BadEntry,
    /// The vault holds less than its deposits outstanding and the entries.
    VaultShort,
    /// The entry was claimed already.
    AlreadyClaimed,
    /// A zero recipient (zero marks an unclaimed entry).
    ZeroRecipient,
    /// Seal with no entries, or an entry of another mint than the first's.
    NoEntries,
}

impl From<BridgeError> for ProgramError {
    fn from(e: BridgeError) -> Self {
        ProgramError::Custom(ERROR_BASE + e as u32)
    }
}

/// An attester: an Ed25519 public key and its weight.
#[derive(BorshSerialize, BorshDeserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Attester {
    pub key: [u8; 32],
    pub weight: u16,
}

/// Instruction data: borsh, the tag is the variant's index. Tags 0 to 4 are
/// `amoeba_bridge`'s, byte for byte. Empty data, the single byte `[0]` (v1's
/// status call) or a first byte above [`LAST_TAG`] is Status: v1's only
/// answer ([`V1_STATUS`]), kept for its callers.
#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub enum BridgeInstruction {
    /// Tag 0: creates the config, once. The program's upgrade authority signs
    /// (the loader-v3 ProgramData names it), so nobody else can take the
    /// program between the upgrade and this.
    ///
    /// Accounts: 0 payer (s, w); 1 upgrade authority (s); 2 config (w, PDA
    /// `["config"]`); 3 the program's ProgramData; 4 system program.
    Initialize {
        authority: [u8; 32],
        attesters: Vec<Attester>,
        threshold: u32,
    },
    /// Tag 1: registers a mint: its state and its vault. Classic SPL Token or
    /// Token-2022. If the vault account is `["vault", mint]` it is created.
    /// Otherwise it must already exist: a token account of the mint owned by
    /// `["carryover"]`, with no delegate or close authority. It is adopted
    /// with what it holds.
    ///
    /// Accounts: 0 authority (s); 1 payer (s, w); 2 config; 3 mint; 4 mint
    /// state (w, PDA `["mint-state", mint]`); 5 vault (w); 6 vault authority
    /// (PDA `["carryover"]`); 7 the mint's token program; 8 system program.
    RegisterMint,
    /// Tag 2: pays `amount` from the depositor's token account into the vault
    /// and counts what arrives for `recipient`. Anyone may deposit for anyone.
    ///
    /// Accounts: 0 depositor (s, w; pays the ledger's rent); 1 depositor's
    /// token account (w); 2 mint; 3 mint state (w); 4 vault (w); 5 ledger (w,
    /// PDA `["ledger", mint, recipient]`; created on first use); 6 token
    /// program; 7 system program.
    Deposit { recipient: [u8; 32], amount: u64 },
    /// Tag 3: pays `amount` from the vault to the destination, as the
    /// attesters signed it ([`release_message`]), in Ed25519 signature-verify
    /// instructions of the same transaction. Anyone may submit.
    ///
    /// Accounts: 0 payer (s, w; pays the ledger's rent if it is new); 1
    /// config; 2 mint; 3 mint state (w); 4 vault (w); 5 vault authority; 6
    /// ledger (w); 7 destination token account (w); 8 token program; 9 the
    /// instructions sysvar; 10 system program.
    Release {
        recipient: [u8; 32],
        outbound_total_after: u64,
        amount: u64,
    },
    /// Tag 4: replaces the attester set and bumps `set_version`, so
    /// signatures for the old set stop working.
    ///
    /// Accounts: 0 authority (s); 1 config (w).
    SetAttesters {
        attesters: Vec<Attester>,
        threshold: u32,
    },
    /// Tag 5: one staker's entitlement in a registered mint (the first entry
    /// fixes the carryover mint), before `Seal` only, one per owner.
    /// `staked` (at most `amount`) arrives staked on the L1. `unbond_ts` (0
    /// without stake) keeps a Solana unstake's timer.
    ///
    /// Accounts: 0 authority (s); 1 payer (s, w); 2 config (w); 3 mint state;
    /// 4 entry (w, PDA `["entry", owner]`); 5 system program.
    AddEntry {
        owner: [u8; 32],
        amount: u64,
        staked: u64,
        unbond_ts: u64,
    },
    /// Tag 6: fixes the entries. Refused unless the vault's amount covers
    /// its deposits outstanding (`deposited_total - released_total`) plus
    /// `entitled_total`.
    ///
    /// Accounts: 0 authority (s); 1 config (w); 2 the carryover mint's state;
    /// 3 its vault.
    Seal,
    /// Tag 7: the entry's owner moves it to the L1 account `recipient`: the
    /// recipient's ledger of the carryover mint gets `deposited += amount`,
    /// `staked += staked` and the entry's `unbond_ts` (if it has stake).
    /// Logs `ACRYCLM1` (see [`CLAIM_EVENT`]).
    ///
    /// Accounts: 0 owner (s); 1 payer (s, w; the ledger's rent if it is new);
    /// 2 config (w); 3 entry (w, PDA `["entry", owner]`); 4 the carryover
    /// mint's state (w); 5 ledger (w, PDA `["ledger", mint, recipient]`); 6
    /// system program.
    Claim { recipient: [u8; 32] },
}

/// The last tag; data starting above it is Status.
pub const LAST_TAG: u8 = 7;

pub const CONFIG_SEED: &[u8] = b"config";
pub const MINT_STATE_SEED: &[u8] = b"mint-state";
pub const VAULT_SEED: &[u8] = b"vault";
/// Every vault's owner: v1's PDA, which owns the AMBA vault.
pub const VAULT_AUTHORITY_SEED: &[u8] = b"carryover";
pub const LEDGER_SEED: &[u8] = b"ledger";
pub const ENTRY_SEED: &[u8] = b"entry";

/// Status's return data: v1's, byte for byte (620 bytes, as v1 returns it
/// on mainnet; the integration tests compare them). It holds:
/// - `AMBACRY1`;
/// - the 32-byte key v1 named first, the mint, the vault;
/// - the vault's total at the drain (u64 LE, withheld fees included);
/// - a u32 count (9), then that many records of (Solana owner, staked atoms,
///   the stake pool's reward-stream atoms, the Earn vault's AMBA-reward
///   atoms), each a 32-byte key and three u64 LE.
///
/// It is the drain's own account of who was owed what.
// In this public tree v1_status.bin is a made-up stand-in in the same format (made-up keys from a fixed seed,
// made-up amounts), so that the crate compiles; it holds no real holder's key or balance. The deployed program
// is built with the real snapshot (mainnet v1's return data), which stays private.
pub const V1_STATUS: &[u8] = include_bytes!("v1_status.bin");
pub const STATUS_MAGIC: &[u8; 8] = b"AMBACRY1";
/// The first field of a Claim's `sol_log_data`, then: owner, recipient,
/// amount, staked, unbond_ts, the ledger's new deposited and new staked
/// (u64s LE).
pub const CLAIM_EVENT: &[u8; 8] = b"ACRYCLM1";

/// The domain the attesters sign under (`amoeba_bridge`'s).
pub const RELEASE_DOMAIN: &[u8] = b"amoeba/bridge/release/v1";
/// `RELEASE_DOMAIN || program || mint || recipient || outbound_total_after ||
/// amount || destination || set_version`.
pub const RELEASE_MESSAGE_LEN: usize = 24 + 32 + 32 + 32 + 8 + 8 + 32 + 8;

/// The exact bytes the attesters sign for a release.
pub fn release_message(
    program_id: &Pubkey,
    mint: &Pubkey,
    recipient: &[u8; 32],
    outbound_total_after: u64,
    amount: u64,
    destination: &Pubkey,
    set_version: u64,
) -> [u8; RELEASE_MESSAGE_LEN] {
    let mut m = [0u8; RELEASE_MESSAGE_LEN];
    let mut at = 0;
    for part in [
        RELEASE_DOMAIN,
        program_id.as_ref(),
        mint.as_ref(),
        recipient,
        &outbound_total_after.to_le_bytes(),
        &amount.to_le_bytes(),
        destination.as_ref(),
        &set_version.to_le_bytes(),
    ] {
        m[at..at + part.len()].copy_from_slice(part);
        at += part.len();
    }
    m
}

pub fn config_address(program_id: &Pubkey) -> (Pubkey, u8) {
    Pubkey::find_program_address(&[CONFIG_SEED], program_id)
}

pub fn mint_state_address(program_id: &Pubkey, mint: &Pubkey) -> (Pubkey, u8) {
    Pubkey::find_program_address(&[MINT_STATE_SEED, mint.as_ref()], program_id)
}

pub fn vault_address(program_id: &Pubkey, mint: &Pubkey) -> (Pubkey, u8) {
    Pubkey::find_program_address(&[VAULT_SEED, mint.as_ref()], program_id)
}

pub fn vault_authority_address(program_id: &Pubkey) -> (Pubkey, u8) {
    Pubkey::find_program_address(&[VAULT_AUTHORITY_SEED], program_id)
}

pub fn ledger_address(program_id: &Pubkey, mint: &Pubkey, recipient: &[u8; 32]) -> (Pubkey, u8) {
    Pubkey::find_program_address(&[LEDGER_SEED, mint.as_ref(), recipient], program_id)
}

pub fn entry_address(program_id: &Pubkey, owner: &Pubkey) -> (Pubkey, u8) {
    Pubkey::find_program_address(&[ENTRY_SEED, owner.as_ref()], program_id)
}

/// The loader-v3 ProgramData address of a program.
pub fn program_data_address(program_id: &Pubkey) -> Pubkey {
    Pubkey::find_program_address(
        &[program_id.as_ref()],
        &solana_sdk_ids::bpf_loader_upgradeable::id(),
    )
    .0
}

fn data(ix: &BridgeInstruction) -> Vec<u8> {
    ix.try_to_vec().expect("borsh")
}

pub mod instruction {
    //! Client builders for the instructions.
    use super::*;

    const SYSTEM: Pubkey = solana_sdk_ids::system_program::ID;

    pub fn initialize(
        program_id: &Pubkey,
        payer: &Pubkey,
        upgrade_authority: &Pubkey,
        authority: &Pubkey,
        attesters: Vec<Attester>,
        threshold: u32,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new(*payer, true),
                AccountMeta::new_readonly(*upgrade_authority, true),
                AccountMeta::new(config_address(program_id).0, false),
                AccountMeta::new_readonly(program_data_address(program_id), false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: data(&BridgeInstruction::Initialize {
                authority: authority.to_bytes(),
                attesters,
                threshold,
            }),
        }
    }

    /// `vault`: `None` creates it at `["vault", mint]`; `Some` adopts it.
    pub fn register_mint(
        program_id: &Pubkey,
        authority: &Pubkey,
        payer: &Pubkey,
        mint: &Pubkey,
        token_program: &Pubkey,
        vault: Option<&Pubkey>,
    ) -> Instruction {
        let vault = vault
            .copied()
            .unwrap_or_else(|| vault_address(program_id, mint).0);
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new_readonly(*authority, true),
                AccountMeta::new(*payer, true),
                AccountMeta::new_readonly(config_address(program_id).0, false),
                AccountMeta::new_readonly(*mint, false),
                AccountMeta::new(mint_state_address(program_id, mint).0, false),
                AccountMeta::new(vault, false),
                AccountMeta::new_readonly(vault_authority_address(program_id).0, false),
                AccountMeta::new_readonly(*token_program, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: data(&BridgeInstruction::RegisterMint),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deposit(
        program_id: &Pubkey,
        depositor: &Pubkey,
        depositor_token: &Pubkey,
        mint: &Pubkey,
        vault: &Pubkey,
        token_program: &Pubkey,
        recipient: &[u8; 32],
        amount: u64,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new(*depositor, true),
                AccountMeta::new(*depositor_token, false),
                AccountMeta::new_readonly(*mint, false),
                AccountMeta::new(mint_state_address(program_id, mint).0, false),
                AccountMeta::new(*vault, false),
                AccountMeta::new(ledger_address(program_id, mint, recipient).0, false),
                AccountMeta::new_readonly(*token_program, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: data(&BridgeInstruction::Deposit {
                recipient: *recipient,
                amount,
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn release(
        program_id: &Pubkey,
        payer: &Pubkey,
        mint: &Pubkey,
        vault: &Pubkey,
        token_program: &Pubkey,
        recipient: &[u8; 32],
        outbound_total_after: u64,
        amount: u64,
        destination: &Pubkey,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new(*payer, true),
                AccountMeta::new_readonly(config_address(program_id).0, false),
                AccountMeta::new_readonly(*mint, false),
                AccountMeta::new(mint_state_address(program_id, mint).0, false),
                AccountMeta::new(*vault, false),
                AccountMeta::new_readonly(vault_authority_address(program_id).0, false),
                AccountMeta::new(ledger_address(program_id, mint, recipient).0, false),
                AccountMeta::new(*destination, false),
                AccountMeta::new_readonly(*token_program, false),
                AccountMeta::new_readonly(solana_program::sysvar::instructions::ID, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: data(&BridgeInstruction::Release {
                recipient: *recipient,
                outbound_total_after,
                amount,
            }),
        }
    }

    pub fn set_attesters(
        program_id: &Pubkey,
        authority: &Pubkey,
        attesters: Vec<Attester>,
        threshold: u32,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new_readonly(*authority, true),
                AccountMeta::new(config_address(program_id).0, false),
            ],
            data: data(&BridgeInstruction::SetAttesters {
                attesters,
                threshold,
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_entry(
        program_id: &Pubkey,
        authority: &Pubkey,
        payer: &Pubkey,
        mint: &Pubkey,
        owner: &Pubkey,
        amount: u64,
        staked: u64,
        unbond_ts: u64,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new_readonly(*authority, true),
                AccountMeta::new(*payer, true),
                AccountMeta::new(config_address(program_id).0, false),
                AccountMeta::new_readonly(mint_state_address(program_id, mint).0, false),
                AccountMeta::new(entry_address(program_id, owner).0, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: data(&BridgeInstruction::AddEntry {
                owner: owner.to_bytes(),
                amount,
                staked,
                unbond_ts,
            }),
        }
    }

    pub fn seal(
        program_id: &Pubkey,
        authority: &Pubkey,
        mint: &Pubkey,
        vault: &Pubkey,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new_readonly(*authority, true),
                AccountMeta::new(config_address(program_id).0, false),
                AccountMeta::new_readonly(mint_state_address(program_id, mint).0, false),
                AccountMeta::new_readonly(*vault, false),
            ],
            data: data(&BridgeInstruction::Seal),
        }
    }

    pub fn claim(
        program_id: &Pubkey,
        owner: &Pubkey,
        payer: &Pubkey,
        mint: &Pubkey,
        recipient: &[u8; 32],
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new_readonly(*owner, true),
                AccountMeta::new(*payer, true),
                AccountMeta::new(config_address(program_id).0, false),
                AccountMeta::new(entry_address(program_id, owner).0, false),
                AccountMeta::new(mint_state_address(program_id, mint).0, false),
                AccountMeta::new(ledger_address(program_id, mint, recipient).0, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: data(&BridgeInstruction::Claim {
                recipient: *recipient,
            }),
        }
    }

    /// Status: no accounts, no data (v1's own call, one account and `[0]`,
    /// gets the same answer).
    pub fn status(program_id: &Pubkey) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![],
            data: vec![],
        }
    }
}

#[cfg(not(feature = "no-entrypoint"))]
solana_program::entrypoint!(entry);

#[cfg(not(feature = "no-entrypoint"))]
fn entry(
    program_id: &Pubkey,
    accounts: &[solana_program::account_info::AccountInfo],
    data: &[u8],
) -> solana_program::entrypoint::ProgramResult {
    processor::process(program_id, accounts, data)
}
