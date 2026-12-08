//! Amoeba bridge (`amoeba_bridge`): Solana custody of USDC and AMBA that backs
//! the Amoeba L1 1:1 (`tensor/release/docs/bridge.md`).
//!
//! One vault per registered mint holds every deposited unit. For each mint
//! and L1 account (`recipient`, 32 bytes) a [`state::Ledger`] keeps two
//! counters that only grow: `deposited` (every unit ever paid in for the
//! account) and `released` (every unit ever paid out for it). The L1 credits
//! the difference of `deposited` to what it already imported; a release pays
//! exactly the step from `released` to the attested `outbound_total_after`,
//! so a repeated, late or replayed message pays nothing twice.
//!
//! For every mint: vault balance = `deposited_total - released_total` = the
//! sum over its ledgers of `deposited - released`.
//!
//! Not audited. Tested in LiteSVM only; never deployed without the owner.
pub mod processor;
pub mod state;

use borsh::{BorshDeserialize, BorshSerialize};
use solana_program::{
    instruction::{AccountMeta, Instruction},
    program_error::ProgramError,
    pubkey::Pubkey,
};

/// Custom error codes are `ERROR_BASE + BridgeError`, apart from the token
/// programs' own small codes that a failed transfer returns.
pub const ERROR_BASE: u32 = 0xB000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BridgeError {
    InvalidInstruction = 1,
    /// An account is not the one this instruction needs (address, owner,
    /// kind, program id or state).
    InvalidAccount,
    /// A required signature is missing, or the signer is not the authority.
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
    /// The vault holds less than the release.
    InsufficientVault,
    /// A token account check failed (state, owner, balance after a move).
    Custody,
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

#[derive(BorshSerialize, BorshDeserialize, Clone, Debug, PartialEq, Eq)]
pub enum BridgeInstruction {
    /// Creates the config, once. The program's upgrade authority signs (its
    /// loader-v3 ProgramData names it), so nobody else can take the bridge
    /// between deploy and initialize.
    ///
    /// Accounts: 0 payer (s, w); 1 upgrade authority (s); 2 config (w, PDA
    /// `["config"]`); 3 the program's ProgramData; 4 system program.
    Initialize {
        authority: [u8; 32],
        attesters: Vec<Attester>,
        threshold: u32,
    },
    /// Registers a mint: its state and vault. Classic SPL Token or Token-2022.
    ///
    /// Accounts: 0 authority (s); 1 payer (s, w); 2 config; 3 mint; 4 mint
    /// state (w, PDA `["mint-state", mint]`); 5 vault (w, PDA `["vault", mint]`);
    /// 6 vault authority (PDA `["vault-authority"]`); 7 the mint's token
    /// program; 8 system program.
    RegisterMint,
    /// Pays `amount` from the depositor's token account into the vault and
    /// counts what arrives for `recipient`. Anyone may deposit for anyone.
    ///
    /// Accounts: 0 depositor (s, w; pays the ledger's rent); 1 depositor's
    /// token account (w); 2 mint; 3 mint state (w); 4 vault (w); 5 ledger (w,
    /// PDA `["ledger", mint, recipient]`; created on first use); 6 token
    /// program; 7 system program.
    Deposit { recipient: [u8; 32], amount: u64 },
    /// Pays `amount` from the vault to the destination, as the attesters
    /// signed it ([`release_message`]), in Ed25519 signature-verify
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
    /// Replaces the attester set and bumps `set_version`, so signatures for
    /// the old set stop working.
    ///
    /// Accounts: 0 authority (s); 1 config (w).
    SetAttesters {
        attesters: Vec<Attester>,
        threshold: u32,
    },
}

pub const CONFIG_SEED: &[u8] = b"config";
pub const MINT_STATE_SEED: &[u8] = b"mint-state";
pub const VAULT_SEED: &[u8] = b"vault";
pub const VAULT_AUTHORITY_SEED: &[u8] = b"vault-authority";
pub const LEDGER_SEED: &[u8] = b"ledger";

/// The domain the attesters sign under.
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
                AccountMeta::new_readonly(solana_system_interface::program::ID, false),
            ],
            data: data(&BridgeInstruction::Initialize {
                authority: authority.to_bytes(),
                attesters,
                threshold,
            }),
        }
    }

    pub fn register_mint(
        program_id: &Pubkey,
        authority: &Pubkey,
        payer: &Pubkey,
        mint: &Pubkey,
        token_program: &Pubkey,
    ) -> Instruction {
        Instruction {
            program_id: *program_id,
            accounts: vec![
                AccountMeta::new_readonly(*authority, true),
                AccountMeta::new(*payer, true),
                AccountMeta::new_readonly(config_address(program_id).0, false),
                AccountMeta::new_readonly(*mint, false),
                AccountMeta::new(mint_state_address(program_id, mint).0, false),
                AccountMeta::new(vault_address(program_id, mint).0, false),
                AccountMeta::new_readonly(vault_authority_address(program_id).0, false),
                AccountMeta::new_readonly(*token_program, false),
                AccountMeta::new_readonly(solana_system_interface::program::ID, false),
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
                AccountMeta::new(vault_address(program_id, mint).0, false),
                AccountMeta::new(ledger_address(program_id, mint, recipient).0, false),
                AccountMeta::new_readonly(*token_program, false),
                AccountMeta::new_readonly(solana_system_interface::program::ID, false),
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
                AccountMeta::new(vault_address(program_id, mint).0, false),
                AccountMeta::new_readonly(vault_authority_address(program_id).0, false),
                AccountMeta::new(ledger_address(program_id, mint, recipient).0, false),
                AccountMeta::new(*destination, false),
                AccountMeta::new_readonly(*token_program, false),
                AccountMeta::new_readonly(solana_program::sysvar::instructions::ID, false),
                AccountMeta::new_readonly(solana_system_interface::program::ID, false),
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
