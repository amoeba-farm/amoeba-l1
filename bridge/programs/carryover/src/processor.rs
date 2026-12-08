//! The instructions (see [`crate::BridgeInstruction`] for their accounts).
//! Tags 0 to 4 are `amoeba_bridge`'s processor, with `["carryover"]` as every
//! vault's owner and an adoptable vault in RegisterMint. Tags 5 to 7 are the
//! carryover's.
use crate::{
    release_message,
    state::{
        self, check_set, read_config, write_config, Carry, Config, Entry, Ledger, MintState,
        CONFIG_LEN, ENTRY_LEN, KIND_CONFIG, KIND_ENTRY, KIND_LEDGER, KIND_MINT_STATE, LEDGER_LEN,
        MINT_STATE_LEN,
    },
    Attester, BridgeError as E, BridgeInstruction, CLAIM_EVENT, CONFIG_SEED, ENTRY_SEED, LAST_TAG,
    LEDGER_SEED, MINT_STATE_SEED, VAULT_AUTHORITY_SEED, VAULT_SEED,
};
use borsh::BorshDeserialize;
use solana_program::{
    account_info::AccountInfo,
    entrypoint::ProgramResult,
    instruction::{AccountMeta, Instruction},
    log::sol_log_data,
    program::{get_return_data, invoke, invoke_signed, set_return_data},
    program_error::ProgramError,
    program_pack::Pack,
    pubkey::Pubkey,
    rent::Rent,
    sysvar::{instructions as ix_sysvar, Sysvar},
};

type R<T> = Result<T, ProgramError>;

/// SPL Token-2022 (AMBA is a Token-2022 mint with a transfer fee).
pub const TOKEN_2022: Pubkey =
    solana_program::pubkey!("TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb");
/// Token-2022's account-type byte after the base layout of an extended
/// account (`AccountType::Mint`, `AccountType::Account`).
const TYPE_MINT: u8 = 1;
const TYPE_ACCOUNT: u8 = 2;

pub fn process(program_id: &Pubkey, accounts: &[AccountInfo], data: &[u8]) -> ProgramResult {
    match data {
        // v1's status call (one account, data [0]), empty data, or an
        // unknown tag.
        [] | [0] => return status(),
        [tag, ..] if *tag > LAST_TAG => return status(),
        _ => {}
    }
    let ix = BridgeInstruction::try_from_slice(data).map_err(|_| E::InvalidInstruction)?;
    match ix {
        BridgeInstruction::Initialize {
            authority,
            attesters,
            threshold,
        } => initialize(program_id, accounts, authority, attesters, threshold),
        BridgeInstruction::RegisterMint => register_mint(program_id, accounts),
        BridgeInstruction::Deposit { recipient, amount } => {
            deposit(program_id, accounts, recipient, amount)
        }
        BridgeInstruction::Release {
            recipient,
            outbound_total_after,
            amount,
        } => release(
            program_id,
            accounts,
            recipient,
            outbound_total_after,
            amount,
        ),
        BridgeInstruction::SetAttesters {
            attesters,
            threshold,
        } => set_attesters(program_id, accounts, attesters, threshold),
        BridgeInstruction::AddEntry {
            owner,
            amount,
            staked,
            unbond_ts,
        } => add_entry(program_id, accounts, owner, amount, staked, unbond_ts),
        BridgeInstruction::Seal => seal(program_id, accounts),
        BridgeInstruction::Claim { recipient } => claim(program_id, accounts, recipient),
    }
}

/// v1's only answer, byte for byte: its return data (`crate::V1_STATUS`).
fn status() -> ProgramResult {
    set_return_data(crate::V1_STATUS);
    Ok(())
}

// ---------------------------------------------------------------- the bridge

fn initialize(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    authority: [u8; 32],
    attesters: Vec<Attester>,
    threshold: u32,
) -> ProgramResult {
    let [payer, upgrade_authority, config, program_data, system, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    need_signer(upgrade_authority)?;
    // The upgrade authority the program's ProgramData names (loader v3:
    // tag 3, slot, Some(authority)).
    if *program_data.key != crate::program_data_address(program_id)
        || *program_data.owner != solana_sdk_ids::bpf_loader_upgradeable::id()
    {
        return Err(E::InvalidAccount.into());
    }
    {
        let d = program_data.try_borrow_data()?;
        if d.len() < 45 || d[..4] != 3u32.to_le_bytes() {
            return Err(E::InvalidAccount.into());
        }
        if d[12] != 1 || d[13..45] != upgrade_authority.key.to_bytes() {
            return Err(E::Unauthorized.into());
        }
    }
    let (address, bump) = crate::config_address(program_id);
    if *config.key != address {
        return Err(E::InvalidAccount.into());
    }
    if *config.owner == *program_id {
        return Err(E::AlreadyInitialized.into());
    }
    check_set(&attesters, threshold)?;
    let vault_authority_bump = crate::vault_authority_address(program_id).1;
    create_pda(
        payer,
        config,
        system,
        CONFIG_LEN,
        program_id,
        &[CONFIG_SEED, &[bump]],
    )?;
    let c = Config {
        kind: KIND_CONFIG,
        bump,
        vault_authority_bump,
        authority,
        set_version: 0,
        threshold,
        attesters,
    };
    write_config(&c, &Carry::default(), &mut config.try_borrow_mut_data()?)
}

fn register_mint(program_id: &Pubkey, accounts: &[AccountInfo]) -> ProgramResult {
    let [authority, payer, config_info, mint, mint_state, vault, vault_authority, token_program, system, ..] =
        accounts
    else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    let (config, _) = load_config(program_id, config_info)?;
    need_authority(&config, authority)?;
    if !is_token_program(token_program.key) || mint.owner != token_program.key {
        return Err(E::WrongTokenProgram.into());
    }
    let decimals = mint_decimals(mint)?;
    check_vault_authority(program_id, &config, vault_authority)?;
    let (state_address, bump) = crate::mint_state_address(program_id, mint.key);
    if *mint_state.key != state_address {
        return Err(E::InvalidAccount.into());
    }
    if *mint_state.owner == *program_id {
        return Err(E::AlreadyRegistered.into());
    }
    let (vault_address, vault_bump) = crate::vault_address(program_id, mint.key);
    let vault_bump = if *vault.key == vault_address {
        if *vault.owner == *token_program.key {
            return Err(E::AlreadyRegistered.into());
        }
        create_vault(
            mint,
            vault,
            vault_authority,
            token_program,
            payer,
            system,
            vault_bump,
        )?;
        vault_bump
    } else {
        // Adopted as it is: a token account of the mint that ["carryover"]
        // owns and nobody else can move or close.
        if *vault.owner != *token_program.key {
            return Err(E::Custody.into());
        }
        let v = token_account(vault)?;
        if v.mint != *mint.key {
            return Err(E::WrongMint.into());
        }
        if v.owner != *vault_authority.key
            || v.delegate.is_some()
            || v.close_authority.is_some()
            || v.state != spl_token::state::AccountState::Initialized
        {
            return Err(E::Custody.into());
        }
        0
    };
    create_pda(
        payer,
        mint_state,
        system,
        MINT_STATE_LEN,
        program_id,
        &[MINT_STATE_SEED, mint.key.as_ref(), &[bump]],
    )?;
    let s = MintState {
        kind: KIND_MINT_STATE,
        bump,
        vault_bump,
        decimals,
        mint: mint.key.to_bytes(),
        token_program: token_program.key.to_bytes(),
        vault: vault.key.to_bytes(),
        deposited_total: 0,
        released_total: 0,
    };
    state::write(&s, &mut mint_state.try_borrow_mut_data()?)
}

/// A token account at `["vault", mint]`, of the size the mint's token program
/// asks for (Token-2022 mints may need extensions in it), owned by the vault
/// authority.
fn create_vault<'a>(
    mint: &AccountInfo<'a>,
    vault: &AccountInfo<'a>,
    vault_authority: &AccountInfo<'a>,
    token_program: &AccountInfo<'a>,
    payer: &AccountInfo<'a>,
    system: &AccountInfo<'a>,
    vault_bump: u8,
) -> ProgramResult {
    invoke(
        &Instruction {
            program_id: *token_program.key,
            accounts: vec![AccountMeta::new_readonly(*mint.key, false)],
            data: vec![21], // GetAccountDataSize, no extra extensions
        },
        &[mint.clone(), token_program.clone()],
    )?;
    let size = match get_return_data() {
        Some((from, d)) if from == *token_program.key && d.len() == 8 => {
            u64::from_le_bytes(d[..8].try_into().unwrap())
        }
        _ => return Err(E::WrongTokenProgram.into()),
    };
    let size = usize::try_from(size).map_err(|_| E::Overflow)?;
    create_pda(
        payer,
        vault,
        system,
        size,
        token_program.key,
        &[VAULT_SEED, mint.key.as_ref(), &[vault_bump]],
    )?;
    let mut init = Vec::with_capacity(33);
    init.push(18); // InitializeAccount3 { owner }
    init.extend_from_slice(vault_authority.key.as_ref());
    invoke(
        &Instruction {
            program_id: *token_program.key,
            accounts: vec![
                AccountMeta::new(*vault.key, false),
                AccountMeta::new_readonly(*mint.key, false),
            ],
            data: init,
        },
        &[vault.clone(), mint.clone(), token_program.clone()],
    )
}

fn deposit(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    recipient: [u8; 32],
    amount: u64,
) -> ProgramResult {
    let [depositor, depositor_token, mint, mint_state, vault, ledger_info, token_program, system, ..] =
        accounts
    else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    need_signer(depositor)?;
    if amount == 0 {
        return Err(E::ZeroAmount.into());
    }
    let mut s = load_mint_state(program_id, mint_state, mint, vault, token_program)?;
    let mut ledger = load_or_create_ledger(
        program_id,
        ledger_info,
        mint.key,
        &recipient,
        depositor,
        system,
    )?;
    // Count what arrives: a Token-2022 transfer fee comes out of it.
    let before = token_account(vault)?.amount;
    transfer_checked(
        token_program,
        depositor_token,
        mint,
        vault,
        depositor,
        amount,
        s.decimals,
        &[],
    )?;
    let received = token_account(vault)?
        .amount
        .checked_sub(before)
        .ok_or(E::Custody)?;
    if received == 0 {
        return Err(E::ZeroAmount.into());
    }
    ledger.deposited = ledger.deposited.checked_add(received).ok_or(E::Overflow)?;
    s.deposited_total = s.deposited_total.checked_add(received).ok_or(E::Overflow)?;
    state::write(&ledger, &mut ledger_info.try_borrow_mut_data()?)?;
    state::write(&s, &mut mint_state.try_borrow_mut_data()?)
}

fn release(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    recipient: [u8; 32],
    outbound_total_after: u64,
    amount: u64,
) -> ProgramResult {
    let [payer, config_info, mint, mint_state, vault, vault_authority, ledger_info, destination, token_program, instructions, system, ..] =
        accounts
    else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    if amount == 0 {
        return Err(E::ZeroAmount.into());
    }
    let (config, carry) = load_config(program_id, config_info)?;
    let mut s = load_mint_state(program_id, mint_state, mint, vault, token_program)?;
    check_vault_authority(program_id, &config, vault_authority)?;
    if destination.key == vault.key || destination.owner != token_program.key {
        return Err(E::InvalidAccount.into());
    }
    if token_account(destination)?.mint != *mint.key {
        return Err(E::WrongMint.into());
    }
    // The attesters' signatures on exactly this release.
    let message = release_message(
        program_id,
        mint.key,
        &recipient,
        outbound_total_after,
        amount,
        destination.key,
        config.set_version,
    );
    let weight = attested_weight(instructions, &message, &config.attesters)?;
    if weight < config.threshold {
        return Err(E::InsufficientWeight.into());
    }
    // In order and exactly once: this release is the step from `released`.
    let mut ledger =
        load_or_create_ledger(program_id, ledger_info, mint.key, &recipient, payer, system)?;
    if outbound_total_after.checked_sub(amount) != Some(ledger.released) {
        return Err(E::OutOfOrder.into());
    }
    let before = token_account(vault)?.amount;
    let held = s
        .deposited_total
        .checked_sub(s.released_total)
        .ok_or(E::Custody)?;
    if before < amount || held < amount {
        return Err(E::InsufficientVault.into());
    }
    transfer_checked(
        token_program,
        vault,
        mint,
        destination,
        vault_authority,
        amount,
        s.decimals,
        &[VAULT_AUTHORITY_SEED, &[config.vault_authority_bump]],
    )?;
    let after = token_account(vault)?.amount;
    // The vault paid exactly `amount`, and still holds what it owes: the
    // deposits outstanding and, for the sealed carryover mint, the
    // unclaimed entries.
    let owed = (held - amount)
        .checked_add(unclaimed(&carry, &s))
        .ok_or(E::Overflow)?;
    if before - amount != after || after < owed {
        return Err(E::Custody.into());
    }
    ledger.released = outbound_total_after;
    s.released_total = s.released_total.checked_add(amount).ok_or(E::Overflow)?;
    state::write(&ledger, &mut ledger_info.try_borrow_mut_data()?)?;
    state::write(&s, &mut mint_state.try_borrow_mut_data()?)
}

fn set_attesters(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    attesters: Vec<Attester>,
    threshold: u32,
) -> ProgramResult {
    let [authority, config_info, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    let (mut config, carry) = load_config(program_id, config_info)?;
    need_authority(&config, authority)?;
    check_set(&attesters, threshold)?;
    config.attesters = attesters;
    config.threshold = threshold;
    config.set_version = config.set_version.checked_add(1).ok_or(E::Overflow)?;
    write_config(&config, &carry, &mut config_info.try_borrow_mut_data()?)
}

// ---------------------------------------------------------------- the carryover

/// The sealed carryover mint's unclaimed entries; 0 for any other mint.
fn unclaimed(carry: &Carry, s: &MintState) -> u64 {
    if carry.sealed != 0 && carry.mint == s.mint {
        carry.entitled_total.saturating_sub(carry.claimed_total)
    } else {
        0
    }
}

fn add_entry(
    program_id: &Pubkey,
    accounts: &[AccountInfo],
    owner: [u8; 32],
    amount: u64,
    staked: u64,
    unbond_ts: u64,
) -> ProgramResult {
    let [authority, payer, config_info, mint_state, entry, system, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    let (config, mut carry) = load_config(program_id, config_info)?;
    need_authority(&config, authority)?;
    if carry.sealed != 0 {
        return Err(E::Sealed.into());
    }
    if amount == 0 {
        return Err(E::ZeroAmount.into());
    }
    if staked > amount || (staked == 0 && unbond_ts != 0) {
        return Err(E::BadEntry.into());
    }
    // A registered mint; the first entry's for all of them.
    let s = load_mint_state_only(program_id, mint_state)?;
    if carry.mint == [0; 32] {
        carry.mint = s.mint;
    } else if carry.mint != s.mint {
        return Err(E::NoEntries.into());
    }
    let (address, bump) = crate::entry_address(program_id, &Pubkey::new_from_array(owner));
    if *entry.key != address {
        return Err(E::InvalidAccount.into());
    }
    if *entry.owner == *program_id {
        return Err(E::EntryExists.into());
    }
    carry.entries = carry.entries.checked_add(1).ok_or(E::Overflow)?;
    carry.entitled_total = carry
        .entitled_total
        .checked_add(amount)
        .ok_or(E::Overflow)?;
    create_pda(
        payer,
        entry,
        system,
        ENTRY_LEN,
        program_id,
        &[ENTRY_SEED, &owner, &[bump]],
    )?;
    let e = Entry {
        kind: KIND_ENTRY,
        bump,
        owner,
        amount,
        staked,
        unbond_ts,
        recipient: [0; 32],
    };
    state::write(&e, &mut entry.try_borrow_mut_data()?)?;
    write_config(&config, &carry, &mut config_info.try_borrow_mut_data()?)
}

fn seal(program_id: &Pubkey, accounts: &[AccountInfo]) -> ProgramResult {
    let [authority, config_info, mint_state, vault, ..] = accounts else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    let (config, mut carry) = load_config(program_id, config_info)?;
    need_authority(&config, authority)?;
    if carry.sealed != 0 {
        return Err(E::Sealed.into());
    }
    if carry.entries == 0 {
        return Err(E::NoEntries.into());
    }
    let s = load_mint_state_only(program_id, mint_state)?;
    if s.mint != carry.mint || s.vault != vault.key.to_bytes() {
        return Err(E::InvalidAccount.into());
    }
    let need = s
        .deposited_total
        .checked_sub(s.released_total)
        .ok_or(E::Custody)?
        .checked_add(carry.entitled_total)
        .ok_or(E::Overflow)?;
    if token_account(vault)?.amount < need {
        return Err(E::VaultShort.into());
    }
    carry.sealed = 1;
    write_config(&config, &carry, &mut config_info.try_borrow_mut_data()?)
}

fn claim(program_id: &Pubkey, accounts: &[AccountInfo], recipient: [u8; 32]) -> ProgramResult {
    let [owner, payer, config_info, entry_info, mint_state, ledger_info, system, ..] = accounts
    else {
        return Err(ProgramError::NotEnoughAccountKeys);
    };
    need_signer(owner)?;
    let (config, mut carry) = load_config(program_id, config_info)?;
    if carry.sealed == 0 {
        return Err(E::NotSealed.into());
    }
    if recipient == [0; 32] {
        return Err(E::ZeroRecipient.into());
    }
    let mut entry = load_entry(program_id, entry_info)?;
    if entry.owner != owner.key.to_bytes() {
        return Err(E::Unauthorized.into());
    }
    if entry.recipient != [0; 32] {
        return Err(E::AlreadyClaimed.into());
    }
    let mut s = load_mint_state_only(program_id, mint_state)?;
    if s.mint != carry.mint {
        return Err(E::InvalidAccount.into());
    }
    let mint = Pubkey::new_from_array(s.mint);
    let mut ledger =
        load_or_create_ledger(program_id, ledger_info, &mint, &recipient, payer, system)?;
    ledger.deposited = ledger
        .deposited
        .checked_add(entry.amount)
        .ok_or(E::Overflow)?;
    ledger.staked = ledger.staked.checked_add(entry.staked).ok_or(E::Overflow)?;
    if entry.staked > 0 {
        ledger.unbond_ts = entry.unbond_ts;
    }
    s.deposited_total = s
        .deposited_total
        .checked_add(entry.amount)
        .ok_or(E::Overflow)?;
    carry.claimed_total = carry
        .claimed_total
        .checked_add(entry.amount)
        .ok_or(E::Overflow)?;
    if carry.claimed_total > carry.entitled_total {
        return Err(E::Overflow.into());
    }
    entry.recipient = recipient;
    sol_log_data(&[
        CLAIM_EVENT,
        &entry.owner,
        &recipient,
        &entry.amount.to_le_bytes(),
        &entry.staked.to_le_bytes(),
        &entry.unbond_ts.to_le_bytes(),
        &ledger.deposited.to_le_bytes(),
        &ledger.staked.to_le_bytes(),
    ]);
    state::write(&entry, &mut entry_info.try_borrow_mut_data()?)?;
    state::write(&ledger, &mut ledger_info.try_borrow_mut_data()?)?;
    state::write(&s, &mut mint_state.try_borrow_mut_data()?)?;
    write_config(&config, &carry, &mut config_info.try_borrow_mut_data()?)
}

// ---------------------------------------------------------------- attestation
// As amoeba_bridge's processor.

/// The native Ed25519 signature-verify program.
pub const ED25519_PROGRAM: Pubkey = solana_sdk_ids::ed25519_program::ID;
const OFFSETS_START: usize = 2;
const OFFSETS_LEN: usize = 14;

/// The attesters' weight on `message`, from every Ed25519 signature-verify
/// instruction of this transaction (the instructions sysvar). The runtime
/// fails the whole transaction unless each of them verifies, so each
/// signature read here at the offsets that instruction gave was checked.
pub fn attested_weight(
    instructions: &AccountInfo,
    message: &[u8],
    attesters: &[Attester],
) -> R<u32> {
    if *instructions.key != ix_sysvar::ID {
        return Err(E::InvalidAccount.into());
    }
    let count = {
        let d = instructions.try_borrow_data()?;
        u16::from_le_bytes([
            *d.first().ok_or(E::InvalidAccount)?,
            *d.get(1).ok_or(E::InvalidAccount)?,
        ])
    };
    let mut tally = Tally::default();
    for i in 0..usize::from(count) {
        let ix = ix_sysvar::load_instruction_at_checked(i, instructions)?;
        if ix.program_id == ED25519_PROGRAM {
            tally.add(&ix.data, message, attesters)?;
        }
    }
    Ok(tally.weight)
}

/// The attesters counted so far (one bit each) and their weight.
#[derive(Default, Debug)]
pub struct Tally {
    pub seen: u32,
    pub weight: u32,
}

impl Tally {
    /// Counts the signatures of one Ed25519 signature-verify instruction's
    /// data. Every signature in it must be over `message`, with its
    /// signature, public key and message inside this same instruction's data
    /// (instruction index `u16::MAX`), by a distinct current attester.
    pub fn add(&mut self, data: &[u8], message: &[u8], attesters: &[Attester]) -> Result<(), E> {
        let bad = E::MalformedSignatureInstruction;
        let n = usize::from(*data.first().ok_or(bad)?);
        if n == 0 || data.len() < OFFSETS_START + n * OFFSETS_LEN {
            return Err(bad);
        }
        for i in 0..n {
            let o = &data[OFFSETS_START + i * OFFSETS_LEN..][..OFFSETS_LEN];
            let u = |k: usize| usize::from(u16::from_le_bytes([o[k], o[k + 1]]));
            let (sig_at, sig_ix, key_at, key_ix) = (u(0), u(2), u(4), u(6));
            let (msg_at, msg_len, msg_ix) = (u(8), u(10), u(12));
            let own = usize::from(u16::MAX);
            if sig_ix != own || key_ix != own || msg_ix != own {
                return Err(bad);
            }
            span(data, sig_at, 64).ok_or(bad)?;
            let key = span(data, key_at, 32).ok_or(bad)?;
            let signed = span(data, msg_at, msg_len).ok_or(bad)?;
            if signed != message {
                return Err(E::WrongMessage);
            }
            let at = attesters
                .iter()
                .position(|a| a.key[..] == *key)
                .ok_or(E::UnknownAttester)?;
            let bit = 1u32 << at;
            if self.seen & bit != 0 {
                return Err(E::AttesterCountedTwice);
            }
            self.seen |= bit;
            self.weight += u32::from(attesters[at].weight);
        }
        Ok(())
    }
}

fn span(data: &[u8], at: usize, len: usize) -> Option<&[u8]> {
    data.get(at..at.checked_add(len)?)
}

// ---------------------------------------------------------------- accounts

fn need_signer(info: &AccountInfo) -> ProgramResult {
    if !info.is_signer {
        return Err(E::Unauthorized.into());
    }
    Ok(())
}

fn need_authority(config: &Config, authority: &AccountInfo) -> ProgramResult {
    need_signer(authority)?;
    if authority.key.to_bytes() != config.authority {
        return Err(E::Unauthorized.into());
    }
    Ok(())
}

fn load_config(program_id: &Pubkey, info: &AccountInfo) -> R<(Config, Carry)> {
    if info.owner != program_id {
        return Err(E::InvalidAccount.into());
    }
    let (c, k) = read_config(&info.try_borrow_data()?)?;
    let address = Pubkey::create_program_address(&[CONFIG_SEED, &[c.bump]], program_id)
        .map_err(|_| E::InvalidAccount)?;
    if address != *info.key {
        return Err(E::InvalidAccount.into());
    }
    Ok((c, k))
}

fn check_vault_authority(
    program_id: &Pubkey,
    config: &Config,
    info: &AccountInfo,
) -> ProgramResult {
    let address = Pubkey::create_program_address(
        &[VAULT_AUTHORITY_SEED, &[config.vault_authority_bump]],
        program_id,
    )
    .map_err(|_| E::InvalidAccount)?;
    if address != *info.key {
        return Err(E::InvalidAccount.into());
    }
    Ok(())
}

/// A registered mint's state, at its own address.
fn load_mint_state_only(program_id: &Pubkey, info: &AccountInfo) -> R<MintState> {
    if info.owner != program_id {
        return Err(E::InvalidAccount.into());
    }
    let s: MintState = state::read(&info.try_borrow_data()?, KIND_MINT_STATE)?;
    let address =
        Pubkey::create_program_address(&[MINT_STATE_SEED, &s.mint, &[s.bump]], program_id)
            .map_err(|_| E::InvalidAccount)?;
    if address != *info.key {
        return Err(E::InvalidAccount.into());
    }
    Ok(s)
}

/// A registered mint's state, with its mint, vault and token program.
fn load_mint_state(
    program_id: &Pubkey,
    info: &AccountInfo,
    mint: &AccountInfo,
    vault: &AccountInfo,
    token_program: &AccountInfo,
) -> R<MintState> {
    let s = load_mint_state_only(program_id, info)?;
    if s.mint != mint.key.to_bytes() {
        return Err(E::InvalidAccount.into());
    }
    if s.vault != vault.key.to_bytes() || *vault.owner != *token_program.key {
        return Err(E::InvalidAccount.into());
    }
    if s.token_program != token_program.key.to_bytes() {
        return Err(E::WrongTokenProgram.into());
    }
    Ok(s)
}

fn load_entry(program_id: &Pubkey, info: &AccountInfo) -> R<Entry> {
    if info.owner != program_id {
        return Err(E::InvalidAccount.into());
    }
    let e: Entry = state::read(&info.try_borrow_data()?, KIND_ENTRY)?;
    let address = Pubkey::create_program_address(&[ENTRY_SEED, &e.owner, &[e.bump]], program_id)
        .map_err(|_| E::InvalidAccount)?;
    if address != *info.key {
        return Err(E::InvalidAccount.into());
    }
    Ok(e)
}

/// The ledger of (`mint`, `recipient`): loaded, or created with zero
/// counters (rent from `payer`).
fn load_or_create_ledger<'a>(
    program_id: &Pubkey,
    info: &AccountInfo<'a>,
    mint: &Pubkey,
    recipient: &[u8; 32],
    payer: &AccountInfo<'a>,
    system: &AccountInfo<'a>,
) -> R<Ledger> {
    if info.owner == program_id {
        let l: Ledger = state::read(&info.try_borrow_data()?, KIND_LEDGER)?;
        let address = Pubkey::create_program_address(
            &[LEDGER_SEED, mint.as_ref(), recipient, &[l.bump]],
            program_id,
        )
        .map_err(|_| E::InvalidAccount)?;
        if address != *info.key || l.mint != mint.to_bytes() || l.recipient != *recipient {
            return Err(E::InvalidAccount.into());
        }
        return Ok(l);
    }
    let (address, bump) = crate::ledger_address(program_id, mint, recipient);
    if address != *info.key {
        return Err(E::InvalidAccount.into());
    }
    create_pda(
        payer,
        info,
        system,
        LEDGER_LEN,
        program_id,
        &[LEDGER_SEED, mint.as_ref(), recipient, &[bump]],
    )?;
    Ok(Ledger {
        kind: KIND_LEDGER,
        bump,
        mint: mint.to_bytes(),
        recipient: *recipient,
        deposited: 0,
        released: 0,
        staked: 0,
        unbond_ts: 0,
    })
}

/// The system program and the four of its instructions used here, written
/// out (bincode: a u32 tag, then the fields; no serializer in the program).
const SYSTEM: Pubkey = solana_sdk_ids::system_program::ID;

fn system_ix(accounts: Vec<AccountMeta>, tag: u32, fields: &[&[u8]]) -> Instruction {
    let mut data = tag.to_le_bytes().to_vec();
    for f in fields {
        data.extend_from_slice(f);
    }
    Instruction {
        program_id: SYSTEM,
        accounts,
        data,
    }
}

/// Creates the PDA `account` (`seeds`) of `len` bytes owned by `owner`, rent
/// from `payer`. Lamports someone sent to the address first don't block it.
fn create_pda<'a>(
    payer: &AccountInfo<'a>,
    account: &AccountInfo<'a>,
    system: &AccountInfo<'a>,
    len: usize,
    owner: &Pubkey,
    seeds: &[&[u8]],
) -> ProgramResult {
    if *system.key != SYSTEM || *account.owner != SYSTEM || !account.data_is_empty() {
        return Err(E::InvalidAccount.into());
    }
    need_signer(payer)?;
    let need = Rent::get()?.minimum_balance(len);
    let have = account.lamports();
    let space = (len as u64).to_le_bytes();
    let (from, to) = (
        AccountMeta::new(*payer.key, true),
        AccountMeta::new(*account.key, true),
    );
    if have == 0 {
        // CreateAccount { lamports, space, owner }
        return invoke_signed(
            &system_ix(
                vec![from, to],
                0,
                &[&need.to_le_bytes(), &space, owner.as_ref()],
            ),
            &[payer.clone(), account.clone(), system.clone()],
            &[seeds],
        );
    }
    if have < need {
        // Transfer { lamports }
        invoke(
            &system_ix(
                vec![from, AccountMeta::new(*account.key, false)],
                2,
                &[&(need - have).to_le_bytes()],
            ),
            &[payer.clone(), account.clone(), system.clone()],
        )?;
    }
    // Allocate { space }, Assign { owner }
    invoke_signed(
        &system_ix(vec![to.clone()], 8, &[&space]),
        &[account.clone(), system.clone()],
        &[seeds],
    )?;
    invoke_signed(
        &system_ix(vec![to], 1, &[owner.as_ref()]),
        &[account.clone(), system.clone()],
        &[seeds],
    )
}

pub fn is_token_program(key: &Pubkey) -> bool {
    *key == spl_token::id() || *key == TOKEN_2022
}

/// A token account of either token program, by its base layout (a
/// Token-2022 account's extensions follow it).
fn token_account(info: &AccountInfo) -> R<spl_token::state::Account> {
    let base = spl_token::state::Account::LEN;
    let d = info.try_borrow_data()?;
    if !is_token_program(info.owner)
        || d.len() < base
        || (d.len() > base && d[base] != TYPE_ACCOUNT)
    {
        return Err(E::Custody.into());
    }
    let a = spl_token::state::Account::unpack_from_slice(&d[..base]).map_err(|_| E::Custody)?;
    if a.state == spl_token::state::AccountState::Uninitialized {
        return Err(E::Custody.into());
    }
    Ok(a)
}

/// A mint's decimals, either token program.
fn mint_decimals(info: &AccountInfo) -> R<u8> {
    let (base, account) = (spl_token::state::Mint::LEN, spl_token::state::Account::LEN);
    let d = info.try_borrow_data()?;
    if d.len() < base || (d.len() > base && (d.len() <= account || d[account] != TYPE_MINT)) {
        return Err(E::WrongMint.into());
    }
    let m = spl_token::state::Mint::unpack_from_slice(&d[..base]).map_err(|_| E::WrongMint)?;
    if !m.is_initialized {
        return Err(E::WrongMint.into());
    }
    Ok(m.decimals)
}

/// `TransferChecked` (12, the same in both token programs), signed by
/// `authority` (a PDA of this program when `seeds` is not empty).
#[allow(clippy::too_many_arguments)]
fn transfer_checked<'a>(
    token_program: &AccountInfo<'a>,
    from: &AccountInfo<'a>,
    mint: &AccountInfo<'a>,
    to: &AccountInfo<'a>,
    authority: &AccountInfo<'a>,
    amount: u64,
    decimals: u8,
    seeds: &[&[u8]],
) -> ProgramResult {
    let mut data = Vec::with_capacity(10);
    data.push(12);
    data.extend_from_slice(&amount.to_le_bytes());
    data.push(decimals);
    let ix = Instruction {
        program_id: *token_program.key,
        accounts: vec![
            AccountMeta::new(*from.key, false),
            AccountMeta::new_readonly(*mint.key, false),
            AccountMeta::new(*to.key, false),
            AccountMeta::new_readonly(*authority.key, true),
        ],
        data,
    };
    let infos = [
        from.clone(),
        mint.clone(),
        to.clone(),
        authority.clone(),
        token_program.clone(),
    ];
    if seeds.is_empty() {
        invoke(&ix, &infos)
    } else {
        invoke_signed(&ix, &infos, &[seeds])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MSG: &[u8] = b"the release message";

    fn set() -> Vec<Attester> {
        (1..=4u8)
            .map(|k| Attester {
                key: [k; 32],
                weight: u16::from(k),
            })
            .collect()
    }

    /// An Ed25519 instruction's data: one offsets entry per (key, message),
    /// with that entry's fields overridden by `patch` (entry, field, value).
    fn ed25519(entries: &[([u8; 32], &[u8])], patch: &[(usize, usize, u16)]) -> Vec<u8> {
        let n = entries.len();
        let mut d = vec![n as u8, 0];
        d.resize(OFFSETS_START + n * OFFSETS_LEN, 0);
        for (i, (key, msg)) in entries.iter().enumerate() {
            let sig_at = d.len();
            d.extend_from_slice(&[7u8; 64]);
            let key_at = d.len();
            d.extend_from_slice(key);
            let msg_at = d.len();
            d.extend_from_slice(msg);
            let mut f = [
                sig_at as u16,
                u16::MAX,
                key_at as u16,
                u16::MAX,
                msg_at as u16,
                msg.len() as u16,
                u16::MAX,
            ];
            for &(e, field, v) in patch {
                if e == i {
                    f[field] = v;
                }
            }
            for (k, v) in f.iter().enumerate() {
                let at = OFFSETS_START + i * OFFSETS_LEN + 2 * k;
                d[at..at + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
        d
    }

    fn tally(datas: &[Vec<u8>]) -> Result<u32, E> {
        let mut t = Tally::default();
        for d in datas {
            t.add(d, MSG, &set())?;
        }
        Ok(t.weight)
    }

    #[test]
    fn weights_add_up_once_per_attester() {
        assert_eq!(
            tally(&[ed25519(&[([4; 32], MSG), ([3; 32], MSG)], &[])]),
            Ok(7)
        );
        assert_eq!(
            tally(&[ed25519(&[([4; 32], MSG), ([4; 32], MSG)], &[])]),
            Err(E::AttesterCountedTwice)
        );
        assert_eq!(
            tally(&[
                ed25519(&[([1; 32], MSG)], &[]),
                ed25519(&[([1; 32], MSG)], &[])
            ]),
            Err(E::AttesterCountedTwice)
        );
        assert_eq!(
            tally(&[ed25519(&[([9; 32], MSG)], &[])]),
            Err(E::UnknownAttester)
        );
        assert_eq!(
            tally(&[ed25519(&[([4; 32], &MSG[..MSG.len() - 1])], &[])]),
            Err(E::WrongMessage)
        );
    }

    #[test]
    fn offsets_must_stay_in_their_own_instruction() {
        let bad = Err(E::MalformedSignatureInstruction);
        for field in [1, 3, 6] {
            for index in [0u16, 1, 2] {
                assert_eq!(
                    tally(&[ed25519(&[([4; 32], MSG)], &[(0, field, index)])]),
                    bad
                );
            }
        }
        let len = ed25519(&[([4; 32], MSG)], &[]).len() as u16;
        assert_eq!(
            tally(&[ed25519(&[([4; 32], MSG)], &[(0, 0, len - 63)])]),
            bad
        );
        assert_eq!(
            tally(&[ed25519(&[([4; 32], MSG)], &[(0, 2, len - 31)])]),
            bad
        );
        assert_eq!(
            tally(&[ed25519(&[([4; 32], MSG)], &[(0, 5, u16::MAX)])]),
            bad
        );
        assert_eq!(tally(&[vec![0, 0]]), bad);
        assert_eq!(tally(&[vec![]]), bad);
    }

    #[test]
    fn v1_status_record() {
        let s = crate::V1_STATUS;
        assert_eq!((s.len(), &s[..8]), (620, &crate::STATUS_MAGIC[..]));
        let count = u32::from_le_bytes(s[112..116].try_into().unwrap()) as usize;
        assert_eq!(116 + count * 56, s.len());
    }

    #[test]
    fn release_message_is_amoeba_bridges() {
        let program = Pubkey::new_from_array([1; 32]);
        let mint = Pubkey::new_from_array([2; 32]);
        let destination = Pubkey::new_from_array([4; 32]);
        let ours = crate::release_message(&program, &mint, &[3; 32], 500, 200, &destination, 9);
        let theirs = amoeba_bridge_message(&program, &mint, &[3; 32], 500, 200, &destination, 9);
        assert_eq!(ours.to_vec(), theirs);
        assert_eq!(&ours[..24], b"amoeba/bridge/release/v1");
    }

    /// `amoeba_bridge::release_message`'s layout, written out.
    fn amoeba_bridge_message(
        p: &Pubkey,
        m: &Pubkey,
        r: &[u8; 32],
        after: u64,
        amount: u64,
        d: &Pubkey,
        v: u64,
    ) -> Vec<u8> {
        let mut out = b"amoeba/bridge/release/v1".to_vec();
        for part in [p.as_ref(), m.as_ref(), r] {
            out.extend_from_slice(part);
        }
        out.extend_from_slice(&after.to_le_bytes());
        out.extend_from_slice(&amount.to_le_bytes());
        out.extend_from_slice(d.as_ref());
        out.extend_from_slice(&v.to_le_bytes());
        out
    }
}
