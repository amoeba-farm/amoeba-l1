//! The bridge program end to end in LiteSVM: deposits, attested releases and
//! their refusals, attester-set changes, and conservation after every step
//! (vault balance = deposited_total - released_total = the sum over ledgers
//! of deposited - released).
mod common;

use amoeba_bridge::{Attester, BridgeError as E};
use common::*;
use solana_keypair::Keypair;
use solana_program::{instruction::AccountMeta, pubkey::Pubkey};
use solana_signer::Signer;

const USDC: bool = true;
const AMBA: bool = false;

#[test]
fn deposits_from_two_wallets_into_two_recipients() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(5_000_000, 7_000_000_000);
    let b = env.user(3_000_000, 2_000_000_000);
    let (r1, r2) = (recipient(1), recipient(2));
    for usdc in [USDC, AMBA] {
        let unit = if usdc { 1_000 } else { 1_000_000 };
        let mut got = [0u64; 2];
        got[0] += env.deposit(usdc, &a, &r1, 1_000 * unit);
        got[1] += env.deposit(usdc, &a, &r2, 400 * unit);
        got[0] += env.deposit(usdc, &b, &r1, 250 * unit);
        got[1] += env.deposit(usdc, &b, &r2, 3);
        assert_eq!(env.ledger(usdc, &r1), (got[0], 0));
        assert_eq!(env.ledger(usdc, &r2), (got[1], 0));
        assert_eq!(env.balance(&env.vault(usdc)), got[0] + got[1]);
        if usdc {
            // USDC arrives whole.
            assert_eq!(got, [1_250_000, 400_003]);
        } else {
            // AMBA less its 0.25% fee (rounded up), and only what arrives
            // is counted.
            assert_eq!(got, [1_246_875_000, 399_000_002]);
        }
    }
    // One AMBA atom is all fee: nothing arrives, so nothing is counted.
    let ix = env.deposit_ix(AMBA, &a, &r1, 1);
    let kp = a.kp.insecure_clone();
    expect_err(env.send(&[ix], &[&kp]), E::ZeroAmount);
    env.conserve();
    // Amount 0, and a wallet that can't pay, are refused; nothing changes.
    let ix = env.deposit_ix(USDC, &a, &r1, 0);
    expect_err(env.send(&[ix], &[&kp]), E::ZeroAmount);
    let ix = env.deposit_ix(USDC, &a, &r1, 1_000_000_000_000);
    assert!(env.send(&[ix], &[&kp]).is_err());
    env.conserve();
    // A deposit needs the wallet's signature.
    let mut ix = env.deposit_ix(USDC, &a, &r1, 10);
    ix.accounts[0].is_signer = false;
    assert!(env.send(&[ix], &[]).is_err());
    env.conserve();
}

#[test]
fn deposit_works_after_someone_funds_the_ledger_address() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(1_000, 0);
    let r = recipient(9);
    let ledger = amoeba_bridge::ledger_address(&env.program, &env.usdc.key, &r).0;
    env.svm.airdrop(&ledger, 5_000).unwrap();
    env.deposit(USDC, &a, &r, 700);
    assert_eq!(env.ledger(USDC, &r), (700, 0));
}

#[test]
fn release_with_one_attester() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(10_000_000, 10_000_000_000);
    let (r1, r2) = (recipient(1), recipient(2));
    env.deposit(USDC, &a, &r1, 6_000_000);
    env.deposit(USDC, &a, &r2, 1_000_000);
    let amba_in = env.deposit(AMBA, &a, &r1, 8_000_000_000);
    let dest = env.user(0, 0);
    let ixs = env.signed_release(&[0], USDC, &r1, 2_500_000, 2_500_000, &dest.usdc);
    ok(env.release(
        "Release (1 attester)",
        &ixs,
        USDC,
        &r1,
        2_500_000,
        2_500_000,
        &dest.usdc,
    ));
    assert_eq!(env.balance(&dest.usdc), 2_500_000);
    assert_eq!(env.ledger(USDC, &r1), (6_000_000, 2_500_000));
    // The next step from 2.5 to 3.0.
    let ixs = env.signed_release(&[0], USDC, &r1, 3_000_000, 500_000, &dest.usdc);
    ok(env.release(
        "Release (1 attester)",
        &ixs,
        USDC,
        &r1,
        3_000_000,
        500_000,
        &dest.usdc,
    ));
    // A winner on the L1 takes out more than it put in (others' losses):
    // the ledger's released passes its deposited, the vault still backs it.
    let ixs = env.signed_release(&[0], USDC, &r2, 3_000_000, 3_000_000, &dest.usdc);
    ok(env.release(
        "Release (1 attester)",
        &ixs,
        USDC,
        &r2,
        3_000_000,
        3_000_000,
        &dest.usdc,
    ));
    assert_eq!(env.ledger(USDC, &r2), (1_000_000, 3_000_000));
    // An account that never deposited this mint gets its ledger on release.
    let r3 = recipient(3);
    let ixs = env.signed_release(&[0], USDC, &r3, 1_000, 1_000, &dest.usdc);
    ok(env.release(
        "Release (1 attester, new ledger)",
        &ixs,
        USDC,
        &r3,
        1_000,
        1_000,
        &dest.usdc,
    ));
    assert_eq!(env.ledger(USDC, &r3), (0, 1_000));
    // AMBA (Token-2022): the vault pays the amount, the transfer fee comes
    // out of what the destination receives.
    let half = amba_in / 2;
    let ixs = env.signed_release(&[0], AMBA, &r1, half, half, &dest.amba);
    ok(env.release(
        "Release (1 attester, AMBA)",
        &ixs,
        AMBA,
        &r1,
        half,
        half,
        &dest.amba,
    ));
    assert_eq!(env.balance(&dest.amba), half - env.fee(AMBA, half));
    env.print_cu();
}

#[test]
fn weighted_attesters() {
    // Weights 1, 2, 3, 4 (indices 0..3), threshold 7 (the L1's set).
    let mut env = Env::new(&[1, 2, 3, 4], 7);
    let a = env.user(100_000_000, 0);
    let r = recipient(1);
    env.deposit(USDC, &a, &r, 100_000_000);
    let dest = env.user(0, 0);
    // 4 + 2 = 6: short.
    let ixs = env.signed_release(&[3, 1], USDC, &r, 10, 10, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r, 10, 10, &dest.usdc),
        E::InsufficientWeight,
    );
    // 1 + 2 + 3 = 6: short.
    let ixs = env.signed_release(&[0, 1, 2], USDC, &r, 10, 10, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r, 10, 10, &dest.usdc),
        E::InsufficientWeight,
    );
    // 4 + 3 = 7.
    let ixs = env.signed_release(&[3, 2], USDC, &r, 10, 10, &dest.usdc);
    ok(env.release("Release (2 attesters)", &ixs, USDC, &r, 10, 10, &dest.usdc));
    // 4 + 2 + 1 = 7, three signers in one Ed25519 instruction.
    let ixs = env.signed_release(&[3, 1, 0], USDC, &r, 30, 20, &dest.usdc);
    assert!(env.tx_size(&ixs) <= 1232, "{} bytes", env.tx_size(&ixs));
    ok(env.release("Release (3 attesters)", &ixs, USDC, &r, 30, 20, &dest.usdc));
    // All four (10), each in its own Ed25519 instruction.
    let msg = env.message(USDC, &r, 60, 30, &dest.usdc);
    let mut ixs: Vec<_> = env.attesters.iter().map(|k| ed25519(&[k], &msg)).collect();
    ixs.push(env.release_ix(USDC, &r, 60, 30, &dest.usdc));
    ok(env.release(
        "Release (4 attesters, 4 instructions)",
        &ixs,
        USDC,
        &r,
        60,
        30,
        &dest.usdc,
    ));
    // The Ed25519 instruction may come after the release too.
    let mut ixs = env.signed_release(&[3, 2], USDC, &r, 61, 1, &dest.usdc);
    ixs.reverse();
    ok(env.release(
        "Release (2 attesters, after)",
        &ixs,
        USDC,
        &r,
        61,
        1,
        &dest.usdc,
    ));
    env.print_cu();
}

#[test]
fn bad_signatures_are_refused() {
    let mut env = Env::new(&[1, 2, 3, 4], 7);
    let a = env.user(100_000_000, 0);
    let r = recipient(1);
    env.deposit(USDC, &a, &r, 100_000_000);
    let dest = env.user(0, 0);
    let (after, amount) = (5_000, 5_000);
    let msg = env.message(USDC, &r, after, amount, &dest.usdc);
    let release = env.release_ix(USDC, &r, after, amount, &dest.usdc);
    let (k3, k4) = (
        env.attesters[2].insecure_clone(),
        env.attesters[3].insecure_clone(),
    );

    // A corrupted signature: the Ed25519 program fails the transaction.
    let mut entries = vec![Entry::signed(&k4, &msg), Entry::signed(&k3, &msg)];
    entries[1].signature[10] ^= 1;
    let ixs = [ed25519_entries(&entries, &msg), release.clone()];
    assert!(env
        .release("", &ixs, USDC, &r, after, amount, &dest.usdc)
        .is_err());

    // Valid signatures over another message: another amount, another
    // destination, another mint, another program, another set version.
    let other_dest = env.user(0, 0);
    let others = [
        message(
            &env.program,
            &env.usdc.key,
            &r,
            after,
            amount + 1,
            &dest.usdc,
            0,
        ),
        message(
            &env.program,
            &env.usdc.key,
            &r,
            after,
            amount,
            &other_dest.usdc,
            0,
        ),
        message(
            &env.program,
            &env.amba.key,
            &r,
            after,
            amount,
            &dest.usdc,
            0,
        ),
        message(
            &Pubkey::new_unique(),
            &env.usdc.key,
            &r,
            after,
            amount,
            &dest.usdc,
            0,
        ),
        message(
            &env.program,
            &env.usdc.key,
            &r,
            after,
            amount,
            &dest.usdc,
            1,
        ),
        msg[..msg.len() - 1].to_vec(),
    ];
    for other in &others {
        let ixs = [ed25519(&[&k4, &k3], other), release.clone()];
        expect_err(
            env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
            E::WrongMessage,
        );
    }
    // One good instruction and one over another message.
    let ixs = [
        ed25519(&[&k4, &k3], &msg),
        ed25519(&[&k3], &others[0]),
        release.clone(),
    ];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::WrongMessage,
    );

    // A key that is not an attester, even beside enough real weight.
    let stranger = Keypair::new();
    let ixs = [ed25519(&[&k4, &k3, &stranger], &msg), release.clone()];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::UnknownAttester,
    );

    // The same attester twice: in one instruction, and in two.
    let ixs = [ed25519(&[&k4, &k4], &msg), release.clone()];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::AttesterCountedTwice,
    );
    let ixs = [
        ed25519(&[&k4], &msg),
        ed25519(&[&k4], &msg),
        release.clone(),
    ];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::AttesterCountedTwice,
    );

    // Offsets into another instruction. The Ed25519 program verifies the
    // stranger's signature with the stranger's key, which it reads from the
    // second instruction at the same offset, while this instruction's own
    // bytes there hold attester 4's key. A reader of only its own data would
    // count attester 4; the bridge refuses any entry that leaves its own
    // instruction.
    let mut forged = Entry::signed(&stranger, &msg);
    forged.key = k4.pubkey().to_bytes();
    forged.indices[1] = 1;
    let carrier = ed25519(&[&stranger], &msg);
    let ixs = [ed25519_entries(&[forged], &msg), carrier, release.clone()];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::MalformedSignatureInstruction,
    );
    // An entry naming its own index explicitly (legal for the Ed25519
    // program) is refused too: only u16::MAX.
    let mut own = Entry::signed(&k4, &msg);
    own.indices = [0, 0, 0];
    let ixs = [
        ed25519_entries(&[own, Entry::signed(&k3, &msg)], &msg),
        release.clone(),
    ];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::MalformedSignatureInstruction,
    );
    // Offsets past the instruction's data: the Ed25519 program refuses it.
    let mut ix = ed25519(&[&k4, &k3], &msg);
    let len = ix.data.len() as u16;
    ix.data[10..12].copy_from_slice(&len.to_le_bytes()); // message offset of entry 0
    assert!(env
        .release(
            "",
            &[ix, release.clone()],
            USDC,
            &r,
            after,
            amount,
            &dest.usdc
        )
        .is_err());

    // No signatures at all, and a stand-in for the instructions sysvar.
    expect_err(
        env.release(
            "",
            std::slice::from_ref(&release),
            USDC,
            &r,
            after,
            amount,
            &dest.usdc,
        ),
        E::InsufficientWeight,
    );
    let mut fake = release.clone();
    let stand_in = env.create_account(8, &Pubkey::new_unique());
    fake.accounts[9] = AccountMeta::new_readonly(stand_in, false);
    let ixs = [ed25519(&[&k4, &k3], &msg), fake];
    expect_err(
        env.release("", &ixs, USDC, &r, after, amount, &dest.usdc),
        E::InvalidAccount,
    );

    // And the good set still works.
    let ixs = [ed25519(&[&k4, &k3], &msg), release];
    ok(env.release(
        "Release (2 attesters)",
        &ixs,
        USDC,
        &r,
        after,
        amount,
        &dest.usdc,
    ));
}

#[test]
fn replay_and_order() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(10_000, 0);
    let r = recipient(1);
    env.deposit(USDC, &a, &r, 10_000);
    let dest = env.user(0, 0);
    let first = env.signed_release(&[0], USDC, &r, 100, 100, &dest.usdc);
    let second = env.signed_release(&[0], USDC, &r, 250, 150, &dest.usdc);
    // The second before the first skips one: refused.
    expect_err(
        env.release("", &second, USDC, &r, 250, 150, &dest.usdc),
        E::OutOfOrder,
    );
    ok(env.release("Release", &first, USDC, &r, 100, 100, &dest.usdc));
    // The first again (a replay, as a new transaction): refused.
    expect_err(
        env.release("", &first, USDC, &r, 100, 100, &dest.usdc),
        E::OutOfOrder,
    );
    ok(env.release("Release", &second, USDC, &r, 250, 150, &dest.usdc));
    expect_err(
        env.release("", &second, USDC, &r, 250, 150, &dest.usdc),
        E::OutOfOrder,
    );
    expect_err(
        env.release("", &first, USDC, &r, 100, 100, &dest.usdc),
        E::OutOfOrder,
    );
    // An amount above the total (the subtraction would wrap), and amount 0.
    let ixs = env.signed_release(&[0], USDC, &r, 250, 300, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r, 250, 300, &dest.usdc),
        E::OutOfOrder,
    );
    let ixs = env.signed_release(&[0], USDC, &r, 250, 0, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r, 250, 0, &dest.usdc),
        E::ZeroAmount,
    );
    assert_eq!(env.ledger(USDC, &r), (10_000, 250));
}

#[test]
fn release_above_the_vault() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(10_000, 1_000_000);
    let (r1, r2) = (recipient(1), recipient(2));
    env.deposit(USDC, &a, &r1, 6_000);
    env.deposit(USDC, &a, &r2, 4_000);
    let dest = env.user(0, 0);
    // Attested, in order, but more than the vault holds.
    let ixs = env.signed_release(&[0], USDC, &r1, 10_001, 10_001, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r1, 10_001, 10_001, &dest.usdc),
        E::InsufficientVault,
    );
    let ixs = env.signed_release(&[0], USDC, &r1, u64::MAX, u64::MAX, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r1, u64::MAX, u64::MAX, &dest.usdc),
        E::InsufficientVault,
    );
    // Exactly the vault: fine, and then nothing more.
    let ixs = env.signed_release(&[0], USDC, &r1, 10_000, 10_000, &dest.usdc);
    ok(env.release("Release", &ixs, USDC, &r1, 10_000, 10_000, &dest.usdc));
    assert_eq!(env.balance(&env.vault(USDC)), 0);
    let ixs = env.signed_release(&[0], USDC, &r2, 1, 1, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r2, 1, 1, &dest.usdc),
        E::InsufficientVault,
    );
    // A gift sent straight to the vault backs nothing: still refused
    // (released never passes deposited in total).
    env.mint_to(USDC, &env.vault(USDC), 50);
    let ixs = env.signed_release(&[0], USDC, &r2, 1, 1, &dest.usdc);
    let r = env.send(&ixs, &[]);
    expect_err(r, E::InsufficientVault);
}

#[test]
fn destination_must_be_a_token_account_of_the_mint() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(10_000, 1_000_000);
    let r = recipient(1);
    env.deposit(USDC, &a, &r, 10_000);
    env.deposit(AMBA, &a, &r, 1_000_000);
    let dest = env.user(0, 0);
    // An AMBA account for a USDC release (signed for that destination).
    let ixs = env.signed_release(&[0], USDC, &r, 100, 100, &dest.amba);
    expect_err(
        env.release("", &ixs, USDC, &r, 100, 100, &dest.amba),
        E::InvalidAccount,
    );
    // A classic account of another mint.
    let other_mint = env.create_mint(spl_token::id(), 6, 0);
    let saved = env.usdc.key;
    env.usdc.key = other_mint;
    let foreign = env.token_account(USDC, &dest.kp.pubkey());
    env.usdc.key = saved;
    let ixs = env.signed_release(&[0], USDC, &r, 100, 100, &foreign);
    expect_err(env.send(&ixs, &[]), E::WrongMint);
    // The vault itself (paying itself would count a release that moved nothing).
    let vault = env.vault(USDC);
    let ixs = env.signed_release(&[0], USDC, &r, 100, 100, &vault);
    expect_err(env.send(&ixs, &[]), E::InvalidAccount);
    env.conserve();
    // The right one.
    let ixs = env.signed_release(&[0], USDC, &r, 100, 100, &dest.usdc);
    ok(env.release("Release", &ixs, USDC, &r, 100, 100, &dest.usdc));
}

#[test]
fn set_attesters_retires_old_signatures() {
    let mut env = Env::new(&[1], 1);
    let a = env.user(10_000, 0);
    let r = recipient(1);
    env.deposit(USDC, &a, &r, 10_000);
    let dest = env.user(0, 0);
    // Signed by the first set at version 0, not yet submitted.
    let old = env.signed_release(&[0], USDC, &r, 100, 100, &dest.usdc);
    let old_key = env.attesters[0].insecure_clone();

    // Only the authority changes the set, and only to a valid one.
    let next: Vec<Keypair> = (0..3).map(|_| Keypair::new()).collect();
    let set: Vec<Attester> = next
        .iter()
        .map(|k| Attester {
            key: k.pubkey().to_bytes(),
            weight: 1,
        })
        .collect();
    let mut ix = env.set_attesters_ix(set.clone(), 2);
    let intruder = Keypair::new();
    ix.accounts[0].pubkey = intruder.pubkey();
    expect_err(env.send(&[ix], &[&intruder]), E::Unauthorized);
    let auth = env.authority.insecure_clone();
    let ix = env.set_attesters_ix(set.clone(), 4);
    expect_err(env.send(&[ix], &[&auth]), E::BadThreshold);
    let ix = env.set_attesters_ix(set.clone(), 2);
    ok(env.send(&[ix], &[&auth]));
    env.attesters = next;
    env.weights = vec![1; 3];
    env.set_version = 1;
    assert_eq!(read_config(&env).set_version, 1);

    // The old set's signature on version 0: refused.
    expect_err(
        env.release("", &old, USDC, &r, 100, 100, &dest.usdc),
        E::WrongMessage,
    );
    // The old attester signing the new version: not an attester any more.
    let msg = env.message(USDC, &r, 100, 100, &dest.usdc);
    let release = env.release_ix(USDC, &r, 100, 100, &dest.usdc);
    let ixs = [ed25519(&[&old_key], &msg), release.clone()];
    expect_err(
        env.release("", &ixs, USDC, &r, 100, 100, &dest.usdc),
        E::UnknownAttester,
    );
    // One of the new set: short of 2.
    let ixs = env.signed_release(&[1], USDC, &r, 100, 100, &dest.usdc);
    expect_err(
        env.release("", &ixs, USDC, &r, 100, 100, &dest.usdc),
        E::InsufficientWeight,
    );
    let ixs = env.signed_release(&[0, 2], USDC, &r, 100, 100, &dest.usdc);
    ok(env.release("Release", &ixs, USDC, &r, 100, 100, &dest.usdc));

    // Back to one attester (a smaller set leaves no stale entry): version 2.
    let one = Keypair::new();
    let ix = env.set_attesters_ix(
        vec![Attester {
            key: one.pubkey().to_bytes(),
            weight: 5,
        }],
        5,
    );
    ok(env.send(&[ix], &[&auth]));
    let c = read_config(&env);
    assert_eq!((c.set_version, c.attesters.len(), c.threshold), (2, 1, 5));
    env.attesters = vec![one];
    env.weights = vec![5];
    env.set_version = 2;
    let ixs = env.signed_release(&[0], USDC, &r, 150, 50, &dest.usdc);
    ok(env.release("Release", &ixs, USDC, &r, 150, 50, &dest.usdc));
}

fn read_config(env: &Env) -> amoeba_bridge::state::Config {
    let key = amoeba_bridge::config_address(&env.program).0;
    let a = env.svm.get_account(&key).unwrap();
    amoeba_bridge::state::read(&a.data, amoeba_bridge::state::KIND_CONFIG).unwrap()
}

#[test]
fn initialize_and_register_rules() {
    let mut env = Env::uninitialized(&[1, 2, 3, 4], 7);
    let set = env.attester_set();
    let att = |k: u8, weight: u16| Attester {
        key: [k; 32],
        weight,
    };
    for (attesters, threshold, e) in [
        (set.clone(), 0, E::BadThreshold),
        (set.clone(), 11, E::BadThreshold),
        (vec![], 1, E::BadAttesterSet),
        (vec![att(1, 1), att(1, 2)], 1, E::DuplicateAttester),
        (vec![att(1, 1), att(2, 0)], 1, E::BadAttesterSet),
        ((0..17).map(|k| att(k, 1)).collect(), 1, E::BadAttesterSet),
    ] {
        let ix = env.initialize_ix(&attesters, threshold);
        expect_err(env.send(&[ix], &[]), e);
    }
    // Only the upgrade authority the ProgramData names may initialize.
    let intruder = Keypair::new();
    env.svm.airdrop(&intruder.pubkey(), 1_000_000_000).unwrap();
    let mut ix = env.initialize_ix(&set, 7);
    ix.accounts[1].pubkey = intruder.pubkey();
    expect_err(env.send(&[ix], &[&intruder]), E::Unauthorized);
    let ix = env.initialize_ix(&set, 7);
    ok(env.send(&[ix], &[]));
    let ix = env.initialize_ix(&set, 7);
    expect_err(env.send(&[ix], &[]), E::AlreadyInitialized);
    let c = read_config(&env);
    assert_eq!((c.set_version, c.threshold, c.attesters), (0, 7, set));

    // RegisterMint: the authority only, once per mint.
    let ix = env.register_ix(USDC, &intruder.pubkey());
    expect_err(env.send(&[ix], &[&intruder]), E::Unauthorized);
    let auth = env.authority.insecure_clone();
    let ix = env.register_ix(USDC, &auth.pubkey());
    ok(env.send(&[ix], &[&auth]));
    let ix = env.register_ix(USDC, &auth.pubkey());
    expect_err(env.send(&[ix], &[&auth]), E::AlreadyRegistered);
    let s = env.mint_state(USDC);
    assert_eq!(
        (s.decimals, s.token_program),
        (6, spl_token::id().to_bytes())
    );
    // The mint's token program, no other.
    let mut ix = env.register_ix(AMBA, &auth.pubkey());
    ix.accounts[7].pubkey = spl_token::id();
    expect_err(env.send(&[ix], &[&auth]), E::WrongTokenProgram);
    // Deposits into a mint not yet registered fail.
    let a = env.user(1_000, 1_000);
    let ix = env.deposit_ix(AMBA, &a, &recipient(1), 10);
    let kp = a.kp.insecure_clone();
    expect_err(env.send(&[ix], &[&kp]), E::InvalidAccount);
    let ix = env.register_ix(AMBA, &auth.pubkey());
    ok(env.send(&[ix], &[&auth]));
    let s = env.mint_state(AMBA);
    assert_eq!((s.decimals, s.token_program), (9, TOKEN_2022.to_bytes()));
    env.recipients.push(recipient(1));
    env.conserve();
    env.deposit(AMBA, &a, &recipient(1), 1_000);
    // A deposit naming the other mint's vault or token program is refused.
    let mut ix = env.deposit_ix(USDC, &a, &recipient(1), 10);
    ix.accounts[4].pubkey = env.vault(AMBA);
    expect_err(env.send(&[ix], &[&kp]), E::InvalidAccount);
    let mut ix = env.deposit_ix(AMBA, &a, &recipient(1), 10);
    ix.accounts[6].pubkey = spl_token::id();
    expect_err(env.send(&[ix], &[&kp]), E::InvalidAccount);
    env.conserve();
}
