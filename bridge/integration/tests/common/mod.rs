#![allow(dead_code, clippy::result_large_err, clippy::too_many_arguments)]
//! Shared LiteSVM environment: the bridge program from its SBF artifact
//! (`target/deploy`, `scripts/build-sbf.sh`), initialized with a test
//! attester set, and two registered mints as on mainnet: USDC (classic SPL
//! Token, 6 decimals) and AMBA (Token-2022, 9 decimals, a 0.25% transfer fee).
//! Every helper sends real transactions. Token instructions are written out
//! here (both token programs share their numbering), and the release message
//! is assembled byte by byte, apart from the program's own builder.
use amoeba_bridge::{
    instruction as bix,
    state::{self, Ledger, MintState, KIND_LEDGER, KIND_MINT_STATE},
    Attester, BridgeError, ERROR_BASE,
};
use litesvm::{
    types::{FailedTransactionMetadata, TransactionMetadata},
    LiteSVM,
};
use solana_keypair::Keypair;
use solana_program::{
    instruction::{AccountMeta, Instruction, InstructionError},
    pubkey::Pubkey,
};
use solana_signer::Signer;
use solana_transaction::Transaction;
use solana_transaction_error::TransactionError;

pub type Sent = Result<TransactionMetadata, FailedTransactionMetadata>;

pub const TOKEN_2022: Pubkey = amoeba_bridge::processor::TOKEN_2022;
pub const ED25519: Pubkey = solana_sdk_ids::ed25519_program::ID;
/// AMBA's Token-2022 transfer fee on mainnet, in basis points.
pub const AMBA_FEE_BPS: u16 = 25;

pub struct Mint {
    pub key: Pubkey,
    pub program: Pubkey,
    pub decimals: u8,
    pub fee_bps: u16,
}

pub struct User {
    pub kp: Keypair,
    /// Token accounts: USDC, AMBA.
    pub usdc: Pubkey,
    pub amba: Pubkey,
}

pub struct Env {
    pub svm: LiteSVM,
    pub payer: Keypair,
    pub program: Pubkey,
    pub authority: Keypair,
    pub attesters: Vec<Keypair>,
    pub weights: Vec<u16>,
    pub threshold: u32,
    pub set_version: u64,
    pub mint_auth: Keypair,
    pub usdc: Mint,
    pub amba: Mint,
    /// Every recipient used, for the conservation check over ledgers.
    pub recipients: Vec<[u8; 32]>,
    pub cu: Vec<(String, u64)>,
}

pub fn deploy_path() -> String {
    format!(
        "{}/../target/deploy/amoeba_bridge.so",
        env!("CARGO_MANIFEST_DIR")
    )
}

pub fn err(e: BridgeError) -> u32 {
    ERROR_BASE + e as u32
}

#[track_caller]
pub fn ok(r: Sent) -> TransactionMetadata {
    match r {
        Ok(m) => m,
        Err(e) => panic!(
            "transaction failed: {:?}\n{}",
            e.err,
            e.meta.logs.join("\n")
        ),
    }
}

#[track_caller]
pub fn expect_err(r: Sent, e: BridgeError) {
    match r {
        Ok(_) => panic!("expected {e:?}, transaction succeeded"),
        Err(f) => assert_eq!(
            match &f.err {
                TransactionError::InstructionError(_, InstructionError::Custom(c)) => Some(*c),
                _ => None,
            },
            Some(err(e)),
            "expected {e:?}, got {:?}\n{}",
            f.err,
            f.meta.logs.join("\n")
        ),
    }
}

/// The compute units the bridge program itself used (its "consumed" log).
pub fn program_cu(program: &Pubkey, m: &TransactionMetadata) -> u64 {
    let prefix = format!("Program {program} consumed ");
    m.logs
        .iter()
        .find_map(|l| l.strip_prefix(&prefix))
        .and_then(|rest| rest.split(' ').next())
        .and_then(|n| n.parse().ok())
        .expect("consumed log")
}

/// The release message, assembled independently of the program's builder.
pub fn message(
    program: &Pubkey,
    mint: &Pubkey,
    recipient: &[u8; 32],
    after: u64,
    amount: u64,
    destination: &Pubkey,
    set_version: u64,
) -> Vec<u8> {
    let mut m = b"amoeba/bridge/release/v1".to_vec();
    m.extend_from_slice(program.as_ref());
    m.extend_from_slice(mint.as_ref());
    m.extend_from_slice(recipient);
    m.extend_from_slice(&after.to_le_bytes());
    m.extend_from_slice(&amount.to_le_bytes());
    m.extend_from_slice(destination.as_ref());
    m.extend_from_slice(&set_version.to_le_bytes());
    m
}

/// One entry of an Ed25519 signature-verify instruction.
pub struct Entry {
    pub key: [u8; 32],
    pub signature: [u8; 64],
    /// Instruction indices for the signature, key and message (`u16::MAX`:
    /// this instruction).
    pub indices: [u16; 3],
}

impl Entry {
    pub fn signed(kp: &Keypair, message: &[u8]) -> Self {
        Self {
            key: kp.pubkey().to_bytes(),
            signature: kp.sign_message(message).as_ref().try_into().unwrap(),
            indices: [u16::MAX; 3],
        }
    }
}

/// An Ed25519 signature-verify instruction: the entries' offsets, their
/// signatures and keys, then the one message they all verify.
pub fn ed25519_entries(entries: &[Entry], message: &[u8]) -> Instruction {
    let n = entries.len();
    let header = 2 + 14 * n;
    let msg_at = header + 96 * n;
    let mut d = vec![n as u8, 0];
    for (i, e) in entries.iter().enumerate() {
        let sig_at = header + 96 * i;
        for v in [
            sig_at as u16,
            e.indices[0],
            (sig_at + 64) as u16,
            e.indices[1],
            msg_at as u16,
            message.len() as u16,
            e.indices[2],
        ] {
            d.extend_from_slice(&v.to_le_bytes());
        }
    }
    for e in entries {
        d.extend_from_slice(&e.signature);
        d.extend_from_slice(&e.key);
    }
    d.extend_from_slice(message);
    Instruction {
        program_id: ED25519,
        accounts: vec![],
        data: d,
    }
}

pub fn ed25519(signers: &[&Keypair], message: &[u8]) -> Instruction {
    let entries: Vec<_> = signers.iter().map(|k| Entry::signed(k, message)).collect();
    ed25519_entries(&entries, message)
}

pub fn recipient(n: u8) -> [u8; 32] {
    [n; 32]
}

impl Env {
    /// The bridge with attesters of `weights` and `threshold`, and the two
    /// mints registered.
    pub fn new(weights: &[u16], threshold: u32) -> Self {
        let mut env = Self::uninitialized(weights, threshold);
        let ix = env.initialize_ix(&env.attester_set(), threshold);
        ok(env.send(&[ix], &[]));
        env.register(true);
        env.register(false);
        env.conserve();
        env
    }

    /// The program loaded, its ProgramData naming the payer as upgrade
    /// authority, the mints created; no Initialize.
    pub fn uninitialized(weights: &[u16], threshold: u32) -> Self {
        let mut svm = LiteSVM::new().with_log_bytes_limit(Some(100_000));
        let payer = Keypair::new();
        svm.airdrop(&payer.pubkey(), 1_000_000_000_000).unwrap();
        let program = Pubkey::new_unique();
        svm.add_program_from_file(program, deploy_path())
            .unwrap_or_else(|e| panic!("{}: {e:?}; run scripts/build-sbf.sh", deploy_path()));
        // LiteSVM deploys with the non-upgradeable loader, so the loader-v3
        // ProgramData Initialize reads is written directly: tag 3, slot,
        // Some(upgrade authority) (45 bytes).
        let mut data = vec![0u8; 45];
        data[..4].copy_from_slice(&3u32.to_le_bytes());
        data[12] = 1;
        data[13..].copy_from_slice(payer.pubkey().as_ref());
        svm.set_account(
            amoeba_bridge::program_data_address(&program),
            solana_account::Account {
                lamports: svm.minimum_balance_for_rent_exemption(data.len()),
                data,
                owner: solana_sdk_ids::bpf_loader_upgradeable::id(),
                executable: false,
                rent_epoch: 0,
            },
        )
        .unwrap();
        let authority = Keypair::new();
        svm.airdrop(&authority.pubkey(), 10_000_000_000).unwrap();
        let placeholder = |program, decimals| Mint {
            key: Pubkey::default(),
            program,
            decimals,
            fee_bps: 0,
        };
        let mut env = Self {
            svm,
            payer,
            program,
            authority,
            attesters: weights.iter().map(|_| Keypair::new()).collect(),
            weights: weights.to_vec(),
            threshold,
            set_version: 0,
            mint_auth: Keypair::new(),
            usdc: placeholder(spl_token::id(), 6),
            amba: placeholder(TOKEN_2022, 9),
            recipients: Vec::new(),
            cu: Vec::new(),
        };
        env.usdc.key = env.create_mint(spl_token::id(), 6, 0);
        env.amba.key = env.create_mint(TOKEN_2022, 9, AMBA_FEE_BPS);
        env.amba.fee_bps = AMBA_FEE_BPS;
        env
    }

    pub fn attester_set(&self) -> Vec<Attester> {
        self.attesters
            .iter()
            .zip(&self.weights)
            .map(|(k, &weight)| Attester {
                key: k.pubkey().to_bytes(),
                weight,
            })
            .collect()
    }

    pub fn initialize_ix(&self, attesters: &[Attester], threshold: u32) -> Instruction {
        bix::initialize(
            &self.program,
            &self.payer.pubkey(),
            &self.payer.pubkey(),
            &self.authority.pubkey(),
            attesters.to_vec(),
            threshold,
        )
    }

    pub fn mint(&self, usdc: bool) -> &Mint {
        if usdc {
            &self.usdc
        } else {
            &self.amba
        }
    }

    pub fn register_ix(&self, usdc: bool, authority: &Pubkey) -> Instruction {
        let m = self.mint(usdc);
        bix::register_mint(
            &self.program,
            authority,
            &self.payer.pubkey(),
            &m.key,
            &m.program,
        )
    }

    fn register(&mut self, usdc: bool) {
        let ix = self.register_ix(usdc, &self.authority.pubkey());
        let auth = self.authority.insecure_clone();
        ok(self.send(&[ix], &[&auth]));
    }

    pub fn send(&mut self, ixs: &[Instruction], signers: &[&Keypair]) -> Sent {
        self.svm.expire_blockhash();
        let mut keys: Vec<&Keypair> = vec![&self.payer];
        keys.extend_from_slice(signers);
        let tx = Transaction::new_signed_with_payer(
            ixs,
            Some(&self.payer.pubkey()),
            &keys,
            self.svm.latest_blockhash(),
        );
        self.svm.send_transaction(tx)
    }

    /// The serialized size of a transaction of `ixs` (the network's limit is
    /// 1232 bytes).
    pub fn tx_size(&self, ixs: &[Instruction]) -> usize {
        let tx = Transaction::new_signed_with_payer(
            ixs,
            Some(&self.payer.pubkey()),
            &[&self.payer],
            self.svm.latest_blockhash(),
        );
        bincode::serialize(&tx).unwrap().len()
    }

    pub fn create_account(&mut self, space: usize, owner: &Pubkey) -> Pubkey {
        let kp = Keypair::new();
        let lamports = self.svm.minimum_balance_for_rent_exemption(space);
        let ix = solana_system_interface::instruction::create_account(
            &self.payer.pubkey(),
            &kp.pubkey(),
            lamports,
            space as u64,
            owner,
        );
        ok(self.send(&[ix], &[&kp]));
        kp.pubkey()
    }

    /// A mint without freeze authority; with `fee_bps`, a Token-2022 mint
    /// with that transfer fee (uncapped) and its TransferFeeConfig extension.
    pub fn create_mint(&mut self, program: Pubkey, decimals: u8, fee_bps: u16) -> Pubkey {
        // Base 82 bytes; with the extension: padded to 165, the account type,
        // then the TLV entry (type, length, 108 bytes).
        let len = if fee_bps > 0 { 165 + 1 + 4 + 108 } else { 82 };
        let mint = self.create_account(len, &program);
        let auth = self.mint_auth.pubkey();
        let mut ixs = Vec::new();
        if fee_bps > 0 {
            let mut d = vec![26, 0, 1];
            d.extend_from_slice(auth.as_ref());
            d.push(1);
            d.extend_from_slice(auth.as_ref());
            d.extend_from_slice(&fee_bps.to_le_bytes());
            d.extend_from_slice(&u64::MAX.to_le_bytes());
            ixs.push(Instruction {
                program_id: program,
                accounts: vec![AccountMeta::new(mint, false)],
                data: d,
            });
        }
        // InitializeMint2 { decimals, mint authority, no freeze authority }.
        let mut d = vec![20, decimals];
        d.extend_from_slice(auth.as_ref());
        d.push(0);
        ixs.push(Instruction {
            program_id: program,
            accounts: vec![AccountMeta::new(mint, false)],
            data: d,
        });
        ok(self.send(&ixs, &[]));
        mint
    }

    /// A token account of the mint for `owner`.
    pub fn token_account(&mut self, usdc: bool, owner: &Pubkey) -> Pubkey {
        let (key, program, fee) = {
            let m = self.mint(usdc);
            (m.key, m.program, m.fee_bps)
        };
        // With a transfer-fee mint: the account type and TransferFeeAmount.
        let len = if fee > 0 { 165 + 1 + 4 + 8 } else { 165 };
        let account = self.create_account(len, &program);
        let mut d = vec![18];
        d.extend_from_slice(owner.as_ref());
        let ix = Instruction {
            program_id: program,
            accounts: vec![
                AccountMeta::new(account, false),
                AccountMeta::new_readonly(key, false),
            ],
            data: d,
        };
        ok(self.send(&[ix], &[]));
        account
    }

    pub fn mint_to(&mut self, usdc: bool, account: &Pubkey, amount: u64) {
        let (key, program) = (self.mint(usdc).key, self.mint(usdc).program);
        let mut d = vec![7];
        d.extend_from_slice(&amount.to_le_bytes());
        let ix = Instruction {
            program_id: program,
            accounts: vec![
                AccountMeta::new(key, false),
                AccountMeta::new(*account, false),
                AccountMeta::new_readonly(self.mint_auth.pubkey(), true),
            ],
            data: d,
        };
        let auth = self.mint_auth.insecure_clone();
        ok(self.send(&[ix], &[&auth]));
    }

    /// A wallet with SOL and both tokens.
    pub fn user(&mut self, usdc: u64, amba: u64) -> User {
        let kp = Keypair::new();
        self.svm.airdrop(&kp.pubkey(), 10_000_000_000).unwrap();
        let u = self.token_account(true, &kp.pubkey());
        let a = self.token_account(false, &kp.pubkey());
        if usdc > 0 {
            self.mint_to(true, &u, usdc);
        }
        if amba > 0 {
            self.mint_to(false, &a, amba);
        }
        User {
            kp,
            usdc: u,
            amba: a,
        }
    }

    /// A token account's amount (base layout, either program).
    pub fn balance(&self, account: &Pubkey) -> u64 {
        let a = self.svm.get_account(account).unwrap();
        u64::from_le_bytes(a.data[64..72].try_into().unwrap())
    }

    pub fn vault(&self, usdc: bool) -> Pubkey {
        amoeba_bridge::vault_address(&self.program, &self.mint(usdc).key).0
    }

    pub fn mint_state(&self, usdc: bool) -> MintState {
        let key = amoeba_bridge::mint_state_address(&self.program, &self.mint(usdc).key).0;
        let a = self.svm.get_account(&key).expect("mint state");
        assert_eq!(a.owner, self.program);
        state::read(&a.data, KIND_MINT_STATE).unwrap()
    }

    /// (deposited, released) of a ledger; (0, 0) before it exists.
    pub fn ledger(&self, usdc: bool, recipient: &[u8; 32]) -> (u64, u64) {
        let key = amoeba_bridge::ledger_address(&self.program, &self.mint(usdc).key, recipient).0;
        match self.svm.get_account(&key) {
            Some(a) if a.owner == self.program => {
                let l: Ledger = state::read(&a.data, KIND_LEDGER).unwrap();
                assert_eq!(
                    (l.mint, l.recipient),
                    (self.mint(usdc).key.to_bytes(), *recipient)
                );
                (l.deposited, l.released)
            }
            _ => (0, 0),
        }
    }

    /// For both mints: vault balance = deposited_total - released_total = the
    /// sum over ledgers of (deposited - released).
    #[track_caller]
    pub fn conserve(&self) {
        for usdc in [true, false] {
            let vault = self.balance(&self.vault(usdc)) as i128;
            let s = self.mint_state(usdc);
            let totals = s.deposited_total as i128 - s.released_total as i128;
            let (mut deposited, mut released) = (0u128, 0u128);
            let ledgers: i128 = self
                .recipients
                .iter()
                .map(|r| {
                    let (d, rel) = self.ledger(usdc, r);
                    deposited += d as u128;
                    released += rel as u128;
                    d as i128 - rel as i128
                })
                .sum();
            assert_eq!(vault, totals, "vault vs totals (usdc {usdc})");
            assert_eq!(totals, ledgers, "totals vs ledgers (usdc {usdc})");
            assert_eq!(deposited, s.deposited_total as u128);
            assert_eq!(released, s.released_total as u128);
        }
    }

    fn track(&mut self, recipient: &[u8; 32]) {
        if !self.recipients.contains(recipient) {
            self.recipients.push(*recipient);
        }
    }

    pub fn deposit_ix(
        &self,
        usdc: bool,
        user: &User,
        recipient: &[u8; 32],
        amount: u64,
    ) -> Instruction {
        let m = self.mint(usdc);
        bix::deposit(
            &self.program,
            &user.kp.pubkey(),
            if usdc { &user.usdc } else { &user.amba },
            &m.key,
            &m.program,
            recipient,
            amount,
        )
    }

    /// Deposits and checks the step: the ledger and the totals grow by what
    /// arrived (the amount less the mint's transfer fee), then conservation.
    #[track_caller]
    pub fn deposit(&mut self, usdc: bool, user: &User, recipient: &[u8; 32], amount: u64) -> u64 {
        self.track(recipient);
        let before = (
            self.ledger(usdc, recipient),
            self.mint_state(usdc).deposited_total,
        );
        let ix = self.deposit_ix(usdc, user, recipient, amount);
        let kp = user.kp.insecure_clone();
        let m = ok(self.send(&[ix], &[&kp]));
        self.cu
            .push(("Deposit".into(), program_cu(&self.program, &m)));
        let received = amount - self.fee(usdc, amount);
        let after = (
            self.ledger(usdc, recipient),
            self.mint_state(usdc).deposited_total,
        );
        assert_eq!(after.0 .0, before.0 .0 + received);
        assert_eq!(after.0 .1, before.0 .1);
        assert_eq!(after.1, before.1 + received);
        self.conserve();
        received
    }

    /// The mint's transfer fee on `amount` (Token-2022: rounded up).
    pub fn fee(&self, usdc: bool, amount: u64) -> u64 {
        let bps = u128::from(self.mint(usdc).fee_bps);
        ((u128::from(amount) * bps).div_ceil(10_000)) as u64
    }

    pub fn release_ix(
        &self,
        usdc: bool,
        recipient: &[u8; 32],
        after: u64,
        amount: u64,
        destination: &Pubkey,
    ) -> Instruction {
        let m = self.mint(usdc);
        bix::release(
            &self.program,
            &self.payer.pubkey(),
            &m.key,
            &m.program,
            recipient,
            after,
            amount,
            destination,
        )
    }

    pub fn message(
        &self,
        usdc: bool,
        recipient: &[u8; 32],
        after: u64,
        amount: u64,
        destination: &Pubkey,
    ) -> Vec<u8> {
        let m = message(
            &self.program,
            &self.mint(usdc).key,
            recipient,
            after,
            amount,
            destination,
            self.set_version,
        );
        let ours = amoeba_bridge::release_message(
            &self.program,
            &self.mint(usdc).key,
            recipient,
            after,
            amount,
            destination,
            self.set_version,
        );
        assert_eq!(m, ours);
        m
    }

    /// The attesters at `who` (indices) sign the release; the Ed25519
    /// instruction and the release.
    pub fn signed_release(
        &self,
        who: &[usize],
        usdc: bool,
        recipient: &[u8; 32],
        after: u64,
        amount: u64,
        destination: &Pubkey,
    ) -> Vec<Instruction> {
        let msg = self.message(usdc, recipient, after, amount, destination);
        let signers: Vec<&Keypair> = who.iter().map(|&i| &self.attesters[i]).collect();
        vec![
            ed25519(&signers, &msg),
            self.release_ix(usdc, recipient, after, amount, destination),
        ]
    }

    /// Sends `ixs` (a release) and, if it succeeds, checks the step: the
    /// destination gets `amount` less the fee, the vault pays `amount`, the
    /// ledger's `released` is `after`, and conservation.
    #[track_caller]
    pub fn release(
        &mut self,
        label: &str,
        ixs: &[Instruction],
        usdc: bool,
        recipient: &[u8; 32],
        after: u64,
        amount: u64,
        destination: &Pubkey,
    ) -> Sent {
        self.track(recipient);
        let before = (
            self.balance(destination),
            self.balance(&self.vault(usdc)),
            self.ledger(usdc, recipient),
            self.mint_state(usdc),
        );
        let r = self.send(ixs, &[]);
        match &r {
            Ok(m) => {
                self.cu.push((label.into(), program_cu(&self.program, m)));
                assert_eq!(
                    self.balance(destination),
                    before.0 + amount - self.fee(usdc, amount)
                );
                assert_eq!(self.balance(&self.vault(usdc)), before.1 - amount);
                assert_eq!(self.ledger(usdc, recipient), (before.2 .0, after));
                assert_eq!(
                    self.mint_state(usdc).released_total,
                    before.3.released_total + amount
                );
            }
            Err(_) => {
                // Nothing moved.
                assert_eq!(self.balance(destination), before.0);
                assert_eq!(self.balance(&self.vault(usdc)), before.1);
                assert_eq!(self.ledger(usdc, recipient), before.2);
                assert_eq!(self.mint_state(usdc), before.3);
            }
        }
        self.conserve();
        r
    }

    pub fn set_attesters_ix(&self, attesters: Vec<Attester>, threshold: u32) -> Instruction {
        bix::set_attesters(
            &self.program,
            &self.authority.pubkey(),
            attesters,
            threshold,
        )
    }

    pub fn print_cu(&self) {
        for (label, cu) in &self.cu {
            println!("CU {label}: {cu}");
        }
    }
}
