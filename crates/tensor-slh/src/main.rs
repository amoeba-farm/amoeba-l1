//! `tensor-slh`: SLH-DSA-SHA2-128s (FIPS 205) key generation, signing and
//! verification for TEST clients of the Amoeba L1, on this crate's own FIPS 205
//! implementation (`fips205.rs`: SHA-256 from `sha2`, nothing else from outside).
//! A test tool: it holds no keys of its own, prints no secret it was not given,
//! and is not a wallet. The device verifier is `kernels/crypto/slh_dsa.cuh`;
//! this tool is checked against NIST ACVP keyGen and sigGen by
//! `tests/slh_signer_acvp.py` and against the device verifier's host build by
//! `tests/slh_signer_cross.py`.
//!
//! One request per stdin line, one answer line each (flushed), so a harness can
//! keep one process open. Fields are separated by spaces and written in hex
//! (answers in lowercase); `-` stands for an empty context or message. A
//! malformed request answers `error <text>` (the text never repeats the
//! request's fields) and the process carries on.
//!
//! ```text
//! keygen <SK.seed || SK.prf || PK.seed, 48 B>      -> <sk, 64 B> <pk, 32 B>
//! sign <sk> <ctx | -> <msg | -> [<addrnd, 16 B>]   -> <signature, 7,856 B>
//! sign-internal <sk> <msg | -> [<addrnd, 16 B>]    -> <signature, 7,856 B>
//! verify <pk> <ctx | -> <msg | -> <signature>      -> ok | bad
//! prf-msg <sk> <ctx | -> <msg | -> [<opt_rand>]    -> <R, 16 B>
//! prf-msg-internal <sk> <msg | -> [<opt_rand>]     -> <R, 16 B>
//! sign-with-r <sk> <ctx | -> <msg | -> <R>         -> <signature, 7,856 B>
//! sign-internal-with-r <sk> <msg | -> <R>          -> <signature, 7,856 B>
//! ```
//!
//! sk = SK.seed || SK.prf || PK.seed || PK.root and pk = PK.seed || PK.root
//! (FIPS 205 Figure 15). keygen is slh_keygen_internal (Algorithm 18). sign is
//! pure SLH-DSA with a context of at most 255 bytes (Algorithm 22: M' =
//! 0 || |ctx| || ctx || M); sign-internal is slh_sign_internal (Algorithm 19)
//! on the message as given, for ACVP's internal cases. Without addrnd signing
//! is deterministic (opt_rand = PK.seed); with it, hedged. The sk must be one
//! keygen returned: its PK.root is used as given, not recomputed. verify is
//! Algorithm 24 (pure, with context); a signature of the wrong length, or a
//! context over 255 bytes, is `bad`.
//!
//! The paired-root requests commit to R inside the message they sign, so R
//! cannot be PRF_msg over that message: a client picks R first (for example
//! prf-msg over the request with the commitment zeroed, a deterministic function
//! of the request), commits to it, then signs with sign-with-r. prf-msg is
//! PRF_msg(SK.prf, opt_rand, M') with M' as sign's (opt_rand defaults to
//! PK.seed, as deterministic signing); prf-msg-internal takes M as given.
//! sign-with-r is Algorithm 19 from line 7 with that R, on sign's M';
//! sign-internal-with-r on M as given. sign is exactly sign-with-r with
//! R = prf-msg's answer (and sign-internal the same for the -internal pair).

use std::io::{self, BufRead, Write};

mod fips205;

use fips205::{PublicKey, Signer, N, PK_BYTES, SK_BYTES};

const SEED_BYTES: usize = 3 * N;
const MAX_CONTEXT: usize = 255;

const USAGE: &str = "usage: tensor-slh  (requests on stdin, one per line; answers on stdout)
  keygen <SK.seed||SK.prf||PK.seed hex>          -> <sk hex> <pk hex>
  sign <sk> <ctx|-> <msg|-> [<addrnd>]           -> <signature hex>   (pure SLH-DSA, FIPS 205 Alg. 22)
  sign-internal <sk> <msg|-> [<addrnd>]          -> <signature hex>   (slh_sign_internal, Alg. 19)
  verify <pk> <ctx|-> <msg|-> <signature>        -> ok | bad          (Alg. 24)
  prf-msg <sk> <ctx|-> <msg|-> [<opt_rand>]      -> <R hex>           (PRF_msg over M' as sign's)
  prf-msg-internal <sk> <msg|-> [<opt_rand>]     -> <R hex>           (PRF_msg over M as given)
  sign-with-r <sk> <ctx|-> <msg|-> <R>           -> <signature hex>   (Alg. 19 from line 7, M' as sign's)
  sign-internal-with-r <sk> <msg|-> <R>          -> <signature hex>   (the same on M as given)
SLH-DSA-SHA2-128s. TEST tool: no key of its own; never a wallet.
";

fn main() {
    if std::env::args_os().len() > 1 {
        eprint!("{USAGE}");
        std::process::exit(2);
    }
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut line = Vec::new();
    loop {
        line.clear();
        match input.read_until(b'\n', &mut line) {
            Ok(0) => return,
            Ok(_) => {}
            Err(e) => {
                eprintln!("tensor-slh: reading stdin: {e}");
                std::process::exit(1);
            }
        }
        let reply = match std::str::from_utf8(&line) {
            Ok(text) => answer(text),
            Err(_) => "error the request is not UTF-8 text".to_string(),
        };
        if writeln!(output, "{reply}")
            .and_then(|()| output.flush())
            .is_err()
        {
            return; // the reader went away
        }
    }
}

/// The answer line for one request line (without its newline).
fn answer(line: &str) -> String {
    respond(line).unwrap_or_else(|e| format!("error {e}"))
}

fn respond(line: &str) -> Result<String, String> {
    let fields: Vec<&str> = line.split_ascii_whitespace().collect();
    let Some((&command, args)) = fields.split_first() else {
        return Err("empty request".into());
    };
    match command {
        "keygen" => keygen(args),
        "sign" => sign(args, true),
        "sign-internal" => sign(args, false),
        "verify" => verify(args),
        "prf-msg" => prf_msg(args, true),
        "prf-msg-internal" => prf_msg(args, false),
        "sign-with-r" => sign_with_r(args, true),
        "sign-internal-with-r" => sign_with_r(args, false),
        _ => Err(
            "unknown command (keygen, sign, sign-internal, verify, prf-msg, \
                  prf-msg-internal, sign-with-r, sign-internal-with-r)"
                .into(),
        ),
    }
}

fn keygen(args: &[&str]) -> Result<String, String> {
    let [seeds] = args else {
        return Err("keygen takes one field: SK.seed || SK.prf || PK.seed".into());
    };
    let seeds = fixed("seeds", seeds, SEED_BYTES)?;
    let part =
        |i: usize| -> fips205::Node { seeds[i * N..(i + 1) * N].try_into().expect("n bytes") };
    let key = Signer::keygen(&part(0), &part(1), &part(2));
    Ok(format!(
        "{} {}",
        hex(&key.to_bytes()),
        hex(&key.public().to_bytes())
    ))
}

/// The fields sign and prf-msg take: <sk> [<ctx>] <msg> [<16 bytes>] (ctx for
/// the pure interface only), as the signer, the signed message (M' or M) and
/// the optional last field.
type Parsed = (Signer, Vec<u8>, Option<fips205::Node>);
fn parse_optional_last(
    args: &[&str],
    external: bool,
    usage: &str,
    last: &str,
) -> Result<Parsed, String> {
    let (sk, ctx, msg, extra) = match (external, args) {
        (true, [sk, ctx, msg]) => (sk, Some(ctx), msg, None),
        (true, [sk, ctx, msg, extra]) => (sk, Some(ctx), msg, Some(extra)),
        (false, [sk, msg]) => (sk, None, msg, None),
        (false, [sk, msg, extra]) => (sk, None, msg, Some(extra)),
        _ => return Err(usage.into()),
    };
    let signer = signer(sk)?;
    let message = signed_message(ctx.copied(), msg)?;
    let extra = extra.map(|text| node(last, text)).transpose()?;
    Ok((signer, message, extra))
}

/// R = PRF_msg(SK.prf, opt_rand, M) (Algorithm 19 lines 3-6; opt_rand = PK.seed
/// when deterministic).
fn randomizer(signer: &Signer, opt_rand: Option<fips205::Node>, message: &[u8]) -> fips205::Node {
    let opt_rand = opt_rand.unwrap_or(*signer.pk_seed());
    fips205::prf_msg(signer.sk_prf(), &opt_rand, &[message])
}

fn sign(args: &[&str], external: bool) -> Result<String, String> {
    let usage = if external {
        "sign takes <sk> <ctx|-> <msg|-> [<addrnd>]"
    } else {
        "sign-internal takes <sk> <msg|-> [<addrnd>]"
    };
    let (signer, message, addrnd) = parse_optional_last(args, external, usage, "addrnd")?;
    let r = randomizer(&signer, addrnd, &message);
    Ok(hex(&signer.sign_with_r(&[&message], &r)))
}

fn prf_msg(args: &[&str], external: bool) -> Result<String, String> {
    let usage = if external {
        "prf-msg takes <sk> <ctx|-> <msg|-> [<opt_rand>]"
    } else {
        "prf-msg-internal takes <sk> <msg|-> [<opt_rand>]"
    };
    let (signer, message, opt_rand) = parse_optional_last(args, external, usage, "opt_rand")?;
    Ok(hex(&randomizer(&signer, opt_rand, &message)))
}

fn sign_with_r(args: &[&str], external: bool) -> Result<String, String> {
    let (sk, ctx, msg, r) = match (external, args) {
        (true, [sk, ctx, msg, r]) => (sk, Some(*ctx), msg, r),
        (false, [sk, msg, r]) => (sk, None, msg, r),
        (true, _) => return Err("sign-with-r takes <sk> <ctx|-> <msg|-> <R>".into()),
        (false, _) => return Err("sign-internal-with-r takes <sk> <msg|-> <R>".into()),
    };
    let signer = signer(sk)?;
    let message = signed_message(ctx, msg)?;
    let r = node("R", r)?;
    Ok(hex(&signer.sign_with_r(&[&message], &r)))
}

fn verify(args: &[&str]) -> Result<String, String> {
    let [pk, ctx, msg, signature] = args else {
        return Err("verify takes <pk> <ctx|-> <msg|-> <signature>".into());
    };
    let pk: [u8; PK_BYTES] = fixed("pk", pk, PK_BYTES)?
        .try_into()
        .expect("length checked");
    let key = PublicKey::new(&pk);
    let ctx = optional("ctx", ctx)?;
    let msg = optional("msg", msg)?;
    let signature = unhex(signature).ok_or("signature: not hex")?;
    // Algorithm 24 line 1: a context over 255 bytes never verifies.
    let verdict = match u8::try_from(ctx.len()) {
        Ok(len) => key.verify(&[&[0, len], &ctx, &msg], &signature),
        Err(_) => false,
    };
    Ok(if verdict { "ok" } else { "bad" }.into())
}

/// The core's signer for an sk field.
fn signer(sk: &str) -> Result<Signer, String> {
    let sk: [u8; SK_BYTES] = fixed("sk", sk, SK_BYTES)?
        .try_into()
        .expect("length checked");
    Ok(Signer::new(&sk))
}

/// An n-byte field (R, opt_rand, addrnd).
fn node(name: &str, text: &str) -> Result<fips205::Node, String> {
    Ok(fixed(name, text, N)?.try_into().expect("length checked"))
}

/// The message the signature covers: for the pure interface (a context given)
/// M' = toByte(0, 1) || toByte(|ctx|, 1) || ctx || M (Algorithm 22 line 8),
/// otherwise M as given (the internal interface).
fn signed_message(ctx: Option<&str>, msg: &str) -> Result<Vec<u8>, String> {
    let msg = optional("msg", msg)?;
    let Some(ctx) = ctx else {
        return Ok(msg);
    };
    let ctx = optional("ctx", ctx)?;
    let len = u8::try_from(ctx.len())
        .map_err(|_| format!("ctx: {} bytes, at most {MAX_CONTEXT}", ctx.len()))?;
    let mut message = Vec::with_capacity(2 + ctx.len() + msg.len());
    message.extend_from_slice(&[0, len]);
    message.extend_from_slice(&ctx);
    message.extend_from_slice(&msg);
    Ok(message)
}

/// A field of exactly `len` bytes.
fn fixed(name: &str, text: &str, len: usize) -> Result<Vec<u8>, String> {
    let bytes = unhex(text).ok_or_else(|| format!("{name}: not hex"))?;
    if bytes.len() != len {
        return Err(format!("{name}: {} bytes, expected {len}", bytes.len()));
    }
    Ok(bytes)
}

/// A field of any length, `-` for empty.
fn optional(name: &str, text: &str) -> Result<Vec<u8>, String> {
    if text == "-" {
        return Ok(Vec::new());
    }
    unhex(text).ok_or_else(|| format!("{name}: not hex (use - for empty)"))
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut text = String::with_capacity(2 * bytes.len());
    for &b in bytes {
        text.push(DIGITS[usize::from(b >> 4)] as char);
        text.push(DIGITS[usize::from(b & 15)] as char);
    }
    text
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    fn nibble(c: u8) -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    }
    let text = text.as_bytes();
    if !text.len().is_multiple_of(2) {
        return None;
    }
    text.chunks_exact(2)
        .map(|pair| Some((nibble(pair[0])? << 4) | nibble(pair[1])?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fips205::SIGNATURE_BYTES;

    const ROOT_CONTEXT: &[u8] = b"amoeba-l1 root";

    fn seeds(first: u8) -> String {
        hex(&(0..SEED_BYTES as u8)
            .map(|i| first.wrapping_add(i))
            .collect::<Vec<_>>())
    }

    fn keypair(first: u8) -> (String, String) {
        keypair_from(&seeds(first))
    }

    fn keypair_from(seeds: &str) -> (String, String) {
        let reply = answer(&format!("keygen {seeds}"));
        let (sk, pk) = reply.split_once(' ').expect("keygen answers sk and pk");
        (sk.to_string(), pk.to_string())
    }

    #[test]
    fn keygen_sign_verify_round_trip() {
        let (sk, pk) = keypair(1);
        assert_eq!(sk.len(), 2 * SK_BYTES);
        assert_eq!(
            &sk[..2 * SEED_BYTES],
            seeds(1),
            "sk starts with the seeds it was given"
        );
        assert_eq!(&sk[2 * 2 * N..], pk, "sk ends with pk");
        assert_eq!(
            &pk[..2 * N],
            &seeds(1)[2 * 2 * N..],
            "pk starts with PK.seed"
        );
        assert_eq!(
            answer(&format!("keygen {}", seeds(1))),
            format!("{sk} {pk}")
        );

        let ctx = hex(ROOT_CONTEXT);
        let msg = hex(b"open account 7");
        let signature = answer(&format!("sign {sk} {ctx} {msg}"));
        assert_eq!(signature.len(), 2 * SIGNATURE_BYTES);
        assert_eq!(
            answer(&format!("verify {pk} {ctx} {msg} {signature}")),
            "ok"
        );

        // Another context, message or key, or one flipped bit, is refused.
        assert_eq!(answer(&format!("verify {pk} - {msg} {signature}")), "bad");
        assert_eq!(answer(&format!("verify {pk} {ctx} - {signature}")), "bad");
        let (_, other_pk) = keypair(2);
        assert_eq!(
            answer(&format!("verify {other_pk} {ctx} {msg} {signature}")),
            "bad"
        );
        let mut bytes = unhex(&signature).unwrap();
        for position in [0, N, 3000, SIGNATURE_BYTES - 1] {
            bytes[position] ^= 0x10;
            assert_eq!(
                answer(&format!("verify {pk} {ctx} {msg} {}", hex(&bytes))),
                "bad"
            );
            bytes[position] ^= 0x10;
        }
        assert_eq!(
            answer(&format!("verify {pk} {ctx} {msg} {}", hex(&bytes[1..]))),
            "bad"
        );
    }

    #[test]
    fn deterministic_signing_repeats_and_hedged_differs() {
        let (sk, pk) = keypair(7);
        let msg = hex(&[0xa5; 33]);
        let first = answer(&format!("sign {sk} - {msg}"));
        assert_eq!(
            answer(&format!("sign {sk} - {msg}")),
            first,
            "deterministic signing repeats"
        );
        // Deterministic is opt_rand = PK.seed (FIPS 205 Algorithm 22 line 4 / 19).
        let pk_seed = &pk[..2 * N];
        assert_eq!(answer(&format!("sign {sk} - {msg} {pk_seed}")), first);
        let hedged = answer(&format!("sign {sk} - {msg} {}", hex(&[0x3c; N])));
        assert_ne!(hedged, first, "another addrnd gives another R");
        assert_eq!(answer(&format!("verify {pk} - {msg} {hedged}")), "ok");
    }

    #[test]
    fn malformed_requests_answer_errors_without_echoing_fields() {
        let sk = seeds(9) + &hex(&[0x77; N]);
        for request in [
            String::new(),
            "frobnicate".into(),
            format!("keygen {}", &seeds(9)[2..]),
            format!("keygen {}x", &seeds(9)[1..]),
            format!("sign {sk} -"),
            format!("sign {sk}00 - -"),
            format!("sign {sk} {} -", hex(&[1; 256])),
            format!("sign {sk} - - 0011"),
            format!("sign-internal {sk}"),
            format!("verify {} - - -", hex(&[1; 31])),
            format!("verify {} - - zz", hex(&[1; 32])),
        ] {
            let reply = answer(&request);
            assert!(reply.starts_with("error "), "{request:?} -> {reply:?}");
            assert!(
                !reply.contains(&sk[..32]),
                "an error must not repeat the sk"
            );
        }
        // A context over 255 bytes, or a short signature, is a verdict, not an error.
        let pk = hex(&[1; PK_BYTES]);
        assert_eq!(
            answer(&format!("verify {pk} {} - 00", hex(&[1; 256]))),
            "bad"
        );
        assert_eq!(answer(&format!("verify {pk} - - 00")), "bad");
        for request in [
            format!("prf-msg {sk} -"),
            format!("prf-msg {sk} {} -", hex(&[1; 256])),
            format!("prf-msg-internal {sk} - 00"),
            format!("sign-with-r {sk} - -"),
            format!("sign-with-r {sk} - - {}", hex(&[1; 15])),
            format!("sign-internal-with-r {sk} - zz"),
        ] {
            let reply = answer(&request);
            assert!(reply.starts_with("error "), "{request:?} -> {reply:?}");
            assert!(!reply.contains(&sk[..32]));
        }
    }

    fn sha256_hex(text: &str) -> String {
        use sha2::{Digest, Sha256};
        hex(&Sha256::digest(unhex(text).unwrap()))
    }

    /// NIST ACVP known answers, SLH-DSA-SHA2-128s, from the files pinned in
    /// tests/slh_signer_acvp.py (ACVP-Server c719d09b): keyGen tcId 1, and
    /// sigGen tcIds 474 (external, hedged) and 271 (internal, deterministic),
    /// each signature as the SHA-256 of NIST's bytes. The script checks every case.
    #[test]
    fn nist_acvp_known_answers() {
        let (sk, pk) = keypair_from(
            "1010a04fbdbbe331ef54e52b4e58bcb00a7334ac5998af386cd155d989d6246c50db57e8f03f02b7c670e4611f07c8cf",
        );
        assert_eq!(
            sk,
            "1010a04fbdbbe331ef54e52b4e58bcb00a7334ac5998af386cd155d989d6246c\
                        50db57e8f03f02b7c670e4611f07c8cf3c91e93cd3e8586312337465d64b2056"
        );
        assert_eq!(
            pk,
            "50db57e8f03f02b7c670e4611f07c8cf3c91e93cd3e8586312337465d64b2056"
        );

        let sk = "4085aa627900b840e149131467ee210a349db60ad221a61d8f30c278b6219822\
                  a7c2591c9210fdff46aef06a5e85c67c37e9650533d3d5031144007de6e0661d";
        let ctx = "265c4f768725885441a70c6e3de2d2cb18e56ac77ae4c4739eb27bb6dae931d5\
                   26249bfccc1b89d776f16d495ef047e3a96884d19f";
        let addrnd = "6caf778985eb529567f28e9aa0c9e482";
        let signature = answer(&format!("sign {sk} {ctx} 0b {addrnd}"));
        assert_eq!(&signature[..2 * N], "37403343ad7a735d6087eb8805e7d35e");
        assert_eq!(
            sha256_hex(&signature),
            "a4907ba3b95b01ad46170e4810fa4928afe8b4098fce595dc63c7d509594a5a7"
        );
        assert_eq!(
            answer(&format!("verify {} {ctx} 0b {signature}", &sk[64..])),
            "ok"
        );

        let sk = "aaef69f9251caf0e46af9fe02980b51773bb68a149c9e387e20f94313784ace6\
                  e9c46d9a2af2e8f6378f9c3c663737682aaf2900814f1812761a8c42900455a9";
        let signature = answer(&format!("sign-internal {sk} a0"));
        assert_eq!(&signature[..2 * N], "d48f6700fb8349535f48647335699fa4");
        assert_eq!(
            sha256_hex(&signature),
            "4bcb5e349a6ebe94208a76f7b5fb14621e0e7223176696b92095d451e9f36837"
        );
    }

    /// sign is sign-with-r with R = prf-msg (and the same for -internal);
    /// opt_rand defaults to PK.seed.
    #[test]
    fn sign_is_sign_with_r_of_prf_msg() {
        let (sk, pk) = keypair(3);
        let ctx = hex(ROOT_CONTEXT);
        let msg = hex(b"request id");
        let addrnd = hex(&[0xc3; N]);
        for opt in [String::new(), format!(" {addrnd}")] {
            let r = answer(&format!("prf-msg {sk} {ctx} {msg}{opt}"));
            let with_r = answer(&format!("sign-with-r {sk} {ctx} {msg} {r}"));
            assert_eq!(with_r, answer(&format!("sign {sk} {ctx} {msg}{opt}")));
            assert_eq!(&with_r[..2 * N], r, "R leads the signature");
        }
        let r = answer(&format!("prf-msg-internal {sk} {msg}"));
        assert_eq!(
            answer(&format!("sign-internal-with-r {sk} {msg} {r}")),
            answer(&format!("sign-internal {sk} {msg}"))
        );
        assert_eq!(
            answer(&format!("prf-msg {sk} {ctx} {msg} {}", &pk[..2 * N])),
            answer(&format!("prf-msg {sk} {ctx} {msg}"))
        );
    }

    #[test]
    fn sign_with_any_r_verifies() {
        let (sk, pk) = keypair(4);
        let ctx = hex(ROOT_CONTEXT);
        let msg = hex(b"request with R committed");
        let r = hex(&[0x5a; N]);
        let signature = answer(&format!("sign-with-r {sk} {ctx} {msg} {r}"));
        assert_eq!(&signature[..2 * N], r);
        assert_eq!(
            answer(&format!("verify {pk} {ctx} {msg} {signature}")),
            "ok"
        );
        assert_eq!(answer(&format!("verify {pk} - {msg} {signature}")), "bad");
    }
}
