//! Kinds 19-21: transport round trips at both tier maxima, part chain refusals and the
//! control table's refusals.
use tensor_worm_vm::coreb::{
    staging::{Incomplete, Staged, Staging},
    wire::*,
};

const CHAIN: [u8; 32] = [0xc4; 32];

fn object(len: usize, seed: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
        .collect()
}
fn stage_all(staging: &mut Staging, parts: &[Request]) {
    for p in parts {
        let part = parse_part(&p.to_bytes()).expect("valid part");
        assert_eq!(staging.stage(part), Staged::Added);
    }
}

#[test]
fn part_counts_match_the_plan() {
    // 32,768 code+weights bytes plus the 152-byte header: 45 parts, 536 bytes in the last.
    let t1 = WORM_HEADER_BYTES + 32_768;
    assert_eq!(part_count(t1), 45);
    assert_eq!(t1 - 44 * PART_PAYLOAD_BYTES, 536);
    // 262,144 plus the header: 357 parts, 280 in the last.
    let t2 = WORM_HEADER_BYTES + 262_144;
    assert_eq!(part_count(t2), 357);
    assert_eq!(t2 - 356 * PART_PAYLOAD_BYTES, 280);
    assert_eq!(PART_REQUEST_BYTES, 874);
    const { assert!(PART_REQUEST_BYTES <= MAX_REQUEST_BYTES) };
    assert_eq!(MAX_REQUEST_BYTES, 883);
}

#[test]
fn both_tier_maxima_round_trip_in_any_order() {
    for len in [WORM_HEADER_BYTES + 32_768, WORM_HEADER_BYTES + 262_144] {
        let bytes = object(len, 3);
        let parts = split(OBJECT_IMAGE, &bytes, CHAIN, 4, 77);
        assert_eq!(parts.len(), part_count(len));
        let mut staging = Staging::new(512);
        // Any arrival order: reversed.
        let mut rev = parts.clone();
        rev.reverse();
        stage_all(&mut staging, &rev);
        let head = parts[0].id();
        let (out, ids) = staging
            .assemble(&head, &CHAIN, 4, 77, OBJECT_IMAGE)
            .unwrap();
        assert_eq!(out, bytes);
        assert_eq!(ids.len(), parts.len());
        // Identical content is idempotent.
        let again = parse_part(&parts[3].to_bytes()).unwrap();
        assert_eq!(staging.stage(again), Staged::Present);
        staging.consume(&ids);
        assert!(staging.is_empty());
    }
}

#[test]
fn missing_conflicting_and_foreign_parts_never_assemble() {
    let bytes = object(WORM_HEADER_BYTES + 4_000, 9);
    let parts = split(OBJECT_IMAGE, &bytes, CHAIN, 4, 77);
    let head = parts[0].id();
    // Missing middle part.
    let mut staging = Staging::new(64);
    for (i, p) in parts.iter().enumerate() {
        if i != 2 {
            staging.stage(parse_part(&p.to_bytes()).unwrap());
        }
    }
    assert_eq!(
        staging.assemble(&head, &CHAIN, 4, 77, OBJECT_IMAGE),
        Err(Incomplete::MissingPart)
    );
    // A conflicting part 2 (other bytes) has another id: the chain still misses part 2.
    let mut evil = parts[2].clone();
    evil.body[40] ^= 1;
    assert_ne!(evil.id(), parts[2].id());
    staging.stage(parse_part(&evil.to_bytes()).unwrap());
    assert_eq!(
        staging.assemble(&head, &CHAIN, 4, 77, OBJECT_IMAGE),
        Err(Incomplete::MissingPart)
    );
    // The real part completes it.
    staging.stage(parse_part(&parts[2].to_bytes()).unwrap());
    assert!(staging.assemble(&head, &CHAIN, 4, 77, OBJECT_IMAGE).is_ok());
    // Another owner, market or chain, or the wrong object type, never assembles it.
    assert_eq!(
        staging.assemble(&head, &CHAIN, 4, 78, OBJECT_IMAGE),
        Err(Incomplete::WrongOwner)
    );
    assert_eq!(
        staging.assemble(&head, &CHAIN, 5, 77, OBJECT_IMAGE),
        Err(Incomplete::WrongOwner)
    );
    assert_eq!(
        staging.assemble(&head, &[0; 32], 4, 77, OBJECT_IMAGE),
        Err(Incomplete::WrongOwner)
    );
    assert_eq!(
        staging.assemble(&head, &CHAIN, 4, 77, OBJECT_WEIGHTS),
        Err(Incomplete::WrongObject)
    );
}

#[test]
fn single_part_refusals() {
    let bytes = object(WORM_HEADER_BYTES + 800, 1);
    let parts = split(OBJECT_IMAGE, &bytes, CHAIN, 4, 77);
    assert_eq!(parts.len(), 2);
    let good = parts[1].to_bytes();
    assert!(parse_part(&good).is_ok());
    let mutate = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = good.clone();
        f(&mut b);
        parse_part(&b)
    };
    // Nonzero tail padding in the last part.
    assert_eq!(
        mutate(&|b| b[HEADER_BYTES + 32 + 300] = 1),
        Err(Malformed::PartPadding)
    );
    // A last part with a link.
    assert_eq!(mutate(&|b| b[HEADER_BYTES] = 1), Err(Malformed::PartLink));
    // An index past the declared length.
    assert_eq!(mutate(&|b| b[80] = 2), Err(Malformed::PartIndex));
    // Unknown object type.
    assert_eq!(mutate(&|b| b[92] = 3), Err(Malformed::Object));
    // A signature on an unsigned part.
    assert_eq!(
        mutate(&|b| b[HEADER_BYTES + PART_BODY_BYTES] = 1),
        Err(Malformed::Length).or(Err(Malformed::Signature))
    );
    // An R commitment on an unsigned part.
    assert_eq!(mutate(&|b| b[76] = 1), Err(Malformed::RCommit));
    // A non-final part without a link.
    let mut first = parts[0].to_bytes();
    first[HEADER_BYTES..HEADER_BYTES + 32].fill(0);
    assert_eq!(parse_part(&first), Err(Malformed::PartLink));
}

#[test]
fn staging_full_refuses_without_eviction() {
    let a = split(
        OBJECT_IMAGE,
        &object(WORM_HEADER_BYTES + 2_000, 1),
        CHAIN,
        4,
        77,
    );
    let mut staging = Staging::new(a.len());
    stage_all(&mut staging, &a);
    let b = split(
        OBJECT_IMAGE,
        &object(WORM_HEADER_BYTES + 16, 2),
        CHAIN,
        4,
        77,
    );
    assert_eq!(
        staging.stage(parse_part(&b[0].to_bytes()).unwrap()),
        Staged::Full
    );
    assert!(staging
        .assemble(&a[0].id(), &CHAIN, 4, 77, OBJECT_IMAGE)
        .is_ok());
}

#[test]
fn owner_level_controls() {
    use Operation::*;
    // The owner's ops (docs/worm.md): worm_id 0, the root.
    let ops = [
        Allocate { owner: 14 },
        Deallocate,
        FundsOut {
            amount: 7,
            after: 9,
            destination: [0x5d; 32],
        },
    ];
    for op in ops {
        let c = Control {
            authority: Authority::Root,
            worm_id: 0,
            operation: op,
        };
        assert_eq!(Control::from_bytes(&c.to_bytes()), Ok(c), "{op:?}");
        // A hot session cannot; an owner op names no worm.
        let hot = Control {
            authority: Authority::Hot,
            ..c
        };
        assert_eq!(Control::from_bytes(&hot.to_bytes()), Err(Malformed::Mode));
        let named = Control { worm_id: 3, ..c };
        assert_eq!(
            Control::from_bytes(&named.to_bytes()),
            Err(Malformed::Operation)
        );
    }
    // FUNDS_OUT of nothing; ALLOCATE with bytes past its owner; DEALLOCATE with any argument.
    let out = Control {
        authority: Authority::Root,
        worm_id: 0,
        operation: FundsOut {
            amount: 0,
            after: 0,
            destination: [1; 32],
        },
    }
    .to_bytes();
    assert_eq!(Control::from_bytes(&out), Err(Malformed::Operation));
    let mut alloc = Control {
        authority: Authority::Root,
        worm_id: 0,
        operation: Allocate { owner: 14 },
    }
    .to_bytes();
    alloc[20] = 1;
    assert_eq!(Control::from_bytes(&alloc), Err(Malformed::Padding));
    let mut dealloc = Control {
        authority: Authority::Root,
        worm_id: 0,
        operation: Deallocate,
    }
    .to_bytes();
    dealloc[16] = 1;
    assert_eq!(Control::from_bytes(&dealloc), Err(Malformed::Padding));
}

#[test]
fn control_table() {
    use Operation::*;
    let ops = [
        Pause,
        Resume,
        UpdateWeights { head: [5; 32] },
        UpdateLimits {
            max_position_notional: 1 << 40,
            max_drawdown_bps: 700,
        },
        StakeDelta {
            magnitude: 99,
            withdraw: true,
        },
        StakeDelta {
            magnitude: 99,
            withdraw: false,
        },
        Retire,
    ];
    for op in ops {
        for authority in [Authority::Hot, Authority::Root] {
            let c = Control {
                authority,
                worm_id: 0x1122_3344_5566_7788,
                operation: op,
            };
            let parsed = Control::from_bytes(&c.to_bytes());
            if authority == Authority::Hot && op != Pause {
                assert_eq!(parsed, Err(Malformed::Mode), "{op:?} needs the root");
            } else {
                assert_eq!(parsed, Ok(c));
            }
        }
    }
    let pause = Control {
        authority: Authority::Hot,
        worm_id: 1,
        operation: Pause,
    }
    .to_bytes();
    let refuse = |at: usize, v: u8, why: Malformed| {
        let mut b = pause;
        b[at] = v;
        assert_eq!(Control::from_bytes(&b), Err(why), "byte {at} = {v}");
    };
    refuse(0, 9, Malformed::Operation);
    refuse(1, 2, Malformed::Mode);
    refuse(2, 1, Malformed::Padding);
    refuse(7, 1, Malformed::Padding);
    refuse(16, 1, Malformed::Padding);
    refuse(63, 1, Malformed::Padding);
    let mut stake = Control {
        authority: Authority::Root,
        worm_id: 1,
        operation: StakeDelta {
            magnitude: 1,
            withdraw: false,
        },
    }
    .to_bytes();
    stake[24] = 2;
    assert_eq!(Control::from_bytes(&stake), Err(Malformed::Operation));
    let mut limits = Control {
        authority: Authority::Root,
        worm_id: 1,
        operation: UpdateLimits {
            max_position_notional: 1,
            max_drawdown_bps: 1,
        },
    }
    .to_bytes();
    limits[26] = 1;
    assert_eq!(Control::from_bytes(&limits), Err(Malformed::Padding));
}

#[test]
fn signed_requests_bind_session_and_r_commitment() {
    let body = Register {
        head: [7; 32],
        sub_account: 9,
    }
    .to_bytes();
    let ok = signed_request(KIND_REGISTER, CHAIN, 4, 77, 3, 0, body, vec![1; 666]);
    assert!(parse_signed(&ok.to_bytes()).is_ok());
    let mut session = ok.clone();
    session.header.session = 1;
    assert_eq!(parse_signed(&session.to_bytes()), Err(Malformed::Session));
    let mut pad = ok.clone();
    pad.body[40] = 1;
    assert_eq!(parse_signed(&pad.to_bytes()), Err(Malformed::Padding));
    let hot = Control {
        authority: Authority::Hot,
        worm_id: 1,
        operation: Operation::Pause,
    }
    .to_bytes();
    let mut h = signed_request(KIND_CONTROL, CHAIN, 4, 77, 5, 2, hot, vec![1; 64]);
    assert!(parse_signed(&h.to_bytes()).is_ok());
    h.header.r_commit = [1; 8];
    assert_eq!(parse_signed(&h.to_bytes()), Err(Malformed::RCommit));
    h.header.r_commit = [0; 8];
    h.header.session = 0;
    assert_eq!(parse_signed(&h.to_bytes()), Err(Malformed::Session));
}
