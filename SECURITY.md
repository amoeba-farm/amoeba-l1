# Security policy

The Amoeba L1 runs live markets, and its bridge to Solana holds user funds.
Please report security problems privately, not in public issues or pull requests.

## How to report

Email **farmamoeba@gmail.com** with:

- what is affected: kernel, host program, service, bridge program, or
  documentation that misdescribes a security property;
- the steps or input that show the problem (a proof of concept if you have
  one);
- what an attacker needs: an outside client, one validator, the leader, a
  validator host, or the bridge's Solana side;
- the commit you looked at.

Please give us time to fix the problem before you disclose it. We will credit
you in the fix's release notes unless you ask us not to.

## In scope

- The validator: GPU kernels, the host programs, the driver and the service in
  this repository, built as `docs/building.md` describes.
- The bridge: the Solana programs in `bridge/programs` and the L1 side of
  deposits and releases.
- The oracle and credit services (`model/`) and the arithmetic in `heads/`.
- Cryptographic code: Ed25519, Falcon, SLH-DSA, SHA-2 and SHAKE as used here.
- Places where the documentation claims a property the code does not have.

## Out of scope

- Attacks that need a quorum of validators to collude. The documentation
  states this trust assumption.
- Denial of service by flooding bandwidth alone, without a protocol flaw.
- Third-party software we build with but do not ship: NVIDIA's CUDA and the
  operating system.

## Known limits

[`docs/open-questions.md`](docs/open-questions.md) states the protocol's
current trust assumptions and what is not built. Problems listed there are
known. A report that shows they are worse than stated is still welcome.
