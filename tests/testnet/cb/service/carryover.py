"""The carryover on the service gateway: the drained stake pool's AMBA, claimed on Solana, arrives on the L1 staked
(docs/bridge.md).

The carryover program is the bridge (one Solana program with amoeba_bridge's accounts and release message; bridge.py's
FakeSolana stands in for it in tests): an owner's Claim adds its entry to Ledger[AMBA][recipient], deposited += amount
and staked += staked (the principal). The bridge credits the account's AMBA cash with deposited - staked (the rewards:
free, unpledged); this module brings the staked part into the credit pool:

- the reader: for every claim record (the program's ACRYCLM1 log: owner, amount, staked, unbond_ts, the ledger's
  staked after it) that raised the recipient's staked past what the pool log carried, a `carryover id total=<staked
  after it> unbond_ts=<the claim's> slot=` line, in claim order (one claim to a recipient: the ledger's staked and
  unbond_ts). Claims with staked 0 (Earn depositors' rewards) add no line: all of it is bridge cash;
- the payouts: a `withdraw_amba` line (credit_gateway: free pool AMBA back to the account's bridge AMBA cash) that names
  a destination other than all-zero bytes is withdrawn from that cash to the destination by the bridge's own withdrawal
  and release, once its line is applied (tagged `pool:<position>`, paid once). Root-signed with the destination, so it
  also works without legacy signing, where AMBA cash has no other way out;
- the views: GET /v1/carryover?owner=<solana> (the entry, claimed or not, the recipient, its ledger and pool position)
  and the carryover summary (entries, claims, Solana's staked total against the pool's carried total).

- the deposits (the validators' bridge mode, where the gateway keeps no bridge AMBA cash): AMBA an owner deposits on
  Solana to its pool recipient (its pool id: bridge.recipient of its first root key, the ledger its claims go to), and
  the free part of its claims (the rewards), reach the pool as a `deposit_amba id total=<deposited - staked of
  Ledger[AMBA][id]> slot=` line whenever that figure passed what the log carried. The ids read: every id the log
  names, and the ones asked for (POST /v1/stake/deposit: the site after a deposit). The validators count what leaves
  by an exit against their own reading of the same ledger (driver/pool_exits.py: its `deposited`).

Not here: a reader of the program on a cluster (its ACRYCLM1 logs), the validators importing the Solana totals, the
production attester set.
"""
import json
import threading
import time
import traceback

import bridge as B

ZERO_DESTINATION = B.b58encode(bytes(32))     # a withdraw_amba that stays in bridge AMBA cash
POLL_S = 0.5


def placeholder(owner):
    """credit.rs placeholder: the id a carryover owner's genesis stake sits under until claimed."""
    import hashlib
    return hashlib.sha256(b'amoeba/carryover/owner/v1' + B.address(owner)).hexdigest()


def genesis_stakes(snapshot):
    """The pool genesis's `stakes=` from the snapshot: every entry with a staked part, `owner:staked:unbond_ts`
    (carryover §4.3: the unclaimed stake counts as staked from genesis under its owner)."""
    return ','.join(f"{e['owner']}:{int(e['staked'])}:{int(e['unbond_ts'])}" for e in snapshot['entries']
                    if int(e['staked']) > 0)


def load(fake, snapshot, unbond_ago=None):
    """TEST: the snapshot into a FakeSolana as the authority would (the vault holds the drained AMBA, AddEntry each,
    Seal). `unbond_ago` {owner: seconds}: that entry's unbond_ts moved to so many seconds before now (a test genesis's
    short timer)."""
    fake.fund_carryover(int(snapshot['vault_amount_atoms']))
    for e in snapshot['entries']:
        ts = e['unbond_ts']
        if e['owner'] in (unbond_ago or {}):
            ts = int(time.time()) - int(unbond_ago[e['owner']])
        fake.add_entry(e['owner'], int(e['amount']), int(e['staked']), ts)
    fake.seal()
    return fake.backing('AMBA')


class Carryover:
    """The reader and the bridge payouts (one for the pool). `source`: the bridge's (claims and entries), or None."""

    def __init__(self, pool, source):
        self.pool, self.hub = pool, pool.hub
        self.source = source if source is not None and hasattr(source, 'claims') else None
        self.path = pool.dir / 'carryover.json'
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.state.setdefault('payouts', [])
        self.state.setdefault('watch', [])
        self.lock = threading.Lock()
        self.paying = threading.Lock()
        self.errors = []

    def save(self):
        draft = self.path.with_suffix('.tmp')
        draft.write_text(json.dumps(self.state, indent=1))
        draft.replace(self.path)

    # -- in: the claims' staked part to the pool log --
    def poll(self):
        if self.source is None:
            return
        log = self.pool.log
        for who, claims in sorted(self.source.claims().items()):
            for claim in claims:
                if claim['staked'] and claim['staked_total'] > log.carried.get(who.hex(), 0):
                    # owner=: a genesis-staked owner's claim moves its stake to the recipient (credit.rs claim_move).
                    at = log.append('carryover', id=who.hex(), total=claim['staked_total'],
                                    unbond_ts=claim['unbond_ts'], slot=claim['slot'], owner=claim['owner'])
                    self.hub.log('carryover-in', pool_position=at, id=who.hex(), total=claim['staked_total'],
                                 unbond_ts=claim['unbond_ts'], owner=claim['owner'])

    # -- in: AMBA deposited on Solana to an owner's pool id (the validators' bridge mode) --
    def deposits_on(self):
        """Only where the gateway keeps no bridge AMBA cash: with its own bridge a pool-id ledger's free part is that
        cash, moved in by the owner's bridgeAmba, and counting it here as well would count it twice."""
        return self.source is not None and hasattr(self.source, 'ledger_free') and not self.pool.gateway_bridge()

    def watch(self, who):
        """Read `who`'s (hex) ledger on every poll from now on."""
        with self.lock:
            if who not in self.state['watch']:
                self.state['watch'].append(who)
                self.save()

    def poll_deposits(self, ids=None):
        """A `deposit_amba` line for each id whose ledger's free part passed what the log carried: `ids` (hex), or every
        id the log names and every watched one. Returns {id: (free, credited total)} for the ids read."""
        if not self.deposits_on():
            return {}
        log = self.pool.log
        if ids is None:
            ids = set(self.state['watch']) | set(log.signed) | set(log.carried) | set(log.deposited)
        ids = sorted(ids)
        out = {}
        with self.lock:
            read = self.source.ledger_free('AMBA', [bytes.fromhex(w) for w in ids]) if ids else {}
            for who, (free, slot) in sorted(read.items()):
                had = log.deposited.get(who.hex(), 0)
                if free > had:
                    at = log.append('deposit_amba', id=who.hex(), total=free, slot=slot)
                    self.hub.log('deposit-amba-in', pool_position=at, id=who.hex(), total=free, slot=slot)
                out[who.hex()] = (free, max(free, had))
        return out

    # -- out: a withdraw_amba that names a destination --
    def owe(self, who, pos, amount, destination, account):
        """Called by the route (its lock held, the line just appended at `pos`)."""
        if destination == ZERO_DESTINATION:
            return
        with self.lock:
            self.state['payouts'].append(dict(id=who, account=account, pos=pos, amount=amount, destination=destination,
                                              done=False, ms=int(time.time() * 1000)))
            self.save()

    @staticmethod
    def applied(lead, pos):
        """True once the lead service applied log position `pos`, False if it refused it, None while it hasn't read it."""
        if not lead or lead.get('pos', 0) < pos:
            return None
        return not any(x.get('pos') == pos for x in lead.get('refused', []))

    def pay(self):
        """Each owed payout once its line is applied: the bridge's AMBA withdrawal (and its release), once."""
        with self.paying:
            lead = self.pool.lead()
            with self.lock:
                work = [p for p in self.state['payouts'] if not p['done'] and not p.get('void')]
            for p in work:
                ok = self.applied(lead, p['pos'])
                if ok is None:
                    continue
                if not ok:
                    with self.lock:
                        p['void'] = 'the pool refused its withdraw_amba line'
                        self.save()
                    continue
                try:
                    self.hub.bridge.withdraw(p['account'], 'AMBA', p['amount'], p['destination'], tag=f"pool:{p['pos']}")
                except B.Refused as error:
                    if 'tag' not in str(error):         # a tag paid already: done (a restart between the two writes)
                        with self.lock:
                            p['lastError'] = str(error)[:300]
                            self.save()
                        self.hub.log('carryover-payout-refused', pos=p['pos'], error=str(error)[:300])
                        continue
                with self.lock:
                    p['done'] = True
                    p.pop('lastError', None)
                    self.save()
                self.hub.log('carryover-bridge-payout', pos=p['pos'], account=p['account'], amount=p['amount'],
                             destination=p['destination'])

    def run(self):
        every = getattr(self.source, 'poll_s', POLL_S) if self.source is not None else POLL_S
        due = 0.0
        while not self.hub.stop.wait(POLL_S):
            try:
                if time.monotonic() >= due:       # the claims at the source's pace (a mainnet reader: once a minute)
                    due = time.monotonic() + every
                    self.poll()
                    self.poll_deposits()
                self.pay()
            except Exception:
                self.errors.append(traceback.format_exc(limit=2)[-300:])
                del self.errors[:-20]
                self.hub.log('carryover-error', trace=traceback.format_exc(limit=4))

    # -- views --
    def summary(self, lead=None):
        """The entries and claims on Solana, and the staked part against what the pool log carried in (the reader's
        lag: claimed on Solana, not yet in the pool). The 1:1 check of the AMBA itself is the bridge's (it counts the
        carried AMBA as held in the pool)."""
        if self.source is None:
            return None
        lead = lead if lead is not None else self.pool.lead()
        solana = self.source.backing('AMBA')
        staked = solana.get('stakedTotal', 0)
        logged = sum(self.pool.log.carried.values())
        # What claims carried in: the pool's carried total less the genesis stake still under its owners (§4.3).
        accounts = (lead or {}).get('accounts', [])
        applied = int(((lead or {}).get('flows') or {}).get('carried', 0)) - sum(
            int(a.get('carried', 0)) for a in accounts if a.get('carryoverOwner'))
        return dict(solana={k: solana.get(k) for k in ('entries', 'claimed', 'sealed', 'entitledTotal', 'claimedTotal',
                                                       'unclaimed', 'stakedTotal', 'vault')},
                    poolCarriedLogged=logged, poolCarriedApplied=applied, unread=staked - logged,
                    ok=logged <= staked and applied <= logged)

    def entry_view(self, owner):
        """GET /v1/carryover?owner=<solana>: the entry, whether it is claimed, and to which L1 recipient."""
        B.address(owner)
        e = self.source.entry(owner)
        if e is None:
            return {"owner": owner, "entry": None, "claimed": False, "recipient": None}
        out = {"owner": owner, "entry": {"amount": str(e['amount']), "staked": str(e['staked']),
                                         "unbondTs": e['unbond_ts']},
               "claimed": e['recipient'] is not None, "recipient": e['recipient']}
        if e['recipient'] is not None:
            who = bytes.fromhex(e['recipient'])
            deposited, released = self.source.ledgers('AMBA', [who]).get(who, (0, 0))
            out['ledger'] = {"deposited": str(deposited), "released": str(released),
                             "staked": str(self.source.stakes('AMBA', [who]).get(who, 0))}
            out['pool'] = self.pool.account(e['recipient'])
        return out

    def view(self):
        with self.lock:
            payouts = list(self.state['payouts'][-20:])
        return {"summary": self.summary(), "bridgePayouts": payouts, "errors": self.errors[-5:]}
