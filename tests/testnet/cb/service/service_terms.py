"""One market's terms, the second half of service.Chain's methods (service.py composes Chain from ChainLink and
ChainTerms): each term's genesis (genesis_command, corpus_for, publish_next_validators), starting and ending a term
(start_term, end_term, close_term), the state the next term opens with (chain_state, checkpoint_state, end_link),
the halt, and where a restarted gateway resumes (resume_point, replay_market). The supervisor loop itself
(Chain.supervise) stays in service.py.

The methods are Chain's, moved here unchanged: they run with `self` a service.Chain.
"""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

from service_wire import (
    APPLIED, BOOTSTRAP_BURST, BOOTSTRAP_PAUSE_S, BOOTSTRAP_SETTLE_S, certificate_keys, CHAIN_ID_FIELD,
    config_weights, DISK_VIEW_S, HERE, HISTORY_TERMS, repair_probe, REPLY_WAIT_S, SCHEME_REFUSED, stop_group,
    VALIDATORS, verify_certificate
)
from service_market import (
    carried_roots, credit_of, deprecated_from, Market, oracle_of, Pending, reanchor_recipients, StateMismatch, Term,
    transfer_moved, WormVm
)
import fixture as F
import genesis as G
import bridge as B
import bridge_validators as BV  # pinned/bundle/driver: the bridge run by the validators
import service_state as SS  # pinned/bundle/driver: the validators' state exports
import worm_vm_section as WV  # pinned/bundle/driver: a TC_WORM_VM market's carried v2 bank (Slice 3)
import spot_state as SP  # pinned/bundle/driver: the AMBA/USDC spot market's export, grid roll and opening
import unified_state as US  # pinned/bundle/driver: a unified chain's words (contract 14)
import oracle_gateway as OG  # this folder: the oracle services beside the validators, settlement
import multihost as MH  # pinned/bundle/driver: validators on separate hosts, the roster


def driver_environment():
    # Only the market profile, overlays and --set supply endpoint switches.
    return {k: v for k, v in os.environ.items()
            if not k.startswith(('TC_', 'CUDA_', 'PYTHON')) and k not in ('LD_PRELOAD', 'LD_LIBRARY_PATH')}


def profiled_card_driver(bundles):
    # Profile validation already checked each SHA256SUMS entry against the file.
    # A shared interpreter imports one copy of the driver for all these bundles.
    expected = None
    drivers = sorted({bundle.resolve() / 'driver' for bundle in bundles})
    for driver in drivers:
        sealed = {}
        for row in (driver.parent / 'SHA256SUMS').read_text().splitlines():
            digest, _, name = row.partition('  ')
            path = Path(name.lstrip('*'))
            if path.parts[:1] == ('driver',) and path.suffix == '.py':
                sealed[path.relative_to('driver')] = digest
        files = {path.relative_to(driver) for path in driver.rglob('*.py')}
        if files != sealed.keys() or Path('card_host.py') not in sealed:
            raise ValueError(f'{driver}: --shared-card-host needs the card host and Python driver in SHA256SUMS')
        if expected is not None and sealed != expected:
            raise ValueError('--shared-card-host needs matching Python drivers across the profiled bundles')
        expected = sealed
    return drivers[0]


@contextmanager
def card_hosts(args, chains, stopping):
    """Start local daemons only for real, single-host terms and join them after the supervisors."""
    if not args.shared_card_host or args.fake_chain or args.roster:
        yield None
        return
    from card_host import request
    driver = getattr(args, 'card_host_driver', HERE.parent / 'pinned/bundle/driver')
    cards = sorted({card for chain in chains for card in chain.devices.split(',')})
    with tempfile.TemporaryDirectory(prefix='tc-cards-') as directory:
        hosts = {}
        try:
            for card in cards:
                path = Path(directory) / f'card-{card}.sock'
                hosts[card] = subprocess.Popen([sys.executable, '-B', str(driver / 'card_host.py'), 'serve',
                                                '--card', card, '--socket', str(path)], cwd=driver,
                                               env=dict(driver_environment(), CUDA_VISIBLE_DEVICES=card))
            deadline = time.monotonic() + args.start_timeout
            for card, proc in hosts.items():
                while not stopping.is_set():
                    if proc.poll() is not None:
                        raise RuntimeError(f'card host {card} exited during startup ({proc.returncode})')
                    try:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise RuntimeError(f'card host {card} did not become ready')
                        pong = request(Path(directory) / f'card-{card}.sock', dict(op='ping'), timeout=remaining)
                    except (FileNotFoundError, ConnectionRefusedError):
                        stopping.wait(0.05)
                        continue
                    if not pong.get('ok') or pong.get('card') != card:
                        raise RuntimeError(f'unexpected card host on card {card}')
                    break
            yield directory
        finally:
            for proc in hosts.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc in hosts.values():
                proc.wait()


class ChainTerms:
    """service.Chain's genesis, terms and recovery (the module docstring)."""

    # -- genesis --
    def genesis_command(self, directory, number, previous, opening, anchor, granted=None, validator_set=None):
        return [sys.executable, '-B', str(HERE / 'genesis.py'), str(directory), '--term', str(number),
                '--market', str(self.market_id), '--key-cache', str(self.key_cache), '--accounts', str(G.ACCOUNTS),
                '--opening', str(opening)] + (
                    ['--validator-keys', str(self.validator_keys)] if self.validator_keys else
                    ['--test-recipe-validators']) + (['--test-recipe-roots'] if self.args.test_recipe_roots else []) + (
                    ['--previous', previous] if previous else []) + (
                    ['--validator-set', str(validator_set)] if validator_set else []) + (
                    ['--anchor', f'{anchor[0]}:{anchor[1] or ""}'] if anchor else []) + (
                    ['--granted', str(granted)] if granted else []) + (
                    ['--weights', self.args.weights] if self.args.weights else []) + (
                    ['--test-rotated', ','.join(map(str, self.rotated))] if self.rotated else []) + (
                    ['--service-grants', str(stock)] if (stock := self.service_grants(number)) else []) + (
                    ['--validator-identity'] if getattr(self.args, 'validator_identity', False) else [])

    def service_grants(self, number):
        """Production roots: slot 0's pre-signed grants (genesis.py SERVICE_GRANTS_FILE) of the latest term before
        `number` that has them; genesis.py reads them for a later term of the chain."""
        if self.args.test_recipe_roots:
            return None
        found = [p for p in self.root.glob(f'terms/*/genesis/{G.SERVICE_GRANTS_FILE}')
                 if p.parent.parent.name.isdigit() and int(p.parent.parent.name) < number]
        return max(found, key=lambda p: int(p.parent.parent.name)) if found else None

    def newest_manifest(self, below=None):
        """The newest built term's manifest (below term `below`), or None: a market with no term yet."""
        found = [p for p in self.root.glob('terms/*/genesis/manifest.json')
                 if p.parent.parent.name.isdigit() and (below is None or int(p.parent.parent.name) < below)]
        return json.loads(max(found, key=lambda p: int(p.parent.parent.name)).read_text()) if found else None

    @property
    def scale(self):
        """The market's values on the views' scale (oracle_gateway.Scale) from its terms: the open term's manifest's,
        else the chain's."""
        terms = tuple(self.term.manifest['terms'] if self.term else self.terms)
        if self._scale is None or self._scale.terms != terms:
            self._scale = OG.Scale(terms)
        return self._scale

    def corpus_for(self, number, previous, opening, anchor, link=None):
        """The term's corpus, built when the term before it has ended: its genesis id commits to that term's
        last committed anchor and to this opening (genesis.py network), so nothing of it can be built earlier
        (about 2 s at 100,000 roots with cached keys, docs/runtime.md)."""
        directory = self.root / 'terms' / f'{number:05}' / 'genesis'
        if directory.exists():
            subprocess.run(['rm', '-rf', str(directory)], check=True)
        directory.parent.mkdir(parents=True, exist_ok=True)
        opening = dict(opening, test_faucet=self.test_faucet)
        before = self.newest_manifest(number)
        if before is not None:
            # The chain's terms (genesis.py opening_terms): a later term (a re-anchored one too) opens at the terms of
            # the term before it, whose ticks its positions and resting orders are in; genesis.TERMS only for a market
            # with no term yet.
            opening['terms'] = opening['relist']['terms'] if opening.get('relist') else before['terms']
        if getattr(self, 'unified', False) and not opening.get('unified'):
            # A unified chain's first term (service_unified.first_opening; contract 14.2): one spot section, the chain's
            # own market id, its grid centred on --spot-centre (the opener's placement, never a feed). Every later term
            # carries its state as it stands.
            if before is not None:
                raise RuntimeError(f'term {number}: a later term of the unified chain {self.symbol} carries no sections')
            if self.spot_centre is None:
                raise RuntimeError(f'{self.symbol}: a unified chain\'s first section needs --spot-centre (USDC per AMBA)')
            import service_unified as SU
            opening.update(SU.first_opening(G.ACCOUNTS, self.market_id, self.symbol, 'spot', self.spot_centre,
                                            allocation=self.allocation))
        elif getattr(self, 'spot', False) and not getattr(self, 'unified', False) and not opening.get('spot'):
            # A spot chain's first term (service_spot.first_opening): the grid centred on --spot-centre, the opener's
            # placement (design section 8 question 2), never a feed. Every later term carries its rolled grid.
            if before is not None:
                raise RuntimeError(f'term {number}: a later term of the spot market {self.symbol} carries no spot section')
            if self.spot_centre is None:
                raise RuntimeError(f'{self.symbol}: a spot chain\'s first term needs --spot-centre (USDC per AMBA)')
            import service_spot as SPOT
            opening.update(SPOT.first_opening(G.ACCOUNTS, self.spot_centre, allocation=self.allocation))
        if getattr(self, 'ranges', False) and opening.get('capped') is None:
            if opening.get('chain'):
                raise ValueError('a carried ranges opening is missing its certified range terms')
            definition = self.oracle.d if self.oracle else {}
            now = OG.log_time(definition) if definition else int(time.time())
            contract = opening.get('relist') or {}
            grid = contract.get('terms') or opening.get('terms') or self.terms
            expiry = contract.get('expiry_ts') or definition.get('expiry') or (
                OG.quarter_bounds(self.quarter)[1] if self.quarter else OG.next_quarter(now))
            opening['capped'] = G.initial_capped(self.args, grid[1], definition.get('base', OG.BASE),
                                                 max(0, expiry - now) / 86400)
        if opening.get('collateral') is None:
            opening['collateral'] = [self.allocation] * G.ACCOUNTS
        if opening.get('keyless_from') is None and number == 1:
            opening['keyless_from'] = G.KEYLESS_FROM          # a chain's first term takes --open-from; later carry it
        if not opening.get('chain') and not opening.get('chain_nonce'):
            # A new market chain (genesis.py network): a random nonce of its own, so its chain id is no other
            # chain's (a chain started again from nothing, or another with the same market and keys).
            opening['chain_nonce'] = G.chain_nonce()
        if link is not None:
            # A carried term opens with exactly the deprecated set its previous term's quorum signed (the export hash
            # binds it, the sinks check it: docs/keys-and-identity.md); a new deprecation comes only
            # that way (request_deprecation), never from this genesis.
            signed = int(link.get('deprecated') or 0)
            if int(opening.get('deprecated') or 0) & ~signed:
                raise RuntimeError('a carried opening names a deprecated scheme its previous term did not sign')
            if signed:
                opening['deprecated'] = signed
            else:
                opening.pop('deprecated', None)
        else:
            deprecate = deprecated_from(getattr(self.args, 'deprecate', None) or (), 1)
            if deprecate:
                # Schemes deprecated at a chain's genesis (docs/keys-and-identity.md): one-way, the later
                # terms carry them; with Ed25519 deprecated the bootstrap grants Falcon sessions (genesis.py).
                opening['deprecated'] = int(opening.get('deprecated') or 0) | deprecate
        # A spot market (service_spot.py, TC_SPOT) has no credit line or oracle cash: its sink exports neither, so its
        # opening names neither, whatever the futures markets beside it run (the first card run, 10 December: a spot
        # term's every export was refused for the credit and oracle words its opening asked the driver for).
        if getattr(self.args, 'credit', None) and opening.get('credit_owner') is None and not self.spot and \
                not getattr(self, 'unified', False):
            # The credit pool (docs/markets.md): the house worm's account may borrow; the
            # line starts at 0 and comes by the pool's imports. Later terms carry it from the validators' export.
            opening.update(credit_owner=self.args.house_worm, credit_limit=0, short_d=0, short_r=0)
        if getattr(self.args, 'oracle_cash', False) and opening.get('oracle_in') is None and not self.spot and \
                not getattr(self, 'unified', False):
            # Oracle cash (docs/oracle.md; a TC_ORACLE_CASH bundle): the two totals start at 0 in a
            # chain's first term with them; later terms carry them from the validators' export.
            opening.update(oracle_in=0, oracle_out=0)
        path = directory.parent / 'opening.json'
        path.write_text(json.dumps(opening))
        # The bootstrap grants the accounts that have no carried session: every account at 1,024 roots, the
        # accounts in use above that (the others get theirs when they send); with none, the service's own account.
        carried = {v['account'] for v in opening.get('sessions') or () if v['active']}
        keyed = opening.get('keyless_from') or G.ACCOUNTS       # the gateway holds TEST root keys below it only
        # TEST (L1SVC_TEST_BOOTSTRAP=in-use): the 100,000-account bootstrap at any count (only the accounts in use), so a
        # stand-in run with a few roots sees what a production run sees: a client's account has no session and its root
        # nonce 0 free (pq_window.sh, test_deprecate.sh, test_open_clients.sh).
        in_use_only = G.ACCOUNTS > 1024 or os.environ.get('L1SVC_TEST_BOOTSTRAP') == 'in-use'
        candidates = self.in_use(opening) if in_use_only else range(G.ACCOUNTS)
        granted = directory.parent / 'granted.json'
        granted.write_text(json.dumps(sorted(a for a in candidates if a not in carried and a < keyed
                                             and a != G.service_account(opening.get('keyless_from')))))
        started = time.monotonic()
        # The validators the term before named for this one: the genesis must be exactly those (the previous term's
        # end statement signs them, docs/keys-and-identity.md). With a link (the ended term's
        # term-end statements) the set it signed travels in the link itself, so a retry after a failed genesis (the
        # supervisor's next attempt takes the next term number) still builds against it; without one, the newest
        # ended term's published set (a failed attempt has no run directory). A new chain (none carried: the
        # operator's --reanchor-chain, e.g. after a whole-box power loss took every holder's key) is bound to no set:
        # its genesis takes the keys the holders hold now (docs/runtime.md).
        signed = None
        if link is not None and link.get('next_validators'):
            signed = directory.parent / 'signed-validators.json'
            signed.write_text(json.dumps(SS.next_set_document(bytes.fromhex(link['next_validators'])), indent=1) + '\n')
        elif number > 1 and opening.get('chain'):
            named = [p for p in self.root.glob('terms/*/run/next-validators.json')
                     if p.parent.parent.name.isdigit() and int(p.parent.parent.name) < number]
            signed = max(named, key=lambda p: int(p.parent.parent.name)) if named else None
        built = subprocess.run(self.genesis_command(directory, number, previous, path, anchor, granted, signed),
                               capture_output=True, text=True)
        if built.returncode == G.NO_TERM_EXIT:
            # The set the previous quorum signed cannot run a term, for good: the leader's key holder holds another key
            # (no leader change), or the validators whose holders lost their named key leave the rest below the
            # quorum. Retrying cannot change that: the market halts with the reason (watch.py validators-lost) until
            # an operator re-anchors it (docs/runtime.md).
            reason = (built.stderr.strip().splitlines() or ['genesis.py: no term can be built'])[-1]
            state = dict(source='none', agreed=False, halt='validators-lost', firstDifference=reason, term=number)
            self.log('validators-lost', term=number, reason=reason)
            raise StateMismatch(reason, state)
        if built.returncode:
            raise RuntimeError(f'term {number}: genesis.py failed: {built.stderr.strip().splitlines()[-1:]}')
        manifest = G.check_opening(json.loads((directory / 'manifest.json').read_text()))
        # Replay the same table geometry after a restart, even if the next bundle changes it.
        geometry = getattr(self, 'session_geometry', {}).get(bool(manifest.get('marketTransfer')))
        if geometry:
            manifest.update(geometry)
            G.write_manifest(directory, manifest)
        self.log('term-genesis-built', term=number, build_ms=round((time.monotonic() - started) * 1000),
                 opening=manifest['opening_sha256'], anchor=manifest['anchor'])
        held = (manifest.get('validator_keys') or {}).get('validators')
        if held:
            identities = [v['falcon_sha256'] for v in held]
            before = self.validator_identities or self.last_identities()
            if before and before != identities:
                self.log('validator-identity-changed', term=number,
                         validators=[i for i, (a, b) in enumerate(zip(before, identities)) if a != b],
                         falcon_sha256=identities)
            self.validator_identities = identities
        return directory, manifest

    def publish_next_validators(self, directory, number=None):
        """The next term's validator set, public only, where this term's drivers read it for the term-end statement
        (`<run>/next-validators.json`, validator_keys.next_set; docs/keys-and-identity.md):
        each validator's Falcon key as its key holder holds it now (a holder restarted during the term brings its new
        key in here), else the key it has this term. Written when the term is ready and again just before its end."""
        import validator_keys as VK
        run = directory / 'run'
        if not run.is_dir():
            return None

        def sealed():
            # A validator already signed its term-end statement over the published set (a stop export after a crash
            # signs at once): the set is sealed. A key holder that restarts after that joins at the next handover
            # (genesis.py holder_authority: it sits the next term out), never by changing what was signed.
            return any(run.glob('end-[0-3].json')) and (run / VK.NEXT_SET_FILE).exists()
        if sealed():
            return None
        authority = (directory / 'genesis' / 'authority.bin').read_bytes()
        at = 76 + 4 * len(F.MARKETS) + G.ACCOUNTS * F.FALCON_PUBLIC
        current = [authority[at + i * (F.FALCON_PUBLIC + 8):at + i * (F.FALCON_PUBLIC + 8) + F.FALCON_PUBLIC]
                   for i in range(F.VALIDATORS)]
        # The weights this term's genesis gives them (--weights; the next term keeps them).
        weights = [struct.unpack_from('<Q', authority, at + i * (F.FALCON_PUBLIC + 8) + F.FALCON_PUBLIC)[0]
                   for i in range(F.VALIDATORS)]
        publics, instances = list(current), None
        # The committee's identity keys (docs/keys-and-identity.md): this term's, and a holder that made a
        # new one (it restarted) brings it in with its new Falcon key.
        identity = SS.authority_identity(authority)
        identities = [identity[i * 32:(i + 1) * 32] for i in range(F.VALIDATORS)] if identity else None
        if self.validator_keys:
            instances = [None] * F.VALIDATORS
            for i in range(F.VALIDATORS):
                try:
                    held = VK.Holder(self.validator_keys, i, timeout=5).public()
                    publics[i], instances[i] = held['falcon'], held['instance']
                    if identities is not None and held.get('slh'):
                        identities[i] = held['slh']
                except (OSError, RuntimeError, ValueError) as error:
                    self.log('validator-holder-unreachable', term=number, validator=i, error=str(error)[:120])
        rotate = self.root / 'rotate-validator'
        if getattr(self.args, 'test_hooks', False) and rotate.exists():
            # TEST (--test-hooks): validator V's recipe key rotates (genesis.py
            # rotated_validator): the next set names its fresh public key, and the next genesis takes it
            # (--test-rotated) once the term-end statements signed it.
            index = int(rotate.read_text().strip())
            publics[index] = G.rotated_validator(F.Falcon(G.falcon_path()), index)[1]
            self.pending_rotation = index
        out = VK.next_set(list(zip(publics, weights)), instances, identities)
        # Check and write under the handover lock (VK.next_set_lock), which every driver holds from reading the set
        # to writing its term-end statement (cb_live_term_gpu.sign_end): a driver can never sign one set while this
        # replaces it with another (the end_link mismatch, state-lost). The holders are asked above, outside it.
        with VK.next_set_lock(run):
            if sealed():
                return None
            draft = run / (VK.NEXT_SET_FILE + '.tmp')
            draft.write_text(json.dumps(out, indent=1) + '\n')
            draft.replace(run / VK.NEXT_SET_FILE)
        changed = [i for i in range(F.VALIDATORS) if publics[i] != current[i]]
        if changed:
            self.log('next-validators-changed', term=number, validators=changed, digest=out['digest'])
        if number is not None:
            # TEST (L1SVC_TEST_DEPRECATE="SCHEME@TERM"): the deprecation TERM starts with, asked of the term before's
            # validators at its end (the certified way), as an operator's request_deprecation does.
            test = deprecated_from((), number + 1) & ~deprecated_from((), number)
            if test:
                self.request_deprecation(test, directory)
        return out

    def request_deprecation(self, add, directory=None):
        """Ask this market's validators to start the next term with the schemes `add` (bit 1 << scheme id) deprecated:
        each term driver passes it to its card at the term end (cb_live_term_gpu.sign_end), which adds it to the set the
        export hash binds only when the committee has identity keys; the next term then opens with it only when more
        than two thirds of the weight SLH-signed that end (docs/keys-and-identity.md). Takes effect at
        the next term: an operator ends this one at once (POST /v1/l1/admin/rollover)."""
        if add & ~F.DEPRECABLE or not add:
            raise ValueError('deprecate: ed25519 and/or falcon')
        directory = directory or (self.term.run_dir.parent if self.term else None)
        if directory is None or not (directory / 'run').is_dir():
            raise RuntimeError('no running term to end with the deprecation')
        path = directory / 'run' / 'next-deprecation.json'
        current = 0
        try:
            current = int(json.loads(path.read_text()).get('add') or 0)
        except (OSError, ValueError, TypeError):
            pass
        draft = path.with_name(path.name + '.tmp')
        draft.write_text(json.dumps(dict(add=current | add)) + '\n')
        draft.replace(path)
        self.log('deprecation-requested', add=current | add, term=self.term.number if self.term else None)
        return current | add

    def disk_view(self):
        """The validators' background-writer counts this term (run/disk-{v}.json, written by each driver's HostFiles
        thread), read at most every DISK_VIEW_S: {validator: dict} with only those that have one."""
        term = self.term
        now = time.monotonic()
        cached = getattr(self, '_disk_view', None)
        if cached and cached[0] is term and now - cached[1] < DISK_VIEW_S:
            return cached[2]
        view = {}
        if term is not None:
            for v in range(VALIDATORS):
                try:
                    view[str(v)] = json.loads((term.run_dir / f'disk-{v}.json').read_text())
                except (OSError, ValueError):
                    pass
        self._disk_view = (term, now, view)
        return view

    def rejoin_ready(self, term):
        """A term with validators sitting it out (Term.absent): once each of their key holders answers (a new holder
        with a fresh Falcon key, or one that was only unreachable at the genesis), publish the next set and say whether
        it names every one of them as its holder holds it now: then this term should end, so the next one has them
        back. Without this the range ring's term (no capacity, no automatic rollover) ran on three validators until an
        admin rollover, with no spare fault. A set already sealed (a validator signed its statement) is not changed:
        they rejoin at the handover after."""
        import validator_keys as VK
        held = {}
        for i in term.absent:
            try:
                held[i] = VK.Holder(self.validator_keys, i, timeout=2).public()['falcon']
            except (OSError, RuntimeError, ValueError):
                return None
        self.publish_next_validators(term.directory, term.number)
        named = SS.read_next_set(term.run_dir / VK.NEXT_SET_FILE)
        row = F.FALCON_PUBLIC + 8
        if named is None or any(named[i * row:i * row + F.FALCON_PUBLIC] != held[i] for i in term.absent):
            return None
        return sorted(held)

    def last_identities(self):
        """The validators' Falcon key digests in the newest term genesis before this one (after a gateway restart)."""
        for d in sorted((self.root / 'terms').glob('[0-9]*'), reverse=True)[1:]:
            try:
                held = json.loads((d / 'genesis' / 'manifest.json').read_text()).get('validator_keys')
            except (OSError, ValueError):
                continue
            return [v['falcon_sha256'] for v in held['validators']] if held else None
        return None

    # -- terms --
    def adoption_pending(self):
        """Whether the newest built term is a spot chain's terminal one whose end carries the unified chain's adoption
        opening (the unified contract 16.6): a market declared unified opens it next."""
        found = [d for d in self.root.glob('terms/[0-9]*') if d.name.isdigit() and (d / 'genesis' / 'manifest.json').exists()]
        if not found:
            return False
        last = max(found, key=lambda d: int(d.name))
        end = last / 'end.json'
        return (last / 'terminal.json').exists() and end.exists() and bool(json.loads(end.read_text()).get('adoption'))

    def start_term(self, number, opening, previous, anchor, mark=None, link=None):
        if opening.get('adoption') and not getattr(self, 'unified', False):
            # The spot chain ended terminal (contract 16.6): its next term is the unified chain's, on its bundle. This
            # market opens no further spot term (a spot sink would refuse it: the statements signed A).
            reason = (f'the spot chain {self.symbol} ended terminal at term {number - 1}: the unified chain adopts it '
                      f'(restart with --market {self.symbol}=ID:UNIFIED_BUNDLE:DEVICES:PORT:unified, no --spot-terminal)')
            raise StateMismatch(reason, dict(source='none', agreed=True, halt='adopted', firstDifference=reason,
                                             adoption=opening['adoption']))
        if getattr(self, 'unified', False) and opening.get('spot'):
            reason = 'a spot chain\'s opening on a market declared unified: end its last term with --spot-terminal first'
            raise StateMismatch(reason, dict(source='none', agreed=False, halt='not-adopted', firstDifference=reason))
        self.log('term-genesis', term=number)
        tamper = self.root / 'tamper-next-opening'
        if self.args.test_hooks and tamper.exists() and opening.get('collateral'):
            # TEST (--test-hooks): a gateway that lies about the opening after the previous term's validators signed
            # it: one balance changed in the manifest the sinks load. Every sink must refuse it (opening check).
            tamper.unlink()
            opening = dict(opening, collateral=[opening['collateral'][0] + 1] + list(opening['collateral'][1:]))
            self.log('TEST-tampered-opening', term=number, account=0)
            link = dict(link, tampered=True) if link else link
        corpus, manifest = self.corpus_for(number, previous, opening, anchor, link)
        directory = corpus.parent
        # The opening proof (docs/runtime.md): the previous term's end, signed on its
        # validators' cards; each sink checks it against what it loads before it executes anything.
        if link is not None and manifest['opening_sha256'] != link['export_hash'] and not link.get('tampered'):
            raise RuntimeError(f'term {number}: the opening is not the one the previous term signed')
        authority = (corpus / 'authority.bin').read_bytes()
        if link is not None and SS.validator_set_hash(SS.authority_validators(authority, G.ACCOUNTS),
                                                      SS.authority_identity(authority)).hex() != link['next_set']:
            # The genesis builder must take the committee the previous term's quorum handed over (its next validator set).
            raise RuntimeError(f'term {number}: the genesis committee is not the next validator set the previous term signed')
        tamper = self.root / 'tamper-next-slh'
        if self.args.test_hooks and tamper.exists() and link is not None and link.get('identities'):
            # TEST (--test-hooks; docs/keys-and-identity.md): the opening proof's SLH trailer spoiled
            # after the validators signed: 'corrupt' one signature (reason 11), 'drop' the signers to the first two
            # (reason 12), 'strip' the trailer (reason 13, a deprecated set). Every sink must refuse the opening.
            mode = tamper.read_text().strip()
            tamper.unlink()
            link = dict(link)
            if mode == 'corrupt' and link.get('slh'):
                v, signature = link['slh'][0]
                link['slh'] = [[v, ('%02x' % (int(signature[:2], 16) ^ 1)) + signature[2:]]] + list(link['slh'][1:])
            elif mode == 'drop':
                link['slh'] = list(link.get('slh') or [])[:2]
            elif mode == 'strip':
                link.pop('identities', None)
                link.pop('slh', None)
            self.log('TEST-tampered-slh', term=number, mode=mode)
        # A chain's first term (no chain in its opening) has its chain nonce in its network field (genesis.py): the
        # proof carries it for the card's check.
        (corpus / 'opening-proof.bin').write_bytes(SS.proof_bytes(
            number, link, manifest.get('chain_nonce') if link is None and manifest.get('chain') is None else None))
        (directory / 'link.json').write_text(json.dumps(link) + '\n')
        term = Term(number, directory, manifest, mark)
        if manifest.get("spot"):
            term.market.genesis_keys = SS.authority_root_keys(authority, G.ACCOUNTS)
        if self.row_proofs:
            (directory / 'row-proofs').touch()   # for other clients of this term (l1_client.py --term-dir)
        if self.certificates:
            with self.falcon_lock:
                if self.falcon is None:
                    self.falcon = F.Falcon(G.falcon_path())
                term.cert_keys, term.cert_weights = certificate_keys((corpus / 'authority.bin').read_bytes(),
                                                  manifest.get('accounts') or len(manifest['collateral']),
                                                  term.genesis, self.falcon)
        # As rolling_release.py: nothing TC_, CUDA_ or PYTHON from this process's own environment reaches the
        # endpoints; the profile, its overlays and --set decide every switch.
        env = driver_environment()
        transfer = bool(manifest.get('marketTransfer'))
        if self.args.fake_chain:
            bundle, environment, cubin, bridge = next(iter(self.formats.values()))   # the stand-in runs either format
        elif transfer in self.formats:
            bundle, environment, cubin, bridge = self.formats[transfer]
        else:
            # Never a loop of failing terms: the market halts until it is started with a bundle of this format.
            raise StateMismatch(f'term {number}: its opening {"has" if transfer else "has no"} the transfer section and no '
                                f'bundle of that format was given (--transfer-bundle)', dict(halt='bundle-format', term=number))
        env.update(environment)
        host_dir = getattr(self.args, 'card_host_dir', None)
        if host_dir:
            env['TC_CARD_HOST_DIR'] = host_dir
        if getattr(self, 'weekly', False):
            # Per-term path, never inherited by another market or the next roll.
            path = directory / 'next-week.json'
            OG.durable_replace(path, b'null', 0o644)
            env['TC_TERM_RELIST_JSON'] = str(path)
        if 'TC_TERM_RELIST_JSON' in os.environ:
            env.setdefault('TC_TERM_RELIST_JSON', os.environ['TC_TERM_RELIST_JSON'])
        proposal = env.get('TC_TERM_RELIST_JSON')
        if proposal and not proposal.lstrip().startswith('{'):
            env['TC_TERM_RELIST_JSON'] = str(Path(proposal).resolve())
        env.pop('TC_TERM_LIVE_REFERENCE', None)
        env['TC_TERM_SERVICE'] = '1'
        env.pop('TC_TERM_SPOT_TERMINAL', None)
        if getattr(self, 'spot_terminal', False) and self.spot and not getattr(self, 'unified', False):
            # The spot chain's last term (contract 16.2, 16.6): its validators end it terminal (each driver's
            # tc_live_sink_end_terminal; the stand-in's sign_end). The marker tells the end (end_link, chain_state)
            # that the statements sign the adoption digest, across a restart of this gateway too.
            env['TC_TERM_SPOT_TERMINAL'] = '1'
            (directory / 'terminal.json').write_text(json.dumps(dict(term=number, market=self.market_id,
                                                                     symbol=self.symbol)) + '\n')
            self.log('spot-terminal-term', term=number)
        # A validator that sits this term out (genesis.py holder_authority: its key holder lost the key the previous
        # term named for it): no process of it runs (cb_term_bridge_process_gpu.py; docs/runtime.md,
        # "A validator that lost its memory"); it comes back with its holder's new key at the next term.
        absent = [i for i, v in enumerate((manifest.get('validator_keys') or {}).get('validators') or []) if v.get('absent')]
        env.pop('TC_TERM_ABSENT', None)
        if absent:
            env['TC_TERM_ABSENT'] = ','.join(map(str, absent))
            self.log('validators-sit-out', term=number, validators=absent)
        term.absent = absent
        if self.args.fake_chain:
            env.update({k: v for k, v in os.environ.items() if k.startswith(('FAKE_CHAIN_', 'TRAFFIC_'))})
        if getattr(self.hub.bridge, 'mode', None) == 'validators':
            # The bridge run by the validators (decision 8): what each validator host reads and where its board's
            # files are (pinned/bundle/driver/bridge_validators.py). Only public values: the chain id, the program,
            # the mint, each validator's own source.
            if getattr(self.hub, 'shared', None) and self.symbol not in (getattr(self.args, 'transfer_hold', None) or ()):
                # A held market (--transfer-hold) takes no part in the registry: its chain may differ from the one the
                # registry names (a re-anchor since the others activated), and it moves no transfers until released.
                self.hub.shared.configure(self,term,self.hub.fixture_transfer_keys)
                env['TC_TRANSFER_PUBLIC_ROWS'] = str(term.run_dir / 'certified-rows')
            if getattr(self.hub, 'shared', None) and self.args.fake_chain:
                env['TC_TERM_MARKET_TRANSFER'] = '1' if term.market.transfer else '0'   # held ones too
            config = self.bridge_config(manifest)
            if getattr(self.args, 'market_transfer', None):
                if bool(manifest.get('marketTransfer')) != (env.get('TC_TERM_MARKET_TRANSFER') == '1'):
                    raise ValueError('this term needs the bundle for its certified opening format')
                if 'marketTransfer' not in manifest and self.symbol not in (self.args.transfer_hold or ()):
                    registry = BV.parse_group(self.args.market_transfer.read_bytes())
                    if registry['home'] != self.hub.chains[0].market_id:
                        raise ValueError('the first configured market must be home at activation')
                    env['TC_TERM_TRANSFER_ACTIVATION'] = str(self.args.market_transfer.resolve())
                elif self.transfer_upgrade(manifest) is not None:
                    # An activated chain whose approved registry has grown (docs/markets.md
                    # section 2a): its validators sign the successor opening with G' at this term's end (the driver's
                    # tc_live_sink_upgrade_transfer for a v7 predecessor; fake_chain.py sign_end).
                    env['TC_TERM_TRANSFER_ACTIVATION'] = str(self.args.market_transfer.resolve())
            (directory / 'bridge-config.json').write_text(json.dumps(config))
            env['TC_BRIDGE_CONFIG'] = str(directory / 'bridge-config.json')
            env['TC_BRIDGE_DIR'] = str(term.run_dir / 'bridge')
            # Each validator's signed withdraw facts, kept across terms (bridge_validators.BoardHost).
            env['TC_BRIDGE_FACTS'] = str(self.root / 'bridge-facts')
        term.ring = self.ring
        term.total_ranges = None if self.ring else 1 + int(env['TC_TERM_ARRIVAL_SPARE_RANGES'])
        command = [sys.executable, '-B', 'cb_term_bridge_process_gpu.py', str(cubin), str(bridge),
                   '--devices', self.devices, '--funded-corpus', str(corpus), '--funded-keys', str(corpus / 'keys'),
                   '--stream-ranges', '1', '--prepare-policy', 'maximal', '--range-interval-ms', '0',
                   '--timeout', str(10 ** 9), '--service-port', str(self.client_port),
                   '--output-dir', str(term.run_dir)]
        if self.args.roster:
            command += ['--roster', MH.Roster.load(self.args.roster).market(self.market_id).ref()]
        if self.args.fake_chain:
            command = [sys.executable, str(HERE / 'fake_chain.py')] + command[3:]
        driver = HERE.parent / 'pinned/bundle/driver' if self.args.fake_chain else bundle / 'driver'
        if host_dir and not self.args.profile:
            # The benchmark can reuse prebuilt native bundles with the current Python driver.
            command[2] = str(HERE.parent / 'pinned/bundle/driver/cb_term_bridge_process_gpu.py')
        log = (directory / 'run.log').open('ab')
        term.proc = subprocess.Popen(command, cwd=driver, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        (self.root / 'term.pid').write_text(str(term.proc.pid))
        self.install_term(term)
        deadline = time.monotonic() + self.args.start_timeout
        while not (term.run_dir / 'public-0.json').exists() or len(list(term.run_dir.glob('ready-*'))) < 5:
            if term.proc.poll() is not None:
                raise RuntimeError(f'term {number} exited before it was ready ({term.proc.returncode})')
            if self.hub.stop.is_set():
                raise RuntimeError(f'term {number}: stopping before it was ready')
            if time.monotonic() > deadline:
                raise RuntimeError(f'term {number} was not ready in {self.args.start_timeout} s')
            time.sleep(0.2)
        term.leader = json.loads((term.run_dir / 'public-0.json').read_text())['body_port']
        self.publish_next_validators(term.directory, term.number)
        self.log('term-ready', term=number, genesis=manifest['genesis'], leader_port=term.leader)
        # The bootstrap range: every account's session grant, which the leader places in range 0.
        waits = []
        for n, request in enumerate(self.bootstrap_requests(corpus, manifest)):
            pend = Pending(hashlib.sha256(request).digest(), request, None, 'grant')
            with self.hub.lock:
                self.pending[pend.identity] = pend
            self.send(pend)
            waits.append(pend)
            if n % BOOTSTRAP_BURST == BOOTSTRAP_BURST - 1:
                time.sleep(BOOTSTRAP_PAUSE_S)
        deadline = time.monotonic() + self.args.start_timeout
        # A bootstrap of Falcon sessions is three requests a grant (KEY parts, GRANT_KEYED): the settle time grows with it
        # (1,024 requests or fewer: as before), so the first resend of everything is not made while range 0 still fills.
        settle_s = BOOTSTRAP_SETTLE_S * max(1.0, len(waits) / 1024)
        for attempt in range(3):
            settled = time.monotonic() + settle_s
            while time.monotonic() < settled and not all(p.done.is_set() for p in waits):
                if self.hub.stop.is_set():
                    raise RuntimeError(f'term {number}: stopping during the bootstrap')
                time.sleep(0.05)
            missing = [p for p in waits if not p.done.is_set()]
            if not missing:
                break
            # Repair first: a grant whose row came (its reply held for its certificate or proof, or waiting for an
            # earlier position) or lies in a range the repairer is still filling is not sent again. Once range 0
            # (the bootstrap) is known, the repairer asks for every frame missing from the known ranges; after it
            # has filled them (or BOOTSTRAP_SETTLE_S more), only a grant in no range at all is sent again: a copy of
            # a grant the leader already placed only takes a row (and, while range 0 is open, a bootstrap slot).
            # While range 0 is still open nothing tells a lost grant from a placed one: all are sent again.
            known = 0 in term.ranges
            if known:
                filled = time.monotonic() + BOOTSTRAP_SETTLE_S
                while time.monotonic() < filled and not self.hub.stop.is_set():
                    with self.hub.lock:
                        if all(len(r['rows']) >= r['width'] for r in term.ranges.values()):
                            break
                    time.sleep(0.05)
            with self.hub.lock:
                seen = {i for r in term.ranges.values() for i in r['ids'].values()}
            resend = [p for p in missing if not p.done.is_set() and p.reply is None
                      and not (known and p.identity in seen)]
            self.log('bootstrap-resend', term=number, missing=len(missing), resent=len(resend), range0=known,
                     attempt=attempt + 1)
            for n, pend in enumerate(resend):
                self.send(pend)
                if n % BOOTSTRAP_BURST == BOOTSTRAP_BURST - 1:
                    time.sleep(BOOTSTRAP_PAUSE_S)
        for pend in waits:
            if not pend.done.wait(max(0.1, deadline - time.monotonic())) or pend.reply is None:
                raise RuntimeError(f'term {number}: bootstrap grant without a committed reply')
        # With Falcon deprecated (docs/keys-and-identity.md) a Falcon-only root's grant is SCHEME_REFUSED:
        # the bootstrap's one request (genesis.py) is expected to be.
        falcon_off = int(term.manifest.get('deprecated') or 0) >> F.SCHEMES['falcon'] & 1
        refused = [p.reply['admission'] for p in waits if p.reply['admission'] != APPLIED and
                   not (falcon_off and p.reply['admission'] == SCHEME_REFUSED)]
        if len(refused) > sum(p.attempts > 1 for p in waits):
            raise RuntimeError(f'term {number}: bootstrap grants refused ({sorted(set(refused))})')
        # The resting orders, sessions and nonces of the term before are the sink's opening itself (the chain
        # loads them, in their priority and with their ids): nothing is placed again or granted again here.
        held = self.symbol in (getattr(self.args, 'transfer_hold', None) or ())
        if getattr(self.hub, 'shared', None) and not held:
            self.hub.shared.register(term)
        if getattr(self, 'weekly', False):
            import weekly as WK
            with self.hub.lock:
                WK.select(self, manifest['relist'])
                self.weekly_manifest = manifest
                if self.hub.credit:
                    self.hub.credit.weekly_open(self)
                term.open = True
        else:
            term.open = True
        if getattr(self.hub, 'shared', None) and not term.market.transfer and not held:
            # A base-format term of an activating fleet ends at once (its end statement activates); a held market's
            # terms run on as before (--transfer-hold).
            self.rollover_wanted.set()
        self.log('term-open', term=number, carried=len(manifest['resting']), sessions=len(manifest['sessions']),
                 executed=manifest['executed'])
        if self.oracle is not None:
            self.oracle.on_term_open(term)
        self.hub.bump()

    def transfer_upgrade(self, manifest):
        """The approved registry G' (--market-transfer) when the term `manifest` opens is on an older registry G that G'
        upgrades (docs/markets.md: only additions; bridge_validators.group_upgrade
        refuses anything else, and the service then refuses the term): its end takes G'. None when the term is not
        activated, is held, or already runs on G'."""
        approved = getattr(self.args, 'market_transfer', None)
        transfer = manifest.get('marketTransfer')
        if not approved or not transfer or self.symbol in (getattr(self.args, 'transfer_hold', None) or ()):
            return None
        group, running = approved.read_bytes(), bytes.fromhex(transfer['group'])
        if group == running:
            return None
        BV.group_upgrade(running, group)
        return group

    def install_term(self, term):
        """Replies and requests go to `term` from here on (its process has just started).

        A rollover requested before this point belonged to the previous term, and that term's end has answered it, so
        the request is cleared here. ChainLink.commit asks for the ranges-low rollover on every reply while a term's
        ranges are low, including the replies and certificates that arrive while that term is ending (after
        supervise has cleared the request). Without this clear, the next term ended as soon as it opened. The 9
        December card run showed it: every term after a ranges-low term ended at its term-open, with two ranges
        (position 1,026). An admin rollover posted while a term ends is likewise answered by that end.
        Commit takes the hub lock to read self.term, so any request made after this swap belongs to `term`; that
        includes the shared-USDC activation's rollover at term open."""
        with self.hub.lock:
            self.term = term
            self.nonces = {}
            self.pending = {}
            self.reset_queues()
            self.rollover_wanted.clear()

    def bridge_config(self, manifest):
        """The validators' bridge configuration for the term `manifest` opens. Its chainId is the chain that term's
        requests and withdraw facts sign (its manifest's), not bridge.chain_id: while a term starts, the running term
        is still the previous one (another chain across a re-anchor) or, the first term after a restart, none."""
        bridge, args = self.hub.bridge, self.args
        if args.bridge_sources:
            sources = args.bridge_sources.split(',')
            if len(sources) != 4:
                raise SystemExit('--bridge-sources: four sources, one a validator')
        elif args.bridge.startswith('fake:'):
            sources = [args.bridge] * 4
        else:
            sources = ['rpc:' + bridge.source.rpc_spec] * 4
        group = {}
        held = self.symbol in (getattr(args, 'transfer_hold', None) or ())
        # A held market's base-format term names no registry; the stand-in's TEST registry may not exist yet then
        # (SharedUsdc.configure makes it from the unheld markets' first terms).
        if getattr(args, 'market_transfer', None) and (not held or args.market_transfer.exists()):
            raw = args.market_transfer.read_bytes()
            registry = BV.parse_group(raw)
            roster, threshold = bridge.attesters()
            if threshold != 3 or roster != {key: 1 for key in registry['keys']}:
                raise ValueError('persistent transfer keys differ from the custody attester set')
            cluster = getattr(bridge.source, 'config', {}).get('genesis')
            if isinstance(bridge.source, B.FakeSolana):
                cluster = BV.b58encode(BV.sha(b'FAKE Solana genesis'))
            if cluster and BV.b58encode(registry['genesis']) != cluster:
                raise ValueError('transfer group names another Solana cluster')
            # The registry the term's opening names (its board's peers): the approved one, or for an activated chain
            # still on the registry it upgrades, that one, with the upgrade its end signs (transfer_upgrade).
            upgrade = self.transfer_upgrade(manifest)
            group['transferGroup'] = BV.sha(bytes.fromhex(manifest['marketTransfer']['group']) if upgrade else raw).hex()
            if upgrade is not None:
                group['transferUpgrade'] = BV.sha(upgrade).hex()
        # Worm stake from bridged AMBA (docs/worm.md): a VM-on market's validators also observe
        # the AMBA ledgers and release FUNDS_OUT from the AMBA vault, the AMBA mint the sink's config[96..128]
        # (core_b_bridge_board.cuh CONFIG_BYTES 128). Named only where the bridge's source has an AMBA mint.
        amba = {}
        if getattr(self, 'worm_vm_spec', None) or manifest.get('worm_vm') or manifest.get('spot') or \
                manifest.get('unified'):
            # The spot market's base side too (service_spot.py): its validators observe AMBA ledgers (kind 23's form,
            # into the base; "spot": also the keys waiting in keyless slots, AMBA opening deposits) and release a CASH
            # withdraw of AMBA from the AMBA vault.
            try:
                amba['ambaMint'] = bridge.source.mint('AMBA').hex()
            except (KeyError, ValueError):
                pass
            if manifest.get('spot') or manifest.get('unified'):
                amba['spot'] = True      # a unified chain's rows hold AMBA too (its opening deposits by kind 23)
                credit = getattr(self.hub, 'credit', None)
                if amba.get('ambaMint') and credit is not None and credit.exits_on():
                    # AMBA out of the credit pool into this market (pool_exits.py): each validator reads the pool's log
                    # and its own service's status, and names a recipient by any chain id the market ran under.
                    chain = BV.term_chain(manifest)
                    amba['poolExits'] = credit.exits_config(self.market_id,
                                                            [chain] + [c for c in self.past_chain_ids() if c != chain])
        # Mainnet: four providers (mainnet_source_refusals), and each observer offers a deposit only when a second
        # provider returns the same Ledger bytes (bridge_validators.Observer, crossCheck).
        return dict(chainId=BV.term_chain(manifest).hex(), program=bridge.source.program().hex(), **group,
                    mint=bridge.source.mint(B.MARKET_ASSET).hex(), **amba, sources=sources,
                    pollS=2.0 if args.bridge.startswith('fake:') else 6.0,
                    **({'crossCheck': True} if args.bridge.startswith('mainnet:') else {}))

    @staticmethod
    def bootstrap_requests(corpus, manifest):
        from core_b_funded_body import requests_from_kept_body
        return requests_from_kept_body((corpus / manifest['bootstrap']['file']).read_bytes())

    def end_term(self, reason):
        """Stop sending, wait for every reply, tell the endpoints where the term ends, wait for them; then take
        the next opening from the validators' own state (chain_state)."""
        term = self.term
        if getattr(self, 'sections', None) is not None and term.open and reason in ('rollover', 'rejoin'):
            # A unified chain (service_unified.SectionFeed.term_end): a ROLL for each spot section with fills since its
            # last roll, so its roll input never spans more than one term (the coordinator's cadence, 10 December).
            self.sections.term_end(term)
        with self.hub.lock:
            if getattr(self.hub,'shared',None) and term.market.transfer:
                self.hub.shared.retain_cut(self)
            term.open = False
        self.log('term-ending', term=term.number, reason=reason)
        self.publish_next_validators(term.directory, term.number)   # a key published during the term is signed at its end
        deadline = time.monotonic() + REPLY_WAIT_S * 2
        while time.monotonic() < deadline:
            with self.hub.lock:
                if not self.pending:
                    break
            time.sleep(0.05)
        end = term.market.position
        # What this gateway saw ordered: every request of its ranges, refused ones too (a range's width counts its
        # refused rows), or with open clients the certificate position of its last range. Kept for the log only:
        # the term's end is the leader's (below), which also counts other clients' requests after the last of ours.
        with self.hub.lock:
            ordered = sum(r['width'] for r in term.ranges.values())
            if self.open_clients and term.ranges and max(term.ranges) in term.certs:
                ordered = max(ordered, term.certs[max(term.ranges)]['position'])
        chain_end = None
        if term.proc.poll() is None:
            # The term ends where the leader is (docs/runtime.md):
            # "close" asks the leader's card to end at its own cursor, every request it placed from any client; the
            # leader's driver writes that end (position, ranges in use) to end-chain.json, and the followers cut
            # their ranges there, so they always agree. Before, this wrote its own count, and an end below the
            # chain's (another client's request last, or one of ours it never answered) failed the followers.
            try:
                self.publish_next_validators(term.directory, term.number)   # before the drivers sign the term-end statement
            except OSError as error:
                self.log('next-validators-failed', term=term.number, error=str(error)[:160])
            draft = term.run_dir / 'end-position.tmp'
            draft.write_text('close')
            draft.replace(term.run_dir / 'end-position')
            # The end of repairs: the leader's close-mode reply repair waits for it (repair_complete), and it is the
            # operator's word that the term has really ended (docs/runtime.md). This gateway is the operator: it writes
            # `terminal` in the run directory, which the leader's
            # driver turns into tc_term_funded_api_repair_finish once its ranges are cut at the end and every reply
            # was released. With open clients it waits --end-repair-grace seconds after the end first, so other
            # clients can still repair their last replies; an open leader refuses every client's terminal token.
            # A closed leader also takes the token from us, its registered client: it names the chain's last range
            # and a row of ours (`back` ranges before the end), and is sent every 0.5 s until the term exits (a copy
            # that came before the cut was refused; seen on the cards, 29 November).
            # Closed, with no row of ours near the end (no terminal token): the term ends by the stop path instead of
            # waiting for the end timeout; every validator exports the leader's end.
            token, terminal_at, no_token = None, None, False
            deadline = time.monotonic() + self.args.end_timeout
            while term.proc.poll() is None and time.monotonic() < deadline:
                if chain_end is None and (term.run_dir / 'end-chain.json').exists():
                    chain_end = json.loads((term.run_dir / 'end-chain.json').read_text())
                    token = None if self.open_clients else self.terminal_token(term, chain_end['ranges'])
                    terminal_at = time.monotonic() + (self.args.end_repair_grace if self.open_clients else 0)
                    self.log('term-end-chosen', term=term.number, position=chain_end['position'],
                             ranges=chain_end['ranges'], gateway_ordered=ordered, token=token is not None)
                    if token is None and not self.open_clients:
                        # No row of ours near the end, so no terminal token: the term ends by the stop path instead of
                        # waiting for the end timeout. Every validator executes through the leader's end and exports it
                        # (stop exports), so the end is the same agreed state without this gateway holding a row.
                        self.log('term-end-stop', term=term.number, reason='no terminal token')
                        no_token = True
                        break
                if terminal_at is not None and time.monotonic() >= terminal_at:
                    (term.run_dir / 'terminal').touch()
                    terminal_at = None
                if token:
                    self.sock.sendto(token, ('127.0.0.1', term.leader))
                try:
                    term.proc.wait(0.5 if chain_end and terminal_at is None else 0.05)
                except subprocess.TimeoutExpired:
                    pass
            if term.proc.poll() is None and not no_token:
                self.log('term-end-timeout', term=term.number)
        # Anything still running (the term-end timeout, no terminal token, a failed endpoint's survivors) is stopped:
        # its validators export their committed state on SIGTERM, which chain_state takes.
        stop_group(term.proc.pid, self.log)
        term.proc.wait()
        (self.root / 'term.pid').unlink(missing_ok=True)
        summary = dict(term=term.number, genesis=term.manifest['genesis'], end_position=end, reason=reason,
                       chain_end=chain_end, gateway_ordered=ordered, returncode=term.proc.returncode, mark=term.market.mark(), fills=len(term.market.fills),
                       started_ms=term.started_ms, ended_ms=int(time.time() * 1000))
        try:
            opening, anchor, state, link = self.chain_state(term.directory, term.manifest, term.market, term)
        except StateMismatch as mismatch:
            term.error = term.error or f'state mismatch: {mismatch}'
            self.close_term(term, dict(summary, state=mismatch.state))
            raise
        summary.update(carried=len(opening['resting']), open_positions=sum(1 for n in opening['net'] or () if n),
                       state=state)
        previous = link['previous'] if link else term.manifest['genesis'] if state['source'] != 'opening' else \
            term.manifest.get('previous')
        if self.pending_rotation is not None and link is not None:
            # TEST: the end statements signed the next set with the rotated key; every later genesis takes it.
            self.rotated = sorted(set(self.rotated) | {self.pending_rotation})
            (self.root / 'rotated.json').write_text(json.dumps(self.rotated))
            (self.root / 'rotate-validator').unlink(missing_ok=True)
            self.log('TEST-validator-rotated', validators=self.rotated, term=term.number + 1)
            self.pending_rotation = None
        (term.directory / 'end.json').write_text(json.dumps(dict(summary, **opening, anchor=anchor, link=link,
                                                                 next_previous=previous)) + '\n')
        self.close_term(term, summary)
        return term.number + 1, opening, previous, anchor, term.market.mark(), link

    def terminal_token(self, term, ranges):
        """The terminal repair token (closed leaders only: an open one refuses every client's) for a term the leader
        ended with `ranges` ranges in use: k = ranges, the proof the first row of our last range, `back` = ranges - 1
        - that range (bits 24-31 of `first`). None when we hold no row within 255 ranges of the end: a closed term
        then ends by the stop path (its validators' stop exports at the leader's end are the agreed state); the
        operator's `terminal` file ends an open leader's repairs."""
        with self.hub.lock:
            last = max(term.ranges) if term.ranges else None
            ids = term.ranges[last]['ids'] if last is not None else {}
            back = ranges - 1 - last if last is not None else -1
            if not ids or not 0 <= back <= 255:
                self.log('terminal-token-missing', term=term.number, ranges=ranges, last=last)
                return None
            return repair_probe(ranges, back << 24, 0, ranges, ids[min(ids)])

    def close_term(self, term, summary):
        with self.hub.lock:
            self.history.append(dict(summary, fills=term.market.all_fills() if hasattr(term.market, 'all_fills')
                                     else term.market.fills))
            self.history = self.history[-HISTORY_TERMS:]
            self.last_state = dict(summary['state'], term=term.number)
        term.ledger.close()
        self.log('term-ended', **summary)

    def chain_state(self, directory, manifest, market, term=None):
        """The next term's opening from the term's committed state as the validators exported it, never from this
        gateway's replay (docs/runtime.md): returns (opening, anchor, state verdict). service_state.recovery_verdict
        picks it: four
        identical exports (source chain), or the highest position at which validators holding a consensus quorum by
        weight exported identical states (source recovered: a validator crashed, the term was stopped), or, when the
        term never got all its endpoints ready (nothing can have executed), its own opening (source opening). Any
        difference (or a driver comparison that disagreed) is StateMismatch 'state-mismatch'; no quorum, or a
        committed reply or certificate of this gateway past the recovered state, is StateMismatch 'state-lost': the
        market halts. The replay is only a cross-check ('replay-mismatch')."""
        run = directory / 'run'
        weights = config_weights((directory / 'genesis' / 'authority.bin').read_bytes(),
                                 manifest.get('accounts') or len(manifest['collateral']))
        refused = sorted(run.glob('opening-refused-*.json'))
        if refused:
            # A sink refused this term's opening (its check on the card: docs/runtime.md): the opening is not the state
            # the previous term's validators signed. No term opens.
            why = [json.loads(f.read_text()) for f in refused]
            state = dict(source='none', agreed=False, halt='opening-refused', refusedBy=[w['validator'] for w in why],
                         firstDifference=f'the sinks refused the opening: {why[0].get("why")}', refusals=why)
            self.log('opening-refused', term=manifest['term'], validators=state['refusedBy'], why=why[0].get('why'))
            (directory / 'opening-refused.json').write_text(json.dumps(state) + '\n')
            raise StateMismatch(state['firstDifference'], state)
        if len(list(run.glob('ready-*'))) < 5:
            # Every endpoint waits for all five ready files before its ordering loop: no range ran.
            verdict = dict(status='opening', present=[], validators=[], header=None, raw=None, first_difference=None,
                           groups=[])
        else:
            verdict = SS.recovery_verdict(run, weights)
        checkpoint, from_opening = None, False
        held = self.symbol in (getattr(self.args, 'transfer_hold', None) or ())
        if verdict['status'] == 'lost' and ('marketTransfer' not in manifest or held) and \
                getattr(self.args, 'recover_checkpoint', False):
            # The manual fallback after a whole-box power loss (docs/runtime.md): no quorum of validators left the
            # term's state, so the operator opens the next chain from
            # the newest checkpoint a quorum certified. What was final after it is lost; it is logged, not refused.
            # A transfer market (v7) only when held (--transfer-hold): the new chain's id is in no transfer registry,
            # so it reopens on the base format, which resume_point allows only when no transfer ever moved.
            checkpoint = self.checkpoint_state(directory, manifest, run, weights)
            if checkpoint is not None and checkpoint['status'] in ('recovered', 'mismatch'):
                verdict = checkpoint
            else:
                # No usable checkpoint (none written yet: a loss in the term's first interval; or none certified and
                # whole): the term's own opening, which the previous term's statements prove (its link), as when no
                # range ran. Every decision of the term is lost; recorded below (lostAfter).
                verdict = dict(status='opening', present=verdict['present'], validators=[], header=None, raw=None,
                               first_difference=None, groups=verdict['groups'])
                from_opening = True
        driver = None
        if (run / 'summary.json').exists():
            driver = json.loads((run / 'summary.json').read_text())
            if driver.get('agreed') is False and verdict['status'] != 'mismatch':
                verdict = dict(verdict, status='mismatch', first_difference=driver.get('first_difference'))
        header = verdict['header']
        if verdict['status'] in ('agreed', 'recovered') and (header['genesis'] != manifest['genesis'] or
                                                             header['accounts'] < G.ACCOUNTS):
            verdict = dict(verdict, status='mismatch',
                           first_difference=f'the export belongs to genesis {header["genesis"]} with '
                                            f'{header["accounts"]} accounts')
        state = dict(source=None, validators=verdict['present'], agreed=verdict['status'] in ('agreed', 'recovered'),
                     recoveredFrom=verdict['validators'], groups=verdict['groups'],
                     quorum=f'weight {SS.weight_quorum(weights)} of {sum(weights)} (weights {weights})',
                     stopped=bool(header and header.get('stop')), firstDifference=verdict['first_difference'],
                     replayMatches=None, replayFirstDifference=None,
                     certificates=driver.get('certificates') if driver else None)
        if checkpoint is not None or from_opening:
            state['checkpoint'] = dict(source='opening' if from_opening else checkpoint.get('source'),
                                       directory=None if from_opening else checkpoint.get('checkpoint'),
                                       certificate=None if from_opening else checkpoint.get('certificate'),
                                       skipped=(checkpoint or {}).get('skipped'))
        chain = None
        if verdict['status'] in ('agreed', 'recovered') and verdict['raw'] is not None:
            group = manifest.get('marketTransfer')
            # A spot export keeps its format with a transfer section (spot_state.py): its header names the section.
            sectioned = bool(header.get('transferGroup')) if header['format'] == SS.FORMAT_SPOT else \
                header['format'] == SS.FORMAT_V7
            if bool(group) != sectioned:
                raise StateMismatch('transfer profile changed within the term', dict(state, halt='state-mismatch'))
            chain = SS.parse(verdict['raw'], header['accounts'], G.ACCOUNTS, market=manifest['market'],
                             group=bytes.fromhex(group['group']) if group else None)
            opening_ranges, exported_ranges = manifest.get('capped'), chain.get('capped')
            fields = ('pool', 'sigma', 'spread_bps')
            if ((opening_ranges is None) != (exported_ranges is None) or
                    opening_ranges is not None and any(opening_ranges[k] != exported_ranges[k] for k in fields)):
                raise StateMismatch('range terms differ from genesis', dict(state, halt='state-mismatch'))
            if chain.get('relist') != manifest.get('relist'):
                raise StateMismatch('weekly contract differs from genesis', dict(state, halt='state-mismatch'))
            executed = chain['executed']
        elif verdict['status'] in ('agreed', 'recovered', 'opening'):
            executed = int(manifest.get('executed') or 0)    # the quorum executed no range: the term's opening
        lost = None
        from_checkpoint = checkpoint is not None and verdict is checkpoint
        if verdict['status'] in ('agreed', 'recovered', 'opening') and not (from_checkpoint or from_opening):
            # What this gateway was told is inside the recovered state: its committed replies (every one came with
            # its range's certificate), and every certificate it verified.
            if market.position > executed:
                lost = (f'this gateway holds a committed reply at position {market.position}, past the recovered '
                        f'state (executed {executed})')
            certs = term.certs if term is not None else {}
            top = max(certs.values(), key=lambda c: c['position']) if certs else None
            at = header['position'] if header and verdict['raw'] is not None else 0
            if top is not None and top['position'] > at:
                lost = lost or (f'a certificate of range {top["range"]} (position {top["position"]}) is past the '
                                f'recovered state (position {at})')
            same = next((c for c in certs.values() if c['position'] == at), None) if chain is not None else None
            if same is not None and (same['stateRoot'], same['node']) != (header['state_root'], header['node']):
                verdict = dict(verdict, status='mismatch',
                               first_difference=f'the recovered state at position {at} is not the one certified')
        if verdict['status'] == 'mismatch':
            state.update(source='none', agreed=False, halt='state-mismatch')
            self.log('state-mismatch', term=manifest['term'], validators=verdict['present'],
                     first_difference=verdict['first_difference'])
            (directory / 'state-mismatch.json').write_text(json.dumps(state) + '\n')
            raise StateMismatch(verdict['first_difference'], state)
        if from_checkpoint or from_opening:
            # What this gateway was told past the checkpoint (or the term's opening) is what the fallback loses.
            certs = term.certs if term is not None else {}
            top = max((c['position'] for c in certs.values()), default=0)
            state['checkpoint']['lostAfter'] = dict(gatewayPosition=market.position, checkpointExecuted=executed,
                                                    certifiedPosition=top,
                                                    checkpointPosition=header['position'] if from_checkpoint else 0)
            if from_checkpoint:
                self.log('state-from-checkpoint', term=manifest['term'], checkpoint=checkpoint.get('checkpoint'),
                         source=checkpoint.get('source'), validators=verdict['validators'],
                         position=header['position'], gateway_position=market.position,
                         skipped=checkpoint.get('skipped'))
            else:
                self.log('state-from-opening', term=manifest['term'], executed=executed, gateway_position=market.position,
                         certified_position=top, skipped=state['checkpoint']['skipped'],
                         lost='every decision of the term: no usable checkpoint, the term reopens from its own opening')
        if verdict['status'] == 'lost' or lost:
            reason = lost or (f'no consensus quorum ({state["quorum"]}) of validators left an identical committed '
                              f'state: exports {verdict.get("groups")}')
            if checkpoint is not None:
                reason += f'; no usable checkpoint: {checkpoint.get("skipped")}'
            state.update(source='none', agreed=False, halt='state-lost', firstDifference=reason)
            self.log('state-lost', term=manifest['term'], validators=verdict['present'], reason=reason)
            (directory / 'state-lost.json').write_text(json.dumps(state) + '\n')
            raise StateMismatch(reason, state)
        mark, k = market.mark() or 0, getattr(market.book, 'k', 0)      # (a spot book has no k: never settled)
        link = None
        if chain is not None:
            raw = verdict['raw']
            # A checkpoint carries no term-end statements (it is not a term's end): the next term opens a new chain
            # from it, which only the operator's --reanchor-chain allows (the fallback is manual).
            link = None if from_checkpoint else self.end_link(directory, manifest, header, raw, verdict['validators'],
                                                              weights, state)
            rows, resting = chain['rows'], chain['resting']
            cursors, sessions, opened = chain['cursors'], chain['sessions'], chain['opened']
            # A TC_WORM_VM market's v2 bank (Slice 3): its section as the validators exported it, carried into the
            # next opening (staged parts and the open tick group are not in it: term-local).
            chain_vm = chain.get('worm_vm')
            if chain_vm is None and manifest.get('worm_vm'):
                raise StateMismatch('the export of a market with a v2 bank carries none',
                                    dict(state, source='none', agreed=False, halt='state-mismatch',
                                         firstDifference='the export carries no v2 bank'))
            settlement = chain.get('settlement')      # the market's phase and record (export v4; None: Open)
            credit = credit_of(chain)                 # a TC_CREDIT market's line (docs/markets.md)
            if credit is None and credit_of(manifest) is not None:
                raise StateMismatch('the export of a market with a credit line carries none',
                                    dict(state, source='none', agreed=False, halt='state-mismatch',
                                         firstDifference='the export carries no credit line'))
            oracle = oracle_of(chain)                 # a TC_ORACLE_CASH market's totals (docs/oracle.md)
            if oracle is None and oracle_of(manifest) is not None:
                raise StateMismatch('the export of a market with oracle cash carries no oracle totals',
                                    dict(state, source='none', agreed=False, halt='state-mismatch',
                                         firstDifference='the export carries no oracle totals'))
            anchor = (header['position'], header['node'])
            source = 'checkpoint' if from_checkpoint else 'chain' if verdict['status'] == 'agreed' else 'recovered'
            state.update(source=source, sha256=header['sha256'], position=header['position'], node=header['node'],
                         stateRoot=header['state_root'])
            replay = market.state_words(header['accounts'])
            # The gateway's replay holds no v2 bank: it is compared with the export's words before the v2 section.
            words_only = WV.split(raw)[0]
            state['replayMatches'] = words_only == replay
            if words_only != replay:
                state['replayFirstDifference'] = SS.first_word_difference(words_only, replay, header['accounts'])
                self.log('replay-mismatch', term=manifest['term'], first_difference=state['replayFirstDifference'])
            if source == 'recovered' or state['stopped']:
                self.log('state-recovered', term=manifest['term'], validators=verdict['validators'],
                         position=header['position'], stop=header.get('stop'), groups=verdict['groups'])
        else:
            # Nothing executed by a quorum: the next term replaces this one: the same opening, after the same previous
            # term and anchor, proved by the same statements (this term's own link).
            m = manifest
            rows = ([list(r) for r in US.state_of_opening(m).rows] if m.get('unified') else
                    SP.rows_of(m) if m.get('spot') else
                    [[n, c, s_, r] for n, c, s_, r in zip(m['net'], m['collateral'], m['sent'], m['received'],
                                                          strict=True)])
            resting, cursors, sessions = m.get('resting') or [], m.get('cursors') or {}, m.get('sessions') or []
            opened = {}
            chain_vm = m.get('worm_vm')               # the replaced term's own carried v2 bank (none: none)
            settlement = m.get('settlement')
            credit = credit_of(m)
            oracle = oracle_of(m)
            anchor = (m['anchor']['position'], m['anchor']['node']) if m.get('anchor') else None
            own = directory / 'link.json'
            link = json.loads(own.read_text()) if own.exists() else None
            state.update(source='opening', position=0, executed=executed)
            self.log('state-recovered', term=manifest['term'], validators=verdict['validators'], position=0,
                     source='opening', reason='no usable checkpoint (--recover-checkpoint)' if from_opening else
                     'no range executed')
        adopted = None
        if self.carry_positions:
            carried = manifest.get('chain_id') or manifest['genesis']
            if state['source'] == 'opening':
                carried = manifest.get('chain')        # the replaced term's own opening (none: a chain's first term)
            authority_bytes = (directory / 'genesis' / 'authority.bin').read_bytes()
            successor = (chain or manifest).get('marketTransfer')
            if (successor is None and link and getattr(self.args, 'market_transfer', None) and
                    not manifest.get('unified') and     # one chain: no transfer registry (service_unified.py)
                    self.symbol not in (getattr(self.args, 'transfer_hold', None) or ())):   # a held market did not activate
                successor = SS.initial_transfer(self.args.market_transfer.read_bytes(),
                                                SP.TRANSFER_BASE if manifest.get('spot') else 6 if oracle else 5 if credit
                                                else 4)
            elif successor is not None and chain is not None and link and (upgrade := self.transfer_upgrade(manifest)):
                # The end statements signed the successor with the upgraded registry (end_link checked them).
                successor = SS.upgrade_transfer(successor, upgrade)
                self.log('transfer-registry-upgraded', term=manifest['term'] + 1, groupId=BV.sha(upgrade).hex(),
                         added=[m for m, _, _ in BV.parse_group(upgrade)['peers']
                                if m not in {lane['marketId'] for lane in manifest['marketTransfer']['lanes']}])
            economics = dict(collateral=[r[1] for r in rows], net=[r[0] for r in rows], received=[r[3] for r in rows],
                             sent=[r[2] for r in rows], resting=resting)
            if manifest.get('unified'):
                # A unified chain (service_unified.py; contract 14.5): the next opening is the export's state as it
                # stands (no roll: grid rolls are in-term ROLL imports), or, when nothing executed, this term's own.
                symbols = dict(manifest['unified'].get('symbols') or {})
                feed = getattr(self, 'sections', None)
                if feed is not None:
                    symbols.update({str(k): v for k, v in feed.symbols.items()})
                if chain is not None:
                    fields = US.next_opening(chain, {int(k): v for k, v in symbols.items()})
                else:
                    fields = {k: manifest[k] for k in ('collateral', 'net', 'received', 'sent', 'unified')}
                    fields['unified'] = dict(fields['unified'], symbols=symbols)
                economics = dict(collateral=fields['collateral'], net=fields['net'], received=fields['received'],
                                 sent=fields['sent'], resting=[], unified=fields['unified'])
                if chain is None and manifest.get('adoption'):
                    # An adoption term that executed nothing is replaced by the same opening, proved by the same
                    # terminal statements (its link): the record stays (contract 16.4).
                    economics['adoption'] = manifest['adoption']
            elif manifest.get('spot') and chain is not None and link is not None and \
                    (directory / 'terminal.json').exists():
                # The spot chain's terminal term (contract 16.3, 16.6): the next opening is the unified chain's adoption
                # of the agreed export, the one the statements signed (A); no roll, every order kept in priority.
                import unified_adopt as UA
                br = SS.carried_bridge_recipients(manifest, chain, authority_bytes, bytes.fromhex(carried))
                adopted = UA.terminal(verdict['raw'], header['accounts'], G.ACCOUNTS, bytes.fromhex(carried),
                                      self.test_faucet, bytes.fromhex(manifest['genesis']), header['position'],
                                      manifest['market'], br, int(link.get('deprecated') or 0))
                if adopted['hash'].hex() != link['export_hash']:
                    raise StateMismatch('the terminal statements signed another adoption than the agreed export gives',
                                        dict(state, source='none', agreed=False, halt='state-mismatch'))
                fields = UA.opening_fields(adopted, {manifest['market']: self.symbol})
                economics = dict(collateral=fields['collateral'], net=fields['net'], received=fields['received'],
                                 sent=fields['sent'], resting=[], unified=fields['unified'])
            elif manifest.get('spot'):
                # The spot market (service_spot.py): the quote side in the futures' columns, the base side and the
                # grid in `spot`; the grid rolled at this end from the export the validators signed (spot_state.roll,
                # design section 3), or, when nothing executed, this term's own opening again (its statements signed it).
                if chain is not None:
                    fields, dropped = SP.next_opening(chain)
                else:
                    fields, dropped = {k: manifest[k] for k in ('collateral', 'net', 'received', 'sent', 'spot')}, []
                    fields['resting'] = resting
                economics = dict(collateral=fields['collateral'], net=fields['net'], received=fields['received'],
                                 sent=fields['sent'], resting=fields['resting'], spot=fields['spot'],
                                 spotDropped=dropped)
                if fields['spot']['grid'] != manifest['spot']['grid']:
                    self.log('spot-grid-rolled', term=manifest['term'] + 1, grid=fields['spot']['grid'],
                             before=manifest['spot']['grid'])
                if dropped:
                    # Orders the new grid has no tick for: not placed; their owners' free rose by what they reserved.
                    self.log('spot-orders-not-placed', term=manifest['term'] + 1,
                             orders=[dict(account=o['account'], position=o['position'], side=o['side'],
                                          price=o['price'], remaining=o['remaining']) for o in dropped])
            proposal = (link or {}).get('relist') if chain is not None else None
            weekly = SS.weekly_opening(manifest, chain, proposal)
            if proposal:
                if getattr(self, 'weekly', False):
                    ended = weekly['past_weeks'][-1]
                    path = self.root / f"week-{ended['week_number']}-settled.json"
                    ended['settledAt'] = json.loads(path.read_bytes())
                settlement = None
            capped = (chain if chain is not None else manifest).get('capped')
            opening = dict(**economics, **weekly, chain=carried, **({'capped': capped} if capped is not None else {}),
                           executed=executed, cursors=cursors, sessions=sessions,
                           keyless_from=manifest.get('keyless_from'),
                           chain_nonce=manifest.get('chain_nonce'), service_root=manifest.get('service_root'),
                           settlement=settlement, **(credit or {}), **(oracle or {}),
                           **({'marketTransfer': successor} if successor is not None else {}),
                           **carried_roots(manifest, chain if chain is not None else dict(opened=opened),
                                           authority=authority_bytes,
                                           chain_id=bytes.fromhex(carried) if carried else None),
                           **({'deprecated': deprecated} if (deprecated := (chain or manifest).get('deprecated')) else {}),
                           **({'worm_vm': chain_vm} if chain_vm else {}))
            if adopted is not None:
                # The adoption opening (contract 16.3): no session carried, the record, the deprecated set the statements
                # signed; then 16.5's checks against the agreed export before anything opens on it.
                opening.update(sessions=[], cursors=adopted['cursors'], adoption=adopted['adoption'])
                opening.pop('deprecated', None)
                if adopted['deprecated']:
                    opening['deprecated'] = adopted['deprecated']
                try:
                    if (opening.get('bridge_recipients') or {}) != adopted['recipients']:
                        raise UA.AdoptionRefused('recipient pins', 'the carried roots name other bridge recipients')
                    summary = UA.check_adoption(verdict['raw'], header['accounts'], opening, bytes.fromhex(carried),
                                                manifest['market'], adopted['recipients'], adopted['deprecated'])
                except UA.AdoptionRefused as refused:
                    raise StateMismatch(f'the adoption opening fails its checks: {refused}',
                                        dict(state, source='none', agreed=False, halt='state-mismatch',
                                             firstDifference=str(refused))) from None
                state['adoption'] = dict(summary, hash=adopted['hash'].hex(), spotHash=adopted['spotHash'].hex())
                self.log('spot-adopted', term=manifest['term'], position=header['position'], **summary,
                         hash=adopted['hash'].hex())
        else:
            # A sink without the opening (no TC_SERVICE_OPENING): positions settled into collateral at the last trade
            # price; the book, the authority and the chain id do not carry (every term is a chain of its own).
            opening = dict(collateral=[r[1] + r[0] * mark * k for r in rows], net=[0] * len(rows), received=None,
                           sent=None, resting=[])
        with self.hub.lock:
            if manifest.get('unified'):
                self.last_counters = ([r[2] for r in rows], [r[3] for r in rows])   # the rows' USDC received, sent
            elif manifest.get('spot'):
                self.last_counters = ([r[SP.QUOTE_RECEIVED] for r in rows], [r[SP.QUOTE_SENT] for r in rows])
            else:
                self.last_counters = ([r[3] for r in rows], [r[2] for r in rows])
        return opening, anchor, state, link

    def checkpoint_state(self, directory, manifest, run, weights):
        """service_state.checkpoint_verdict for this term: its certificates checked with the term's hot keys and weights
        (certificate_keys over its genesis authority, the grants' Falcon signatures included)."""
        with self.falcon_lock:
            if self.falcon is None:
                self.falcon = F.Falcon(G.falcon_path())
            keys, kweights = certificate_keys((directory / 'genesis' / 'authority.bin').read_bytes(),
                                              manifest.get('accounts') or len(manifest['collateral']),
                                              bytes.fromhex(manifest['genesis']), self.falcon)
        chain_id = bytes.fromhex(manifest.get(CHAIN_ID_FIELD) or manifest['genesis'])

        def verify(payload):
            return verify_certificate(payload, manifest['market'], chain_id, bytes.fromhex(manifest['genesis']), keys,
                                      kweights)
        return SS.checkpoint_verdict(run, weights, verify, bytes.fromhex(manifest['genesis']))

    def end_link(self, directory, manifest, header, raw, validators, weights, state):
        """The next term's opening proof (service_state.proof_bytes) from the validators' term-end statements over the
        chosen export (docs/runtime.md): every statement of a validator holding the
        export that names this term, its end and the opening the export gives, with a valid hot-key signature. The
        sinks check all of it again on the card; this is the gateway's own check that a quorum signed. None when no
        validator signed (bundles without the statement: the next term's sinks then refuse a carried chain). A quorum
        that signed another opening than the export gives, or too little weight, is 'state-lost'."""
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        authority = (directory / 'genesis' / 'authority.bin').read_bytes()
        roots = manifest.get('accounts') or len(manifest['collateral'])
        markets = struct.unpack_from('<I', authority, 72)[0]
        # The description's parts (runtime/genesis.cuh): the configuration, the grants alone, and the optional sections
        # its identity takes (a term after a genesis with any of them was refused at reasons 3 and 7 before: the grants
        # took the sections' bytes too, and the identity left them out).
        config, grants, slh_section, deprecation = F.split_authority(authority, roots, markets)
        identity = SS.authority_identity(authority)
        chain = bytes.fromhex(manifest.get('chain_id') or manifest['genesis'])
        exported = SS.parse(raw, header['accounts'], G.ACCOUNTS)
        br = SS.carried_bridge_recipients(manifest, exported, authority, chain)
        statements = SS.read_end_statements(directory / 'run')
        # The next term's deprecated set the statements sign (the export's own, or with a deprecation their validators
        # were asked to add; docs/keys-and-identity.md): the export hash binds it. The validators that
        # signed one set count together; the one most weight signed is checked below like every other field.
        sets = {}
        for v in validators:
            if v in statements:
                fields = statements[v][0]
                weekly = fields.get('relist')
                key = (fields.get('deprecated') or 0, SS.relist_words(weekly) if weekly else ())
                sets.setdefault(key, []).append(v)
        chosen = max(sets.values(), key=lambda vs: sum(weights[v] for v in vs)) if sets else []
        fields = statements[chosen[0]][0] if chosen else {}
        deprecated = int(fields.get('deprecated') or 0) if chosen else None
        proposal = fields.get('relist')
        # Recover the proposal from the statements themselves. Recomputing export_hash below
        # authenticates it even after an operator replaces the proposal file.

        approved = getattr(self.args, 'market_transfer', None)
        held = self.symbol in (getattr(self.args, 'transfer_hold', None) or ())
        activation = approved.read_bytes() if approved and 'marketTransfer' not in manifest and not held else None
        if (directory / 'terminal.json').exists() and manifest.get('spot'):
            # The spot chain's terminal term (contract 16.2): its statements sign the adoption digest A.
            import unified_adopt as UA
            export_hash = UA.terminal_export_hash(raw, header['accounts'], G.ACCOUNTS, chain, self.test_faucet,
                                                  bytes.fromhex(manifest['genesis']), header['position'],
                                                  manifest['market'], br or None, deprecated)
        else:
            export_hash = SS.opening_hash_of_export(raw, header['accounts'], G.ACCOUNTS, chain, self.test_faucet,
                                                    bridge_recipients=br or None, deprecated=deprecated,
                                                    activation=activation, upgrade=self.transfer_upgrade(manifest),
                                                    relist=proposal)
        good, other = [], []
        for v in validators:
            if v not in statements:
                continue
            f, message, signature = statements[v]
            if (f['chain'], f['genesis'].hex(), f['position'], f['node'].hex()) != (
                    chain, manifest['genesis'], header['position'], header['node']):
                other.append(v)
                continue
            if f['export_hash'] != export_hash:
                other.append(v)
                continue
            grant = grants[v * SS.GRANT_BYTES:(v + 1) * SS.GRANT_BYTES]
            try:
                if not any(grant):
                    raise InvalidSignature  # validator v sat this term out (no hot-key grant)
                Ed25519PublicKey.from_public_bytes(grant[:32]).verify(signature, message)
            except InvalidSignature:
                other.append(v)
                continue
            good.append((v, signature.hex(), f['roots'].hex()))
        # The identity signatures over the same messages (docs/keys-and-identity.md), when the committee
        # has identity keys: each checked here under its validator's key, as the next term's sinks check them.
        slh_good = []
        if identity is not None:
            import validator_keys as VK
            tool = VK.SlhTool()
            for v, _, _ in good:
                f, message, _ = statements[v]
                key = identity[v * 32:(v + 1) * 32]
                if f.get('slh') and tool.verify(key, message, f['slh']):
                    slh_good.append((v, f['slh'].hex()))
            slh_weight = sum(weights[v] for v, _ in slh_good)
            if (deprecated or 0) and slh_weight < SS.weight_quorum(weights):
                self.log('term-end-slh-below-quorum', term=manifest['term'], signed=[v for v, _ in slh_good],
                         deprecated=deprecated)
        state['statements'] = dict(signed=[v for v, *_ in good], other=other,
                                   **({'slh': [v for v, _ in slh_good]} if identity is not None else {}))
        configured = getattr(self, 'formats', {}).get('marketTransfer' in manifest)
        if (not good and not other and activation is None and 'marketTransfer' not in manifest and
                not manifest.get('relist') and SS.requested_relist(manifest, configured[1] if configured else {}) is None):
            self.log('term-end-unsigned', term=manifest['term'], validators=validators)
            return None
        section, next_identities = SS.read_next_set(directory / 'run' / SS.NEXT_SET_FILE, identities=True)
        if section is None:
            section, next_identities = SS.authority_validators(authority, roots), identity
        # A statement over another next validator set than the published one is no vote for this end (its signature,
        # Ed25519 and SLH, is over a different message): the rest carry the end when they are a quorum, as the
        # committee tolerates one faulty validator. Before, one such statement halted the market although three of
        # four had signed the published set (NANDX-27Q1's term 10, validator 3).
        published = SS.validator_set_hash(section, next_identities).hex()
        dissent = [v for v, *_ in good if statements[v][0]['next_set'].hex() != published]
        if dissent:
            self.log('term-end-next-set-dissent', term=manifest['term'], validators=dissent, published=published,
                     next_sets=sorted({statements[v][0]['next_set'].hex() for v in dissent}))
            good = [g for g in good if g[0] not in dissent]
            other = other + dissent
            slh_good = [(v, sig) for v, sig in slh_good if v not in dissent]
            state['statements'] = dict(signed=[v for v, *_ in good], other=other,
                                       **({'slh': [v for v, _ in slh_good]} if identity is not None else {}))
        weight = sum(weights[v] for v, *_ in good)
        digests = {d for *_, d in good}
        next_sets = {statements[v][0]['next_set'].hex() for v, *_ in good}
        if weight < SS.weight_quorum(weights) or len(digests) != 1 or next_sets != {published}:
            reason = (f'the term-end statements over the chain state do not reach a quorum: signed {[v for v, *_ in good]} '
                      f'(weight {weight}), others {other}, root-key digests {sorted(digests)}, next validator sets '
                      f'{sorted(next_sets)} (published {SS.validator_set_hash(section, next_identities).hex()})')
            state.update(source='none', agreed=False, halt='state-lost', firstDifference=reason)
            self.log('state-lost', term=manifest['term'], reason=reason)
            (directory / 'state-lost.json').write_text(json.dumps(state) + '\n')
            raise StateMismatch(reason, state)
        configuration = F.configuration_identity(config, roots, markets, slh=slh_section, deprecation=deprecation,
                                                 identity=identity)
        return dict(previous=manifest['genesis'], configuration=configuration.hex(),
                    **({'relist': proposal} if proposal else {}),
                    validators=SS.authority_validators(authority, roots).hex(), position=header['position'],
                    node=header['node'], export_hash=export_hash.hex(), roots=digests.pop(),
                    next_set=next_sets.pop(), next_validators=section.hex(), grants=grants.hex(),
                    signatures=[[v, sig] for v, sig, _ in good],
                    **({'deprecated': deprecated} if deprecated else {}),
                    **({'next_identities': next_identities.hex()} if next_identities else {}),
                    **({'identities': identity.hex(), 'slh': [[v, sig] for v, sig in slh_good]}
                       if identity is not None else {}))



    def halt(self, mismatch):
        """The validators' states differ (state-mismatch), or no quorum of them left the committed state (state-lost):
        this market opens no further term (until a person looks; the halt survives a restart through the term's
        state-mismatch.json or state-lost.json); the API keeps serving it, with the reason in /v1/l1/status."""
        with self.hub.lock:
            self.halted = dict(mismatch.state, reason=str(mismatch))
        self.log('market-halted', reason=str(mismatch))
        self.hub.bump()
        self.hub.stop.wait()

    def resume_point(self):
        """After a restart of this process: stop a term it left running, take the last term's end from the
        validators' exports (or rebuild it from its ledger when it has none), and continue with the next term.
        Returns (number, opening, previous genesis, anchor, mark)."""
        pid = self.root / 'term.pid'
        if pid.exists():
            # A term this process left running (it was killed): stopped, so its validators export their committed
            # state (stop exports), which chain_state below takes, every client's requests included.
            try:
                pgid = int(pid.read_text())
                running = sorted(d for d in (self.root / 'terms').glob('[0-9]*') if (d / 'run').exists())
                if running:
                    self.publish_next_validators(running[-1])
                self.log('stopping-leftover-term', pgid=pgid)
                stop_group(pgid, self.log)
            except (ValueError, PermissionError):
                pass
            pid.unlink()
        directories = sorted(d for d in (self.root / 'terms').glob('[0-9]*') if (d / 'genesis' / 'manifest.json').exists()
                             and json.loads((d / 'genesis' / 'manifest.json').read_text()).get('collateral') is not None
                             ) if (self.root / 'terms').exists() else []
        if not directories:
            return 1, dict(collateral=None, net=None, received=None, sent=None, resting=[], chain=None, executed=0,
                           cursors={}, sessions=[]), None, None, None, None
        last = directories[-1]
        self.history = [h for h in (self.replay_term(d) for d in directories[-HISTORY_TERMS:]) if h]
        if not (last / 'end.json').exists():
            manifest = json.loads((last / 'genesis' / 'manifest.json').read_text())
            market = self.replay_market(last, directories, self.open_clients)
            for halted in ('state-mismatch.json', 'state-lost.json', 'opening-refused.json'):
                if halted == 'state-lost.json' and self.args.recover_checkpoint:
                    continue          # the operator's fallback: chain_state looks at the term's checkpoints
                if (last / halted).exists():
                    state = json.loads((last / halted).read_text())
                    self.last_state = dict(state, term=manifest['term'])
                    raise StateMismatch(state.get('firstDifference'), state)
            try:
                opening, anchor, state, link = self.chain_state(last, manifest, market)
            except StateMismatch as mismatch:
                self.last_state = dict(mismatch.state, term=manifest['term'])
                raise
            previous = link['previous'] if link else manifest['genesis'] if state['source'] != 'opening' else \
                manifest.get('previous')
            end = dict(term=manifest['term'], genesis=manifest['genesis'], end_position=market.position,
                       reason='rebuilt after a gateway restart', mark=market.mark(), fills=len(market.fills),
                       state=state, **opening, anchor=anchor, link=link, next_previous=previous)
            (last / 'end.json').write_text(json.dumps(end) + '\n')
            self.log('term-rebuilt', term=end['term'], position=end['end_position'], source=state['source'])
        end = json.loads((last / 'end.json').read_text())
        if end.get('state'):
            self.last_state = dict(end['state'], term=end['term'])
        # A state from bundles with fewer roots (1,024 before the 100k-scale build) continues on more: the new
        # accounts open with the starting allocation and nothing else. Fewer roots than the state's is refused.
        lists = [end['collateral'], end.get('net'), end.get('received'), end.get('sent')]
        if len(end['collateral']) != G.ACCOUNTS:
            if len(end['collateral']) > G.ACCOUNTS:
                raise SystemExit(f'{last}: the state has {len(end["collateral"])} accounts, the bundles {G.ACCOUNTS}')
            grow = G.ACCOUNTS - len(end['collateral'])
            lists = [None if v is None else v + [self.allocation if i == 0 else 0] * grow for i, v in enumerate(lists)]
            if end.get('unified'):     # a unified chain's AMBA columns grow with its rows (no position, no order)
                end = dict(end, unified=dict(end['unified'], **{k: end['unified'][k] + [0] * grow
                                                                for k in ('amba', 'ambaReceived', 'ambaSent')}))
            if end.get('spot'):        # a spot market's base side grows with its rows
                end = dict(end, spot=dict(end['spot'], **{k: end['spot'][k] + [0] * grow
                                                          for k in ('base', 'baseReceived', 'baseSent')}))
            self.log('accounts-grown', term=end['term'], accounts=G.ACCOUNTS, before=G.ACCOUNTS - grow)
        collateral, net, received, sent = lists
        if received is not None:
            self.last_counters = (received, sent)
        anchor = tuple(end['anchor']) if end.get('anchor') else None
        link, previous = end.get('link'), end.get('next_previous', end['genesis'])
        if (link is None or len(end['collateral']) != G.ACCOUNTS) and end.get('chain'):
            # An end with no term-end statements (written before them, or by bundles without them) or a state grown to
            # more accounts: no sink can verify an opening that continues its chain. With --reanchor-chain (the
            # operator's decision, once) the state opens a new chain (chain id = the next term's genesis), as the
            # service did once before (docs/runtime.md); otherwise it halts.
            if not self.args.reanchor_chain:
                state = dict(source='none', halt='opening-unprovable', agreed=False,
                             firstDifference='the last term end carries no term-end statements: start with --reanchor-chain to open a new chain from it')
                self.last_state = dict(state, term=end['term'])
                raise StateMismatch(state['firstDifference'], state)
            transfer = end.get('marketTransfer')
            if transfer is not None:
                # A transfer market's new chain (the shared-USDC spec, "Transition": a new chain starts in its base
                # format): its lanes and registry name the old chain id, which the new chain does not have, so no sink
                # could open it with the section. A held market (--transfer-hold) that moved nothing between markets
                # (every lane zero, no par) opens on the base format; it activates again only with a registry that
                # names its new chain. Otherwise it halts: dropping a lane that moved would lose that money.
                moved = transfer_moved(transfer)
                if moved or self.symbol not in (getattr(self.args, 'transfer_hold', None) or ()):
                    reason = (f'a re-anchored transfer market cannot leave its transfer section: {moved}' if moved else
                              'a re-anchored transfer market opens on the base format only when held: start with '
                              f'--transfer-hold {self.symbol}')
                    state = dict(source='none', halt='opening-unprovable', agreed=False, firstDifference=reason)
                    self.last_state = dict(state, term=end['term'])
                    raise StateMismatch(reason, state)
                end = {k: v for k, v in end.items() if k != 'marketTransfer'}
                self.log('transfer-section-dropped', term=end['term'] + 1,
                         group=hashlib.sha256(bytes.fromhex(transfer.get('group') or '')).hexdigest(),
                         lanes=[lane['marketId'] for lane in transfer.get('lanes') or ()])
            self.log('chain-re-anchored', term=end['term'] + 1, old_chain=end.get('chain'))
            # Bridged money stays reachable (docs/bridge.md): an
            # account's Solana recipient names the chain id, and the new chain has another. Every keyed account that
            # used the bridge or opened on the chain keeps its recipient under the old chain id, pinned as a ROOT_CHANGE
            # pins one (the opening's bridge_recipients: the card takes it, the gateway's recipient_of prefers it).
            # With --reanchor-bridge-chain-of N the new pins name term N's chain instead: the chain whose recipients the
            # accounts' Solana ledgers hold, when a re-anchor since then kept none (8 December: the live chain).
            bridge_chain = end.get('chain')
            if self.args.reanchor_bridge_chain_of is not None:
                named = last.parent / f'{self.args.reanchor_bridge_chain_of:05d}' / 'end.json'
                bridge_chain = json.loads(named.read_text())['chain']
                if not bridge_chain:
                    raise SystemExit(f'{named}: no chain id (--reanchor-bridge-chain-of)')
            pins = reanchor_recipients(last, end, bridge_chain)
            if len(pins) > len(end.get('bridge_recipients') or {}):
                self.log('bridge-recipients-pinned', term=end['term'] + 1, chain=bridge_chain,
                         pinned=len(pins) - len(end.get('bridge_recipients') or {}), carried=len(pins))
            end = dict(end, chain=None, **({'bridge_recipients': pins} if pins else {}))
            link, previous, anchor = None, None, None
        # The carried state (decisions 1, 2). An end written before it was carried (no 'executed') opens a new chain
        # at the position its term ended, its resting orders kept at their positions, no session carried.
        opening = dict(collateral=collateral, net=net, received=received, sent=sent, resting=end['resting'],
                       chain=end.get('chain'), executed=end.get('executed', end.get('end_position') or 0),
                       cursors=end.get('cursors') or {}, sessions=end.get('sessions') or [],
                       keyless_from=end.get('keyless_from'), opened=end.get('opened') or {},
                       **{k: end[k] for k in ('changed', 'root_slh', 'deprecated', 'bridge_recipients', 'marketTransfer',
                                              'worm_vm', 'spot', 'spotDropped', 'unified', 'adoption', 'relist',
                                              'past_weeks', 'capped') if end.get(k)},
                       chain_nonce=end.get('chain_nonce'), service_root=end.get('service_root'),
                       settlement=end.get('settlement'), **(credit_of(end) or {}), **(oracle_of(end) or {}))
        return end['term'] + 1, opening, previous, anchor, end.get('mark'), link

    @staticmethod
    def replay_market(directory, directories=(), open_clients=False):
        """A term's replay from its genesis and ledger. With open clients the ledger holds only this gateway's requests:
        the positions between them are other clients' (skipped, as the live replay skips them)."""
        manifest = json.loads((directory / 'genesis' / 'manifest.json').read_text())
        market = Market.of(manifest)
        if manifest.get("spot"):
            authority = (directory / "genesis/authority.bin").read_bytes()
            market.genesis_keys = SS.authority_root_keys(authority, len(manifest["collateral"]))
        if manifest.get('worm_vm'):
            # A term that opened with a carried v2 bank (Slice 3): the replay's view starts from it, as the live one
            # does (ChainLink.worm_vm_model), so the gateway's bank survives a rollover and a restart. A section it
            # cannot read leaves an empty view (carryError), never a stop.
            try:
                market.worm_vm = WormVm.from_carried(manifest['worm_vm'], manifest.get('market'))
            except (ImportError, ValueError, KeyError, TypeError, struct.error) as error:
                market.worm_vm = WormVm()
                market.worm_vm.carry_error = str(error) or type(error).__name__
        if (directory / 'worm-slots.json').exists():
            from house_worm import install_from        # a term the house worm quoted in (TC_WORM_GUARD)
            install_from(directory, market, manifest)
        ledger = directory / 'ledger.jsonl'
        for line in (ledger.read_text().splitlines() if ledger.exists() else []):
            row = json.loads(line)
            if open_clients and row['position'] > market.position + 1:
                market.skip_to(row['position'] - 1)
            market.apply(row['position'], bytes.fromhex(row['request']), row['ms'])
        return market

    def replay_term(self, directory):
        """An ended term's summary and fills, from its genesis and ledger (the trade tape survives a restart)."""
        end = directory / 'end.json'
        if not end.exists():
            return None
        summary = {k: v for k, v in json.loads(end.read_text()).items()
                   if k not in ('collateral', 'net', 'received', 'sent', 'resting', 'anchor', 'spot', 'unified')}
        market = self.replay_market(directory, open_clients=self.open_clients)
        return dict(summary, fills=market.all_fills() if hasattr(market, 'all_fills') else market.fills)
