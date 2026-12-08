#!/usr/bin/env python3
"""Launch and audit the pinned four-RTX-3060 Core B funded fixture."""

import argparse
import json
import os
from pathlib import Path
import subprocess


def read_json(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def check_files(directory, manifest):
    subprocess.run(
        ["sha256sum", "--check", "--status", str(manifest)],
        cwd=directory, check=True,
    )


def audit(output, data, bundle):
    summary = read_json(output / "summary.json")
    api = summary["api_confirmation"]
    requests = 512 * 8192
    require(
        api["committed_responses"] == api["expected"] == requests
        and api["bootstrap_responses"] == 8
        and api["independent_outcomes"] == requests + 8
        and api["independent_fills"] == requests // 4
        and not any(api[key] for key in ("malformed", "missing_responses", "send_errno", "receive_errno")),
        "signed client responses failed the independent outcome check",
    )
    execution = read_json(data / "live-zero-origin-512x8192.json")["rows"]
    state = read_json(bundle / "evidence/independent-c2.json")
    require(len(execution) == len(state) == 513, "independent checkpoint count changed")
    replayed = []
    for validator in range(4):
        result = read_json(output / f"result-{validator}.json")
        live = result["live_cbx"]
        require(
            result["flight_limit"] == 11 and result["exact_cursor_and_tips"]
            and result["wal"] == result["wal_replayed"]
            and live["receipt_and_rolling_roots_verified"] == 513,
            f"validator {validator} did not verify the full stream and replay its vote WAL",
        )
        replayed.append(result["wal_replayed"])
        for row, archive, expected, c2 in zip(live["ranges"], result["archives"], execution, state, strict=True):
            require(
                row["ordered"] == expected["end"] == c2["end"]
                and archive["sha256"] == expected["sha256"]
                and row["state_root"] == c2["c2"]
                and row["receipt_root"] == expected["receipt_root"]
                and row["rolling_root"] == expected["rolling_root"],
                f"validator {validator} diverged at position {expected['end']}",
            )
    return {
        "exact_funded_replies": requests,
        "independent_fills": api["independent_fills"],
        "checkpoints_per_validator": 513,
        "wal_replayed": replayed,
        "committed_per_second": api["completed_per_second"],
        "socket_p50_ms": api["p50_ms"],
        "socket_p99_ms": api["p99_ms"],
        "publication_to_prepare": summary["latency"]["leader_prepare"],
        "publication_to_commit": summary["latency"]["leader_commit"],
    }


def audit_public_capacity(inputs, results, funded, bootstrap):
    cap = inputs.get("range_cap", 8192)
    require(type(cap) is int and 1 <= cap <= 8192, "invalid public range cap")
    slots = 1 + (funded + cap - 1) // cap
    require(inputs["mode"] == "public_genesis_and_finite_capacity"
            and inputs["bootstrap_requests"] == bootstrap and inputs["declared_end"] == funded + bootstrap
            and inputs["descriptor_slots"] == slots and slots <= 2049
            and inputs["source_body_files"] == inputs["source_range_roots"] == 0,
            "mixed-arrival validator inputs differ from the public finite envelope")
    if "range_cap" not in inputs:
        return
    require(funded > 0 and 0 < bootstrap <= 8192, "invalid public bootstrap or funded extent")
    configured = results[0].get("public_capacity", {}).get("configured_slots")
    require(type(configured) is int and slots <= configured <= min(2049, slots + 1024),
            "invalid declared public descriptor and spare count")
    for role, result in enumerate(results):
        capacity = result.get("public_capacity", {})
        archives = result["archives"]
        require(capacity.get("configured_slots") == configured
                and capacity.get("descriptor_max") == min(funded, cap)
                and capacity.get("spare_max") == (cap if configured > slots else 0)
                and 0 < len(archives) <= configured,
                f"validator {role} does not match the declared public capacity")
        end = 0
        for k, row in enumerate(archives):
            limit = cap if k else bootstrap
            require(row["begin"] == end and 0 < row["end"] - end <= limit
                    and (k != 0 or row["end"] == bootstrap),
                    f"validator {role} archive {k} exceeded or broke the public range envelope")
            end = row["end"]


def audit_arrival(output, *, require_public_inputs=False):
    """Arrival sequencing (docs/receipts.md): the audit comes from the order the
    validators agreed. The driver already replayed the agreed bodies through the independent FIFO and
    collateral oracle (live audit without a precomputed reference) and matched every reply to it by
    signed identity (cb_term_api_gpu.report_arrival); this checks those results and the four validators."""
    summary = read_json(output / "summary.json")
    api = summary["api_confirmation"]
    funded = api["expected"]
    bootstrap = api["bootstrap_responses"]
    deferred = bool(api.get("audit_deferred"))
    edge = "edge_denials" in api
    denied = api.get("edge_denials", 0)
    require(type(denied) is int and 0 <= denied <= funded and (not edge or deferred),
            "edge denials require deferred independent replay")
    require(
        api.get("agreed_order") is True and api["committed_responses"] + denied == funded
        and (deferred or api["independent_outcomes"] == funded + bootstrap)
        and not api.get("position_chain_breaks", 1)
        and not any(api[key] for key in ("malformed", "missing_responses", "send_errno", "receive_errno")),
        "signed client responses failed the agreed-order check",
    )
    results = [read_json(output / f"result-{validator}.json") for validator in range(4)]
    inputs = summary.get("validator_inputs")
    require(not require_public_inputs or inputs is not None, "missing public-input launch record")
    if inputs is not None:
        audit_public_capacity(inputs, results, funded, bootstrap)
        for role, result in enumerate(results):
            require(result["source_body_upload"] is False and result["key_radix8"] == [0, 0]
                    and result["live_cbx"]["joint_comb_keys"] == 0 and result["prepared_arithmetic"] == 0
                    and result["private_key_workspace"] is False,
                    f"validator {role} enabled fixture-specific preparation in public-input qualification")
    first = results[0]
    ranges = len(first["archives"])
    if edge:
        gate = first["edge_admission"]
        require(gate["finished"] and gate["offered"] == bootstrap + funded
                and gate["ordered"] == gate["end"] == bootstrap + funded - denied
                and gate["rejected"] == gate["notifications_queued"] == gate["notifications_sent"] == denied,
                "leader GPU intake counts disagree with API replies")
        require(bool(ranges) and first["archives"][-1]["end"] == bootstrap + funded - denied,
                "edge denials and ordered positions do not partition the client count")
    replayed = []
    for validator, result in enumerate(results):
        live, arrival = result["live_cbx"], result["arrival"]
        if edge:
            order = result['verification_order']
            require(result['verify_first_on_replay']['enabled'] == 5 and
                    order['canonical']['first_jobs'] == ranges and
                    order['canonical']['first_rows'] == bootstrap + funded - denied and
                    all(row[k] == 0 for row in order.values() for k in
                        ('optimistic_walks', 'fallback_jobs', 'retries', 'promotions')) and
                    order['private_preview']['first_jobs'] == 0 and
                    not live.get('preview', {}).get('started', 0),
                    f'validator {validator} executed outside check-first committed admission')
        require(
            result["exact_cursor_and_tips"] and result["wal"] == result["wal_replayed"]
            and (deferred or live["receipt_and_rolling_roots_verified"] == ranges)
            and arrival["enabled"] == 1 and arrival["anchored"] == ranges + 1
            and arrival["root_mismatch"] == arrival["forged"] and not arrival["bad_ranges"],
            f"validator {validator} did not agree on and verify the full arrival-ordered stream",
        )
        require(live.get("execution_body_binding") == "request_sha256",
                f"validator {validator} did not report hashing its execution request bytes")
        for mine, lead in zip(result["archives"], first["archives"], strict=True):
            require(mine["sha256"] == lead["sha256"] and mine["root"] == lead["root"]
                    and (mine["begin"], mine["end"]) == (lead["begin"], lead["end"]),
                    f"validator {validator} stored a different body at {mine['begin']}")
        for row, lead in zip(live["ranges"], first["live_cbx"]["ranges"], strict=True):
            require(all(row[f] == lead[f] for f in ("ordered", "state_root", "receipt_root", "rolling_root")),
                    f"validator {validator} executed differently at {row['ordered']}")
        replayed.append(result["wal_replayed"])
    leader = first["arrival"]
    return {
        "agreed_order": True,
        "independent_replay": "deferred to arrival_offline_audit.py" if deferred else "in run",
        "funded_replies_received": api["committed_responses"],
        **({"edge_denials_received": denied, "funded_requests_submitted": funded} if edge else {}),
        "refused_funded_replies": api.get("refused_responses"),
        "exact_funded_replies": None if deferred else funded,
        "independent_fills": api["independent_fills"],
        "positions_outside_client_order": api["positions_outside_client_order"],
        "ranges": ranges,
        "admitted_requests": leader["admitted_requests"],
        "refused_requests": leader["refused_requests"],
        "execution_body_binding": first["live_cbx"]["execution_body_binding"],
        "leader_promoted_private_ranges": first.get("private_prefix", {}).get("promoted", 0),
        "leader_fallback_execution_jobs": first["live_cbx"].get("leader_fallback_exec", {}).get("jobs"),
        **({
            "leader_checked_committed_ranges": first["verification_order"]["canonical"]["first_jobs"],
            "leader_match_retries": first["verification_order"]["canonical"]["retries"],
            "ambiguous_committed_clocks_excluded": api["ambiguous_committed_timings"],
            "edge_denial_socket_ms": {
                "p50": api["edge_p50_ms"] if denied else None,
                "p99": api["edge_p99_ms"] if denied else None,
            },
        } if edge else {}),
        "wal_replayed": replayed,
        "committed_per_second": api["completed_per_second"],
        "socket_p50_ms": api["p50_ms"],
        "socket_p99_ms": api["p99_ms"],
        "publication_to_prepare": summary["latency"]["leader_prepare"],
        "publication_to_commit": summary["latency"]["leader_commit"],
    }


def audit_corpus(output, corpus):
    """Tier F: the same checks as audit(), with every
    expectation taken from the exported corpus (traffic/export_legacy.py: its independent oracle's
    replay of the signed bodies in manifest order) instead of the recorded 512x8192 fixture."""
    want = read_json(corpus / "tier-f.json")
    summary = read_json(output / "summary.json")
    api = summary["api_confirmation"]
    funded = want["funded_requests"]
    require(
        api["committed_responses"] == api["expected"] == funded
        and api["bootstrap_responses"] == want["bootstrap_requests"]
        and api["independent_outcomes"] == want["requests"]
        and api["independent_fills"] == want["fills"]
        and api["ordered_limit_responses"] == want["kinds"]["limit"]
        and api["ordered_cancel_responses"] == want["kinds"]["cancel"]
        and api.get("ordered_grant_responses", 0) == want["kinds"]["grant"] - want["bootstrap_requests"]
        # A corpus with refusals (export_legacy.py --admission-model)
        and api.get("ordered_revoke_responses", 0) == want["kinds"].get("revoke", 0)
        and api.get("refused_responses", 0) == want.get("funded_refused", 0)
        and api.get("independent_refusals", 0) == want.get("refused", 0)
        and not api.get("position_chain_breaks", 1)
        and not any(api[key] for key in ("malformed", "missing_responses", "send_errno", "receive_errno")),
        "signed client responses failed the independent outcome check",
    )
    expected = want["rows"]
    replayed, state_roots = [], None
    for validator in range(4):
        result = read_json(output / f"result-{validator}.json")
        live = result["live_cbx"]
        require(
            result["flight_limit"] == 11 and result["exact_cursor_and_tips"]
            and result["wal"] == result["wal_replayed"]
            and live["receipt_and_rolling_roots_verified"] == want["ranges"]
            and live["independent_fills"] == want["fills"],
            f"validator {validator} did not verify the full stream and replay its vote WAL",
        )
        replayed.append(result["wal_replayed"])
        roots = [row["state_root"] for row in live["ranges"]]
        require(state_roots is None or roots == state_roots, f"validator {validator} state roots differ")
        state_roots = roots
        for row, archive, exp in zip(live["ranges"], result["archives"], expected, strict=True):
            require(
                row["ordered"] == exp["end"] and archive["sha256"] == exp["sha256"]
                and row["receipt_root"] == exp["receipt_root"] and row["rolling_root"] == exp["rolling_root"],
                f"validator {validator} diverged at position {exp['end']}",
            )
    return {
        "corpus": want["source"], "profile": want["profile"], "accounts": want["accounts"],
        "exact_funded_replies": funded,
        "refused_funded_replies": api.get("refused_responses", 0),
        "independent_fills": api["independent_fills"],
        "checkpoints_per_validator": want["ranges"],
        "wal_replayed": replayed,
        "committed_per_second": api["completed_per_second"],
        "socket_p50_ms": api["p50_ms"],
        "socket_p99_ms": api["p99_ms"],
        "publication_to_prepare": summary["latency"]["leader_prepare"],
        "publication_to_commit": summary["latency"]["leader_commit"],
    }


def corpus_command(command, environment, corpus, rate, timeout, *, arrival=False):
    """The profile's command and environment with the recorded fixture replaced by CORPUS."""
    want = read_json(corpus / "tier-f.json")
    swap = {"--funded-corpus": str(corpus), "--funded-keys": str(corpus / "keys"),
            "--stream-ranges": str(want["ranges"])}
    if not arrival:
        swap["--api-reference"] = str(corpus / "api-reference.bin")
    if rate:
        swap["--api-rate"] = str(rate)
    if timeout:
        swap["--timeout"] = str(timeout)
    out = list(command)
    for flag, value in swap.items():
        out[out.index(flag) + 1] = value
    if arrival:
        at = out.index("--api-reference")
        del out[at:at + 2]
        environment.pop("TC_TERM_LIVE_REFERENCE", None)
    else:
        environment["TC_TERM_LIVE_REFERENCE"] = str(corpus / "live-reference.json")
    # The word-repair trace names one range (diagnostic only; the driver asserts it exists).
    trace = int(environment.get("TC_TERM_WORD_TRACE_RANGE", "811"))
    trace_ranges = want["ranges"]
    if arrival and environment.get("TC_TERM_ARRIVAL_MIXED") == "1":
        trace_ranges = 1 + (want["funded_requests"] + 8191) // 8192
    if trace + 1 >= trace_ranges:
        environment["TC_TERM_WORD_TRACE_RANGE"] = str(max(0, trace_ranges - 2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--data", type=Path, help="directory containing the funded corpus and fixture-only keys")
    parser.add_argument("--output", type=Path, help="new directory for journals, traces and exact results")
    parser.add_argument("--check", action="store_true", help="validate the bundle and any specified data, then exit")
    exported = parser.add_mutually_exclusive_group()
    exported.add_argument("--corpus", type=Path, help="exported traffic corpus with manifest-order audit")
    exported.add_argument("--arrival-corpus", type=Path, help="exported traffic corpus with GPU arrival ordering "
                          "and audit of the agreed order; requires TC_TERM_ARRIVAL=1")
    parser.add_argument("--api-rate", type=int, help="offered rate (requests/s) with an exported corpus")
    parser.add_argument("--timeout", type=float, help="the driver's run timeout (s); with --corpus as Tier F sets it")
    # Development runs; the defaults run the profile unchanged.
    parser.add_argument("--rate", type=int, help="client offer, requests per second (profile: 1,520,000)")
    parser.add_argument("--funded-corpus", type=Path,
                        help="another funded corpus directory in the fixture's format (its own --stream-ranges, "
                        "no precomputed reference); not with --corpus")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="profile environment override")
    parser.add_argument("--group", type=int, help="requests per client datagram (profile: 9)")
    parser.add_argument("--no-audit", action="store_true", help="run only; report the client summary")
    parser.add_argument("--roster", type=Path, help="validators on separate hosts (driver/multihost.py): the "
                        "deployment's roster; its hub and an agent on every host must be running")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    check_files(bundle, bundle / "SHA256SUMS")
    exported_corpus = args.corpus or args.arrival_corpus
    corpus = exported_corpus.resolve() if exported_corpus else None
    data = args.data.resolve() if args.data else None
    if corpus:
        check_files(corpus, corpus / "SHA256SUMS")
        require((corpus / "keys").is_dir(), "the corpus's TEST validator keys are missing")
        data = data or corpus
    elif data:
        check_files(data, bundle / "evidence/data.sha256")
        require((data / "test-keys").is_dir(), "fixture-only signing keys are missing")
    if args.check:
        print("Pinned Core B rolling fixture verified.")
        return
    if data is None or args.output is None:
        parser.error("--data and --output are required to run the fixture")
    output = args.output.resolve()
    require(not output.exists(), "choose a new output directory")
    selected = read_json(bundle / "profile.json")

    def relocate(value):
        if value == "/CORE_B_BUNDLE/outputs":
            return str(output)
        if value.startswith("/CORE_B_BUNDLE/data/"):
            return str(data / value.removeprefix("/CORE_B_BUNDLE/data/"))
        if value.startswith("/CORE_B_BUNDLE/"):
            return str(bundle / value.removeprefix("/CORE_B_BUNDLE/"))
        return value

    environment = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("TC_", "CUDA_", "PYTHON"))
        and key not in {"LD_PRELOAD", "LD_LIBRARY_PATH"}
    }
    environment.update({key: relocate(value) for key, value in selected["environment"].items()})
    for item in args.set:
        key, _, value = item.partition("=")
        environment[key] = relocate(value)
    arrival = environment.get("TC_TERM_ARRIVAL") == "1"
    require(not corpus or bool(args.arrival_corpus) == arrival,
            "use --arrival-corpus for arrival ordering and --corpus for manifest ordering")
    require(not corpus or not (args.funded_corpus or args.rate),
            "an exported corpus supplies the funded corpus and uses --api-rate")
    command = [relocate(argument) for argument in selected["command"]]

    def replace(flag, value):
        command[command.index(flag) + 1] = str(value)

    if corpus:
        command = corpus_command(command, environment, corpus, args.api_rate, args.timeout, arrival=arrival)
    elif args.timeout:
        replace("--timeout", int(args.timeout) if args.timeout.is_integer() else args.timeout)
    if args.rate:
        replace("--api-rate", args.rate)
    if args.group:
        replace("--api-group", args.group)
    if args.funded_corpus:
        funded = args.funded_corpus.resolve()
        replace("--funded-corpus", funded)
        replace("--stream-ranges", 1 + len(read_json(funded / "manifest.json")["ranges"]))
        at = command.index("--api-reference")
        del command[at:at + 2]
        environment["TC_TERM_WORD_TRACE_RANGE"] = "2"  # as rolling_faults.py's workload case: inside a short run
    if args.roster:
        command += ["--roster", str(args.roster.resolve())]
    subprocess.run(command, cwd=bundle / "driver", env=environment, check=True)
    if args.no_audit:
        print((output / "api-summary.json").read_text() if (output / "api-summary.json").exists() else "{}")
        return
    if arrival:
        verdict = audit_arrival(output, require_public_inputs=environment.get("TC_TERM_ARRIVAL_MIXED") == "1")
    elif corpus:
        verdict = audit_corpus(output, corpus)
    else:
        verdict = audit(output, data, bundle)
    impairment = environment.get("TC_TERM_TEST_LEADER_BODY_IMPAIRMENT")
    if impairment:
        bulk = read_json(output / "result-0.json")["detached_bulk"]["udp"]
        effects = {key: bulk[key] for key in ("impair_dropped", "impair_duplicated", "impair_held")}
        require(any(effects.values()), "configured leader body impairment produced no observed packet effects")
        verdict["leader_body_impairment"] = dict(settings=impairment, **effects)
    result = json.dumps(verdict, indent=2) + "\n"
    (output / "release-audit.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
