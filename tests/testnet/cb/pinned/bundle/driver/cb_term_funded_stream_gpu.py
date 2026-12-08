"""Funded role setup and opaque disk I/O for the isolated term UDP stream."""
from concurrent.futures import ThreadPoolExecutor
import collections
import ctypes
import hashlib
import json
import os
import mmap
import queue
import struct
import threading
import time

from gpu_fixture_driver import U32, U64


# This file is the entry point; its code is split by topic into the modules below (tensor/release/docs/code-map.md).
# Every name they define is re-exported here, so `from cb_term_funded_stream_gpu import NAME` works as before.
from cb_term_funded_archive import (  # noqa: F401
    prepare_archive_paths, persist_record, persist_in_place, LagHistogram, ArchiveServer, BackgroundArchive,
    FixedVoteLog)
from cb_term_funded_setup import (  # noqa: F401
    upload, ARRIVAL_TRADE_STRIDE, canonical_mixed_body, MAX_FUNDED_RANGES, MAX_PUBLIC_RANGE_CAP, OPEN_COUNT,
    range_ring, ring_slot, export_base, export_width, ring_setup, RING_STAT_NAMES, ring_stats,
    validate_public_range_cap, arrival_spares, manifest_rows, fresh_seed, nodisk_mode, nodisk_authority, identity,
    patch_sink_roster, sink_committee_symbol)
from cb_term_funded_bodies import (  # noqa: F401
    Bodies)
