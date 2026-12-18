"""ctypes wrapper of the UDP bridge host library (tests/bridge/udp_bridge.cc).

The Python mirror of kernels/net/wire_abi.h's host structs, and a small Bridge
class. Loaded the way tests/gpu_fixture_driver.py loads CUDA: plain ctypes.

    from udp_bridge_lib import Bridge, Peer
    bridge = Bridge(lib_path, gpu.context, ports=[10100, 10101], cpu=3)   # sockets bound, rings allocated
    bridge.attach.hosted = 0b10011; bridge.set_peer(2, Peer(PEER_ADDRESS, 10100, 10101))
    # upload bytes(bridge.attach) to device memory, run tc_runtime_wire_attach, then:
    bridge.start(); ...; bridge.counters(); bridge.close()

Record: docs/runtime.md.
"""
from contextlib import nullcontext
import ctypes as c
import os
import socket
import struct

ABI_VERSION = 1
RECORD_BYTES = 1536
FRAME_MAX = RECORD_BYTES - 16
LANES = 2
IN_RINGS_MAX = 16
PEERS = 8
PEER_PRESENT = 1

COUNTERS = ('sent', 'received', 'send_errors', 'oversize', 'copied_in', 'bytes_out', 'bytes_in', 'in_full_stops')
# Words 8..23: records into inbound ring r; 24..31 this library's additions (record section 2).
EXTRA = ('out_lane0', 'out_lane1', 'out_bytes_lane0', 'out_bytes_lane1', 'recv_errors',
         'impair_dropped', 'impair_duplicated', 'impair_held')


class WirePeer(c.Structure):
    _fields_ = [('addr', c.c_uint32), ('port', c.c_uint16 * 2), ('src_port', c.c_uint16 * 2), ('flags', c.c_uint32)]


class WireAttach(c.Structure):
    _fields_ = [('version', c.c_uint32), ('hosted', c.c_uint32), ('in_rings', c.c_uint32), ('flags', c.c_uint32),
                ('out_capacity', c.c_uint64), ('out_records', c.c_uint64), ('out_head', c.c_uint64), ('out_tail', c.c_uint64),
                ('in_capacity', c.c_uint64 * IN_RINGS_MAX), ('in_records', c.c_uint64 * IN_RINGS_MAX),
                ('in_head', c.c_uint64 * IN_RINGS_MAX), ('in_tail', c.c_uint64 * IN_RINGS_MAX),
                ('peers', WirePeer * PEERS)]


class BridgeConfig(c.Structure):
    _fields_ = [('version', c.c_uint32), ('in_rings', c.c_uint32), ('bind_addr', c.c_uint32), ('out_mode', c.c_uint32),
                ('port', c.c_uint16 * IN_RINGS_MAX), ('out_capacity', c.c_uint64), ('in_capacity', c.c_uint64),
                ('cu_context', c.c_void_p), ('cpu', c.c_int32), ('pad', c.c_uint32)]


assert c.sizeof(WirePeer) == 16 and c.sizeof(WireAttach) == 688 and c.sizeof(BridgeConfig) == 80


def addr_n(ip):
    """IPv4 text -> sin_addr.s_addr as the host reads it (network byte order in memory)."""
    return struct.unpack('=I', socket.inet_aton(ip))[0]


def port_n(port):
    """Host-order port -> sin_port (network order in memory)."""
    return socket.htons(port)


class Peer:
    """Where an identity is reached: ports[l] for lane l; src_ports None/0 = not compared (NAT)."""
    def __init__(self, ip, port0, port1, src0=0, src1=0):
        self.ip, self.ports, self.src = ip, (port0, port1), (src0, src1)


def load(path):
    lib = c.CDLL(str(path))
    lib.tc_bridge_create.argtypes = (c.POINTER(BridgeConfig), c.POINTER(WireAttach))
    lib.tc_bridge_create.restype = c.c_void_p
    for name in ('tc_bridge_start', 'tc_bridge_stop'):
        getattr(lib, name).argtypes, getattr(lib, name).restype = (c.c_void_p,), c.c_int
    lib.tc_bridge_counters.argtypes, lib.tc_bridge_counters.restype = (c.c_void_p, c.POINTER(c.c_uint64)), None
    lib.tc_bridge_destroy.argtypes, lib.tc_bridge_destroy.restype = (c.c_void_p,), None
    lib.tc_bridge_info.argtypes, lib.tc_bridge_info.restype = (), c.c_uint32
    lib.tc_bridge_last_error.argtypes, lib.tc_bridge_last_error.restype = (), c.c_char_p
    lib.tc_bridge_port.argtypes, lib.tc_bridge_port.restype = (c.c_void_p, c.c_uint32), c.c_int
    lib.tc_bridge_impair.argtypes, lib.tc_bridge_impair.restype = (c.c_void_p, c.c_char_p), c.c_int
    return lib


class Bridge:
    """One bridge: sockets on `ports` (one per inbound ring; ring l < 2 is lane l), rings in the
    CUDA context `context` (a CUcontext handle; current on this thread during create).
    out_mode 0: outbound ring in mapped pinned memory; 1: in VRAM, pulled by async D2H."""
    def __init__(self, lib_path, context, ports, *, bind='0.0.0.0', out_mode=0, out_capacity=256,
                 in_capacity=256, cpu=-1):
        self.lib = load(lib_path)
        cfg = BridgeConfig()
        cfg.version, cfg.in_rings, cfg.bind_addr, cfg.out_mode = ABI_VERSION, len(ports), addr_n(bind), out_mode
        for r, p in enumerate(ports):
            cfg.port[r] = p
        cfg.out_capacity, cfg.in_capacity = out_capacity, in_capacity
        cfg.cu_context = context.value if hasattr(context, 'value') else context
        cfg.cpu = cpu
        self.config, self.attach = cfg, WireAttach()
        # In a card host the native constructor reads libc getenv on this thread.
        with getattr(os.environ, 'bridge_environment', nullcontext)():
            self.handle = self.lib.tc_bridge_create(c.byref(cfg), c.byref(self.attach))
            if not self.handle:
                raise RuntimeError('tc_bridge_create: ' + self.lib.tc_bridge_last_error().decode())
        self.started = False

    @property
    def impair_build(self):
        return bool(self.lib.tc_bridge_info() & 1)

    def segment_counters(self):
        counts = (c.c_uint64 * 2)()
        read = self.lib.tc_bridge_segment_counters
        read.argtypes = (c.c_void_p, c.POINTER(c.c_uint64))
        read.restype = None
        read(self.handle, counts)
        return dict(calls=counts[0], datagrams=counts[1])

    def gro_counters(self):
        counts = (c.c_uint64 * 2)()
        read = self.lib.tc_bridge_gro_counters
        read.argtypes = (c.c_void_p, c.POINTER(c.c_uint64))
        read.restype = None
        read(self.handle, counts)
        return dict(groups=counts[0], datagrams=counts[1])

    def port(self, ring):
        return self.lib.tc_bridge_port(self.handle, ring)

    def enable_bootstrap_tcp(self, ring, peer_ip, peer_port):
        configure = self.lib.tc_bridge_bootstrap_tcp
        configure.argtypes = (c.c_void_p, c.c_uint32, c.c_uint32, c.c_uint16)
        configure.restype = c.c_int
        error = configure(self.handle, ring, addr_n(peer_ip), port_n(peer_port))
        if error:
            raise RuntimeError(f'bootstrap TCP listener: {os.strerror(error)}')

    # Receive stripes, measured capacity, receive diagnostics.
    @property
    def receive_features(self):
        return hasattr(self.lib, 'tc_bridge_rx_capacity')

    def stripe_ports(self, ring):
        ports = (c.c_uint16 * 64)()
        read = self.lib.tc_bridge_stripe_ports
        read.argtypes, read.restype = (c.c_void_p, c.c_uint32, c.POINTER(c.c_uint16), c.c_uint32), c.c_int
        n = read(self.handle, ring, ports, 64)
        if n < 1:
            raise RuntimeError('tc_bridge_stripe_ports failed')
        return list(ports[:n])

    def rx_capacity(self, ring):
        out = (c.c_uint64 * 4)()
        read = self.lib.tc_bridge_rx_capacity
        read.argtypes, read.restype = (c.c_void_p, c.c_uint32, c.POINTER(c.c_uint64)), c.c_int
        if read(self.handle, ring, out):
            raise RuntimeError('tc_bridge_rx_capacity failed')
        return dict(datagrams=out[0], rcvbuf=out[1], truesize=out[2], sockets=out[3])

    def rx_diag(self):
        out = (c.c_uint64 * 16)()
        read = self.lib.tc_bridge_rx_diag
        read.argtypes, read.restype = (c.c_void_p, c.POINTER(c.c_uint64)), None
        read(self.handle, out)
        w = list(out)
        rings = [dict(sockets=w[6 + 5 * r], capacity=w[7 + 5 * r], queue_high_bytes=w[8 + 5 * r],
                      kernel_drops=w[9 + 5 * r], queue_now_bytes=w[10 + 5 * r]) for r in range(2)]
        return dict(pass_gap_max_us=w[0] // 1000, pass_gaps_over_ms=w[1], push_max_us=w[2] // 1000,
                    pushes_over_ms=w[3], staged_backlog_max=w[4], copier=w[5], rings=rings)

    def rx_diag2(self):
        """Copy-enqueue histogram, card consumption stalls, ordered drain."""
        out = (c.c_uint64 * 64)()
        read = self.lib.tc_bridge_rx_diag2
        read.argtypes, read.restype = (c.c_void_p, c.POINTER(c.c_uint64)), None
        read(self.handle, out)
        w = list(out)
        rings = [dict(card_stall_ns=w[20 + 8 * r], card_stall_at_ns=w[21 + 8 * r], card_stall_unread=w[22 + 8 * r],
                      ordered_steps=w[23 + 8 * r], ordered_skips=w[24 + 8 * r], ordered_resyncs=w[25 + 8 * r],
                      sockets=w[26 + 8 * r]) for r in range(2)]
        return dict(push_hist_us_log2=w[0:16], push_max_at_ns=w[16], push_max_records=w[17], ordered=w[18],
                    rings=rings)

    # The mapped receive ring.
    @property
    def rx_mapped(self):
        return hasattr(self.lib, 'tc_bridge_rx_mapped_diag') and self.rx_mapped_diag()['format'] != 0

    def rx_ingest_stop(self):
        """Stop the card's ingest kernel (before anything synchronises the whole context)."""
        if self.handle and hasattr(self.lib, 'tc_bridge_rx_ingest_stop'):
            stop = self.lib.tc_bridge_rx_ingest_stop
            stop.argtypes, stop.restype = (c.c_void_p,), c.c_int
            stop(self.handle)

    def rx_mapped_diag(self):
        out = (c.c_uint64 * 160)()
        read = self.lib.tc_bridge_rx_mapped_diag
        read.argtypes, read.restype = (c.c_void_p, c.POINTER(c.c_uint64)), None
        read(self.handle, out)
        w = list(out)
        card_names = ('batches', 'slots', 'records', 'bytes', 'empty', 'device_full', 'device_full_max_ns', 'gap_max_ns',
                      'batch_max_ns', 'batch_max_at_ns', 'batch_max_slots', 'polls', 'started_ns', 'stopped_ns')
        rings = []
        for r in range(min(w[1], 3) if w[0] else 0):
            x = w[16 + 48 * r:16 + 48 * (r + 1)]
            card = dict(zip(card_names, x[16:30]))
            card['batch_hist_128ns_log2'] = x[32:48]
            rings.append(dict(slots=x[0], slot_bytes=x[1], write_combined=x[2], head=x[3], tail=x[4], published=x[5],
                              full_stops=x[6], full_max_ns=x[7], empty=x[8], groups=x[9], batch=x[10], card=card))
        return dict(format=w[0], rings_total=w[1], ingest_blocks=w[2], ingest_threads=w[3], ingest_sleep_ns=w[4],
                    syscalls=w[5], syscalls_data=w[6], busy_ns=w[7], rx_cpu_ns=w[8], push_ns=w[9], copier_cpu_ns=w[10],
                    pass_gap_max_ns=w[11], rings=rings)

    def tx_diag(self):
        """The outbound side's stamps (read after the run)."""
        out = (c.c_uint64 * 64)()
        read = self.lib.tc_bridge_tx_diag
        read.argtypes, read.restype = (c.c_void_p, c.POINTER(c.c_uint64)), None
        read(self.handle, out)
        w = list(out)
        return dict(batches=w[0], datagrams=w[1], lag_max_ns=w[2], copy_max_ns=w[3], send_max_ns=w[4], backlog_max=w[5],
                    full_passes=w[6], retries=w[7], out_mode=w[8], pass_gap_max_ns=w[9], capacity=w[10], copy_ns=w[11],
                    send_ns=w[12], busy_ns=w[13], thread_cpu_ns=w[14], cuda_calls=w[15], lag_hist_us_log2=w[16:32], send_hist_us_log2=w[32:48], copy_hist_us_log2=w[48:64])

    def set_peer(self, identity, peer):
        e = self.attach.peers[identity]
        e.addr = addr_n(peer.ip)
        e.port[0], e.port[1] = port_n(peer.ports[0]), port_n(peer.ports[1])
        e.src_port[0], e.src_port[1] = port_n(peer.src[0] or 0), port_n(peer.src[1] or 0)
        e.flags = PEER_PRESENT

    def attach_bytes(self):
        return bytes(self.attach)

    def start(self):
        """Its thread starts (pinned to the core given at create unless -1), busy-polling."""
        if self.lib.tc_bridge_start(self.handle):
            raise RuntimeError('tc_bridge_start: ' + self.lib.tc_bridge_last_error().decode())
        self.started = True

    def stop(self):
        if self.handle:
            self.lib.tc_bridge_stop(self.handle)
        self.started = False

    def impair(self, text):
        """TEST ONLY (libudp_bridge_impair.so): 'loss=5 delay=10 jitter=2 dup=1 reorder=3 seed=7
        cut=ADDR[:PORT]/MS cut=all/MS clear'."""
        if self.lib.tc_bridge_impair(self.handle, text.encode()):
            raise RuntimeError('tc_bridge_impair: ' + self.lib.tc_bridge_last_error().decode())

    def counters(self):
        words = (c.c_uint64 * 32)()
        self.lib.tc_bridge_counters(self.handle, words)
        w = list(words)
        out = dict(zip(COUNTERS, w[:8]))
        out['ring_in'] = w[8:8 + self.config.in_rings]
        out.update(zip(EXTRA, w[24:32]))
        return out

    def multihost_diag(self):
        if not self.handle or not hasattr(self.lib, 'tc_bridge_multihost_diag'):
            return None
        words = (c.c_uint64 * 32)()
        read = self.lib.tc_bridge_multihost_diag
        read.argtypes, read.restype = (c.c_void_p, c.POINTER(c.c_uint64)), None
        read(self.handle, words)
        w = list(words)
        peers = []
        for i in range(min(w[1], 4)):
            base = 16 + 4 * i
            peers.append(dict(addr=socket.inet_ntoa(w[base].to_bytes(4, 'little')),
                              sent_pkts=w[base + 1], sent_bytes=w[base + 2], drops=w[base + 3]))
        return dict(per_peer_tx=bool(w[0]), active_tx_peers=w[1], peer_queue_drops=w[2],
                    pace_waits=w[3], pace_wait_ns=w[4], relay_mode=w[5],
                    relay_leader_sent=w[6], relay_leader_saved=w[7], relay_leader_saved_bytes=w[8],
                    relay_leader_repairs=w[9], relay_follower_rx=w[10], relay_follower_fwd=w[11],
                    relay_follower_in_drops=w[12], relay_bad_src=w[13], relay_hb_rx=w[14],
                    relay_leader_demotions=w[15], peers=peers)

    def close(self):
        if self.handle:
            self.lib.tc_bridge_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
