"""Adaptive idle for the driver's polling threads (host polling only; the bridge side is udp_bridge/idle.inc).

The bridge library (host/udp_bridge/idle.inc) keeps one activity clock per validator process: every loop that
moves something notes it there, and a loop of a process that has been quiet for the spin window sleeps until
activity is noted again (an eventfd each) or its wait runs out. The service loop (cb_term_stream_gpu.py) and the
CUDA launch workers (cb_term_stream_host.OpaqueLaunchWorker) join it through this module:

- the service loop, while the process is busy, runs its turns back to back exactly as before. Once the bridge's
  threads have been quiet for half the spin window it compares the card's progress words (TC/stream progress:
  published, prepared, committed, released, produced and taken records, ...) with the last turn's: a change is
  activity (noted: it refreshes the clock and wakes the bridge's threads, so a record the turn produced leaves at
  once); no change for the whole window means idle, and the loop waits on the process's wake descriptor before its
  next turn: 50 us at first, doubling to TC_HOST_IDLE_TURN_MAX_US (default 10 ms). A datagram arriving, or any loop
  noting activity, ends the wait at once.
- a launch worker polls as before. Only with TC_HOST_IDLE_WORKER=1 does it, once the process is quiet, wait the
  same way (TC_HOST_IDLE_WORKER_*), its rechecks then once a wait: it watches a counter the card writes, which
  nothing notes, so a sleeping worker delays the launch the card asks for (card run 12101235: an order into an idle
  chain about 1.1 ms slower). gate(WORKER) is None by default.

TC_HOST_IDLE=0 (or TC_HOST_IDLE_TURN=0) keeps every loop polling as before. A bridge library without the
clock (a bundle built before it) leaves everything as it was.
"""
import ctypes
import time

TURN, WORKER = 5, 6      # idle::Loop in idle.inc
LIBRARY = None           # the bridge library: set once the endpoint has created its bridge (use())


def use(library):
    """The endpoint's bridge library (cb_term_bridge_process_gpu.py passes its bridge's own ctypes handle, so the gates
    share that very instance's clock: a second load under another path could be a second copy with a clock of its
    own, which no bridge thread notes). A path is opened (the host tests)."""
    global LIBRARY
    LIBRARY = library if isinstance(library, ctypes.CDLL) else str(library)


def name_thread(name):
    """The calling thread's name as the kernel shows it (top -H, /proc/*/task/*/comm; 15 bytes)."""
    try:
        ctypes.CDLL(None).prctl(15, ctypes.c_char_p(name.encode()[:15]), 0, 0, 0)   # PR_SET_NAME
    except (OSError, AttributeError):
        pass


def wake():
    """Wake every waiting loop of this process (a worker's close)."""
    lib = _lib()
    if lib is not None:
        lib.tc_idle_wake()


_LOADED = {}


def _lib():
    if LIBRARY is None:
        return None
    key = id(LIBRARY) if isinstance(LIBRARY, ctypes.CDLL) else LIBRARY
    lib = _LOADED.get(key)
    if lib is None:
        lib = LIBRARY if isinstance(LIBRARY, ctypes.CDLL) else ctypes.CDLL(LIBRARY)
        if not hasattr(lib, 'tc_idle_wait'):
            lib = False
        else:
            lib.tc_idle_words.argtypes, lib.tc_idle_words.restype = (), ctypes.c_void_p
            lib.tc_idle_note.argtypes, lib.tc_idle_note.restype = (), None
            lib.tc_idle_wake.argtypes, lib.tc_idle_wake.restype = (), None
            lib.tc_idle_wait.argtypes = (ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint32)
            lib.tc_idle_wait.restype = ctypes.c_int
            lib.tc_idle_settings.argtypes = (ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64))
            lib.tc_idle_settings.restype = ctypes.c_int
            lib.tc_idle_stats.argtypes, lib.tc_idle_stats.restype = (ctypes.POINTER(ctypes.c_uint64),), None
        _LOADED[key] = lib
    return lib or None


def stats():
    """The process's idle counters (tc_idle_stats), for a run's report; None without the clock."""
    lib = _lib()
    if lib is None:
        return None
    w = (ctypes.c_uint64 * 64)()
    lib.tc_idle_stats(w)
    names = ('RX', 'TX', 'COPIER', 'PEER', 'RELAY', 'TURN', 'WORKER')
    loops = {n: dict(waits=w[4 + 4 * i], woken=w[5 + 4 * i], expired=w[6 + 4 * i],
                     waited_ms=round(w[7 + 4 * i] / 1e6, 1)) for i, n in enumerate(names)}
    return dict(waiting=w[1], refreshes=w[2], wakes=w[3], loops=loops)


def timeline(limit=8192):
    """The 100 ms buckets in which a loop of this process began a wait: [[start_ns (CLOCK_MONOTONIC), waits], ...],
    oldest first (tc_idle_timeline); None without the clock. A bench compares it with its send window."""
    lib = _lib()
    if lib is None or not hasattr(lib, 'tc_idle_timeline'):
        return None
    out = (ctypes.c_uint64 * (2 * limit))()
    lib.tc_idle_timeline.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint)
    lib.tc_idle_timeline.restype = ctypes.c_uint
    n = lib.tc_idle_timeline(out, limit)
    return [[out[2 * i], out[2 * i + 1]] for i in range(n)]


class Gate:
    """One loop's idle state (a gate a thread: the wait ladder is the loop's own). None from gate() when off."""

    def __init__(self, lib, loop):
        self.lib, self.loop = lib, loop
        s = (ctypes.c_uint64 * 8)()
        if lib.tc_idle_settings(loop, s):
            raise ValueError(f'host idle: unknown loop {loop}')
        self.on, self.spin_ns, yield_ns, self.first_ns, self.max_ns = (int(v) for v in s[:5])
        self.spin_ns += yield_ns           # the driver's loops have no warm phase of their own: they wait after both
        self.half_ns = self.spin_ns // 2
        self.last = ctypes.c_uint64.from_address(lib.tc_idle_words())   # the process's latest activity
        self.step = self.first_ns
        self.stamp = None
        self.waits = self.woken = 0
        self.changed = [0] * 19    # which progress words woke the process from quiet (the run's audit: host_idle)

    def quiet_ns(self):
        return time.monotonic_ns() - self.last.value

    def rest(self, progress=None):
        """After a turn (the service loop). Returns True when it waited (the process is idle), False to go on at
        once as before. progress: the card's progress words (a ctypes array) this turn read; a change in them is
        the card's activity."""
        quiet = time.monotonic_ns() - self.last.value
        if quiet < self.half_ns:           # busy: the bridge's threads moved something within half the window
            self.step = self.first_ns
            return False
        if progress is not None:
            stamp = ctypes.string_at(ctypes.addressof(progress), min(ctypes.sizeof(progress), 19 * 8))
            if stamp != self.stamp:
                if self.stamp is not None:
                    for i in range(0, len(stamp), 8):
                        if stamp[i:i + 8] != self.stamp[i:i + 8]:
                            self.changed[i // 8] += 1
                self.stamp = stamp
                self.lib.tc_idle_note()    # the card moved: everything hot again, the bridge's threads awake
                self.step = self.first_ns
                return False
        if quiet < self.spin_ns:
            return False
        return self._wait()

    def idle(self):
        """A launch worker: whether the process has been quiet for the whole window."""
        return time.monotonic_ns() - self.last.value >= self.spin_ns

    def wait(self):
        """A launch worker, idle: one wait of the ladder."""
        return self._wait()

    def _wait(self):
        got = self.lib.tc_idle_wait(self.step, self.spin_ns, self.loop)
        if got < 0:                        # activity between the check and the wait: go on at once
            self.step = self.first_ns
            return False
        self.waits += 1
        self.woken += got
        self.step = self.first_ns if got else min(self.step * 2, self.max_ns)
        return True


def gate(loop):
    """A new gate for one loop of this process, or None (no bridge library with the clock yet, or turned off)."""
    lib = _lib()
    if lib is None:
        return None
    g = Gate(lib, loop)
    return g if g.on else None
