"""Clock samples for the receipt fixture when the client uses another GPU."""
import copy
import ctypes
import os
import time

from gpu_fixture_driver import Handle, U64


class Clock:
    def __init__(self, gpu, image):
        self.gpu = copy.copy(gpu)
        self.gpu.module = Handle()
        gpu.load(ctypes.byref(self.gpu.module), os.fsencode(image))
        self.device = gpu.alloc(ctypes.sizeof(U64))

    def capture(self):
        samples = []
        stamp = U64()
        for _ in range(9):
            lo = time.monotonic_ns()
            self.gpu.run('tc_live_clock_sample', self.device)
            self.gpu.read(ctypes.byref(stamp), self.device, ctypes.sizeof(stamp))
            hi = time.monotonic_ns()
            samples.append((lo, stamp.value, hi))
        return min(samples, key=lambda s: s[2] - s[0])


def axis(samples):
    (lo0, g0, hi0), (lo1, g1, hi1) = samples
    h0, h1 = (lo0 + hi0) // 2, (lo1 + hi1) // 2
    if not 0 < g0 < g1 or not 0 < lo0 <= hi0 < lo1 <= hi1:
        raise RuntimeError('invalid GPU clock samples')
    if not 0.995 < (h1 - h0) / (g1 - g0) < 1.005:
        raise RuntimeError('the benchmark clock drift exceeds the meter range')
    return g0, g1 - g0, h0, h1 - h0, max(hi0 - lo0, hi1 - lo1)


def gpu_to_host(samples):
    """Locate GPU diagnostic stamps on the external process host clock."""
    g, gspan, h, hspan, width = axis(samples)

    def convert(stamp):
        if not g <= stamp <= g + gspan:
            raise RuntimeError('GPU stamp falls outside the calibration interval')
        return h + (stamp - g) * hspan // gspan

    return convert, width


def client_to_leader(leader, client):
    """Interpolate two GPU timers using the shared process host clock."""

    lead_g, lead_gspan, lead_h, lead_hspan, lead_width = axis(leader)
    client_g, client_gspan, client_h, client_hspan, client_width = axis(client)

    def convert(stamp):
        if not client_g <= stamp <= client_g + client_gspan:
            raise RuntimeError('client stamp falls outside the calibration interval')
        host = client_h + (stamp - client_g) * client_hspan // client_gspan
        return lead_g + (host - lead_h) * lead_gspan // lead_hspan

    return convert, dict(method='two shared monotonic-clock brackets per GPU',
                         leader_max_sample_width_ns=lead_width, client_max_sample_width_ns=client_width)
