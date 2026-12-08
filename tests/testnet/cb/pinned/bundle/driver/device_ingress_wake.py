"""Bind an optional opaque GPU recheck graph to the ordinary ingress graph."""
import ctypes as c
from pathlib import Path

from gpu_fixture_driver import Handle, U32, U64


class DeviceIngressWake:
    def __init__(self, gpu, stream, ring_head, lease_us):
        if not ring_head or not 1_000 <= lease_us <= 16_000:
            raise ValueError('device ingress graph needs a mapped head and a bounded lease')
        self.gpu, self.stream = gpu, stream
        self.lease_ns = lease_us * 1000
        self.state = gpu.alloc(56)
        self.config = gpu.alloc(16)
        self.module, self.stop_host, self.executable = Handle(), Handle(), Handle()
        self.closed = False
        self.signals = self.rechecks = self.launches = self.probes = self.leases = 0
        self.native = c.CDLL(str((Path(__file__).parent / 'libnotice-graph.so').resolve()))
        self.build = self.native.tc_notice_loop
        self.build.argtypes = (c.POINTER(Handle), Handle, Handle, Handle, U64, U64, U64, U64)
        self.build.restype = c.c_int
        self.publish = self.native.tc_notice_publish
        self.publish.argtypes = (Handle, U64)
        self.publish.restype = None
        try:
            gpu.api('cuMemHostAlloc', c.POINTER(Handle), c.c_size_t, U32)(c.byref(self.stop_host), 64, 2)
            self.publish(self.stop_host, 0)
            stop_device = U64()
            gpu.api('cuMemHostGetDevicePointer_v2', c.POINTER(U64), Handle, U32)(
                c.byref(stop_device), self.stop_host, 0)
            words = (U64 * 2)(ring_head, stop_device.value)
            gpu.write(self.config, words, 16)
            gpu.clear(self.state, 0, 56)
            image = Path(__file__).parent / 'ingress-probe-sm86.cubin'
            gpu.load(c.byref(self.module), bytes(image.resolve()))
            self.probe = Handle()
            gpu.function(c.byref(self.probe), self.module, b'ingress_probe')
            self.launch_graph = gpu.api('cuGraphLaunch', Handle, Handle)
        except BaseException:
            self.release()
            raise

    def instantiate(self, graph, executable):
        status = self.build(c.byref(executable), self.gpu.context, graph, self.probe,
                            self.config, self.state, U64(self.lease_ns), U64(120_000))
        if status:
            raise RuntimeError(f'device ingress graph rejected the captured owner: CUDA error {status}')
        self.executable = executable

    def check(self):
        if not self.closed and self.gpu.stream_idle(self.stream):
            self.launch_graph(self.executable, self.stream)
            self.launches += 1

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.publish(self.stop_host, 1)
        self.gpu.stream_sync(self.stream)
        words = (U64 * 7)()
        self.gpu.read(words, self.state, 56)
        self.probes, self.signals, self.rechecks, self.leases = words[3:]

    def release(self):
        if self.executable:
            self.close()
            self.gpu.api('cuGraphExecDestroy', Handle)(self.executable)
            self.executable = Handle()
        if self.module:
            self.gpu.api('cuModuleUnload', Handle)(self.module)
            self.module = Handle()
        if self.stop_host:
            self.gpu.api('cuMemFreeHost', Handle)(self.stop_host)
            self.stop_host = Handle()
