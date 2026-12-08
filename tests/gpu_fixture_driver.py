"""Small CUDA driver harness for GPU-only fixtures and opaque setup/readback."""
import ctypes as c
from pathlib import Path
import time

Handle, U32, U64 = c.c_void_p, c.c_uint, c.c_uint64
# The per-thread device stack every runner loads its kernels with: the runtime
# loader's (crates/tensor-gpu/src/cuda/runtime.rs and protocol.rs set 65,536),
# so a fixture never passes or fails on a stack size the chain does not run
# with. Set here only (since 11 November; before, runners chose 1 to 64 KiB).
#
# TC_STACK_BYTES (environment): the per-thread stack for this process's context. The driver reserves it for every
# thread the SMs can hold (limit x SMs x 1,536: 2.6 GiB on a 3060, 4.6 GB on a 4070 at 64 KiB), so it decides how
# many validator processes a card holds (the memory audit's
# 64 -> 40 KiB). A kernel whose local frame does not fit is refused at load (check_stack), never run short.
# Default 40 KiB (20 November, record section 29): the deepest frame of the adopted runtime is tc_runtime_step's
# 37,520 B (3,440 B, 9%, to spare). 40 KiB fits three validator processes on the 12 GB 4070; 48 KiB and 64 KiB do
# not (cuMemAlloc / cuCtxSetLimit out of memory). A module that grows past it is refused at load (check_stack):
# raise TC_STACK_BYTES for it (one or two processes a card fit 64 KiB), never lower the check.
import os
STACK = int(os.environ.get('TC_STACK_BYTES', '40960'))


class Gpu:
    def __init__(self, fatbin):
        try:
            self.library = c.CDLL("libcuda.so.1")
        except OSError:
            self.library = c.CDLL("/usr/lib/wsl/lib/libcuda.so.1")
        self.init = self.api("cuInit", U32)
        self.create = self.api("cuCtxCreate_v2", c.POINTER(Handle), U32, c.c_int)
        self.destroy = self.api("cuCtxDestroy_v2", Handle)
        self.limit = self.api("cuCtxSetLimit", U32, c.c_size_t)
        self.load = self.api("cuModuleLoad", c.POINTER(Handle), c.c_char_p)
        self.function = self.api("cuModuleGetFunction", c.POINTER(Handle), Handle, c.c_char_p)
        self.allocate = self.api("cuMemAlloc_v2", c.POINTER(U64), c.c_size_t)
        self.read = self.api("cuMemcpyDtoH_v2", Handle, U64, c.c_size_t)
        self.write = self.api("cuMemcpyHtoD_v2", U64, Handle, c.c_size_t)
        self.clear = self.api("cuMemsetD8_v2", U64, c.c_ubyte, c.c_size_t)
        self.launch = self.api("cuLaunchKernel", Handle, U32, U32, U32, U32, U32, U32, U32,
                               Handle, c.POINTER(Handle), c.POINTER(Handle))
        self.cooperative = self.api("cuLaunchCooperativeKernel", Handle, U32, U32, U32, U32, U32, U32, U32,
                                    Handle, c.POINTER(Handle))
        self.attribute = self.api("cuDeviceGetAttribute", c.POINTER(c.c_int), c.c_int, c.c_int)
        self.occupancy = self.api("cuOccupancyMaxActiveBlocksPerMultiprocessor", c.POINTER(c.c_int), Handle, c.c_int, c.c_size_t)
        self.sync = self.api("cuCtxSynchronize")
        # Launches on the legacy stream wait for that stream only: a kernel left
        # running on a non-blocking stream (launch_async) overlaps them.
        self.stream_sync = self.api("cuStreamSynchronize", Handle)
        self.stream_new = self.api("cuStreamCreate", c.POINTER(Handle), U32)
        self.stream_query_raw = getattr(self.library, "cuStreamQuery")
        self.stream_query_raw.argtypes, self.stream_query_raw.restype = (Handle,), c.c_int
        self.context, self.module = Handle(), Handle()
        self.init(0)
        self.create(c.byref(self.context), 0, 0)
        try:
            self.limit(0, STACK)
            self.load(c.byref(self.module), str(Path(fatbin).resolve()).encode())
            self.check_stack()
        except BaseException:
            self.close()
            raise

    def frames(self):
        """{kernel name: its local (stack) frame in bytes} for every kernel of the loaded module."""
        count = c.c_uint()
        self.api("cuModuleGetFunctionCount", c.POINTER(c.c_uint), Handle)(c.byref(count), self.module)
        funcs = (Handle * count.value)()
        self.api("cuModuleEnumerateFunctions", c.POINTER(Handle), c.c_uint, Handle)(funcs, count.value, self.module)
        get = self.api("cuFuncGetAttribute", c.POINTER(c.c_int), c.c_int, Handle)
        name_of = self.api("cuFuncGetName", c.POINTER(c.c_char_p), Handle)
        out = {}
        for f in funcs:
            v, n = c.c_int(), c.c_char_p()
            get(c.byref(v), 3, f)  # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            name_of(c.byref(n), f); out[n.value.decode()] = v.value
        return out

    def check_stack(self):
        """Refuse a module with a kernel whose local frame is larger than this process's stack (TC_STACK_BYTES)."""
        try:
            frames = self.frames()
        except (RuntimeError, AttributeError):
            return  # a driver without the enumeration (CUDA < 12.4): not checked
        deepest = max(frames.items(), key=lambda kv: kv[1]) if frames else ('', 0)
        if deepest[1] > STACK:
            raise RuntimeError(f'kernel {deepest[0]} needs a {deepest[1]}-byte stack frame; TC_STACK_BYTES is {STACK}')

    def api(self, name, *types):
        function = getattr(self.library, name)
        function.argtypes, function.restype = types, c.c_int
        def call(*args):
            status = function(*args)
            if status:
                raise RuntimeError(f"{name}: CUDA error {status}")
        return call

    def alloc(self, size):
        pointer = U64()
        self.allocate(c.byref(pointer), size)
        return pointer

    def run(self, name, *args, threads=1, blocks=None, cooperative=False, shared=0):
        # shared: dynamic shared memory in bytes for this launch (0: none, as before).
        kernel = Handle()
        self.function(c.byref(kernel), self.module, name.encode())
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        if shared:
            self.api("cuFuncSetAttribute", Handle, c.c_int, c.c_int)(kernel, 8, shared)  # MAX_DYNAMIC_SHARED_SIZE_BYTES
        if cooperative:
            support, sms, active = c.c_int(), c.c_int(), c.c_int()
            self.attribute(c.byref(support),95,0);self.attribute(c.byref(sms),16,0)
            self.occupancy(c.byref(active),kernel,threads,shared)
            # TC_SIGNER_SMS=k (environment): a default cooperative grid leaves k SMs free,
            # so the checkpoint signer launched beside the lease (4 blocks) never holds back the lease's blocks: with
            # every SM taken, the lease's grid waited for the signer's blocks to finish (~38 ms, no turn at all).
            # TC_JOB_SMS=k: k more SMs left to the persistent job kernel beside the lease (tc_runtime_jobs).
            if blocks is None: blocks = max(1, sms.value - int(os.environ.get('TC_SIGNER_SMS', '0')) - int(os.environ.get('TC_JOB_SMS', '0')))
            if not support.value or not 0 < blocks <= sms.value*active.value:
                raise RuntimeError('unsupported cooperative launch or grid exceeds residency bound')
            self.cooperative(kernel,blocks,1,1,threads,1,1,shared,None,pointers)
        else:
            self.launch(kernel, blocks or 1, 1, 1, threads, 1, 1, shared, None, pointers, None)
        self.stream_sync(None)

    def stream(self, *, high_priority=False):
        """A non-blocking stream: what runs there overlaps the legacy stream's launches."""
        stream = Handle()
        if high_priority:
            least, greatest = c.c_int(), c.c_int()
            self.api("cuCtxGetStreamPriorityRange", c.POINTER(c.c_int), c.POINTER(c.c_int))(
                c.byref(least), c.byref(greatest))
            self.api("cuStreamCreateWithPriority", c.POINTER(Handle), U32, c.c_int)(
                c.byref(stream), 1, greatest.value)
        else:
            self.stream_new(c.byref(stream), 1)
        return stream

    def launch_async(self, stream, name, *args, threads=1, blocks=1):
        """Launch on `stream` and return at once; the arguments must outlive the launch."""
        kernel = Handle()
        self.function(c.byref(kernel), self.module, name.encode())
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        self.launch(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, pointers, None)
        return pointers

    def launch_cooperative_async(self, stream, name, *args, threads=1, blocks=1):
        """A cooperative launch on `stream`, returning at once (a persistent kernel beside the lease); the arguments must
        outlive the launch."""
        kernel = Handle()
        self.function(c.byref(kernel), self.module, name.encode())
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        self.cooperative(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, pointers)
        return pointers

    def stream_idle(self, stream):
        status = self.stream_query_raw(stream)
        if status not in (0, 600):  # CUDA_SUCCESS, CUDA_ERROR_NOT_READY
            raise RuntimeError(f"cuStreamQuery: CUDA error {status}")
        return status == 0

    def close(self):
        if self.context:
            self.destroy(self.context)
            self.context = Handle()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class TimedGpu(Gpu):
    """The fixture driver, recording the wall time of every launch by entry point.

    The time is launch plus wait for completion, as the host sees it. The card
    also drives a display, so launches are meant to stay under half a second;
    launch_summary() says which did not."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.launches={}
    def run(self,name,*args,**kwargs):
        start=time.perf_counter();super().run(name,*args,**kwargs);ms=(time.perf_counter()-start)*1000
        entry=self.launches.setdefault(name,[0,0.0,0]);entry[0]+=1;entry[1]=max(entry[1],ms);entry[2]+=ms>500
    def launch_summary(self,suite):
        longest=max(self.launches,key=lambda name:self.launches[name][1],default=None)
        return {'launch_times':suite,'launches':sum(e[0] for e in self.launches.values()),
                'longest_ms':round(self.launches[longest][1],1) if longest else 0,'longest_entry':longest,
                'over_half_second':sum(e[2] for e in self.launches.values()),
                'over_half_second_by_entry':{name:e[2] for name,e in sorted(self.launches.items()) if e[2]},
                'longest_ms_by_entry':{name:round(e[1],1) for name,e in sorted(self.launches.items())}}
