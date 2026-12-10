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
# many validator processes a card holds (docs/runtime.md; the memory audit's
# 64 -> 40 KiB). A kernel whose local frame does not fit is refused at load (check_stack), never run short.
# Default 40 KiB (20 November, record section 29): the deepest frame of the adopted runtime is tc_runtime_step's
# 37,520 B (3,440 B, 9%, to spare). 40 KiB fits three validator processes on the 12 GB 4070; 48 KiB and 64 KiB do
# not (cuMemAlloc / cuCtxSetLimit out of memory). A module that grows past it is refused at load (check_stack):
# raise TC_STACK_BYTES for it (one or two processes a card fit 64 KiB), never lower the check.
import os
# TC_STACK_BYTES=fit: the context's stack is its first module's deepest frame, rounded up to 512 bytes, set once that
# module is loaded (a process that loads one module: a spot bundle's client role, TC_STACK_BYTES_CLIENT). A module
# loaded into the context later is checked against it, as against a fixed one.
STACK = None if os.environ.get('TC_STACK_BYTES') == 'fit' else int(os.environ.get('TC_STACK_BYTES', '40960'))


class Gpu:
    def __init__(self, fatbin, device=0):
        self.device = device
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
        self.copy_dtoh_async = self.api("cuMemcpyDtoHAsync_v2", Handle, U64, c.c_size_t, Handle)
        self._alloc_host = self.api("cuMemAllocHost_v2", c.POINTER(Handle), c.c_size_t)
        self._free_host = self.api("cuMemFreeHost", Handle)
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
        self.cooperative_shared = {}
        self._funcs = {}
        self._coop_ok = {}
        self._device_attrs = {}
        self.init(0)
        self.create(c.byref(self.context), 0, device)
        try:
            self.stack = STACK
            self.limit(0, STACK if STACK is not None else 512)
            self.load(c.byref(self.module), str(Path(fatbin).resolve()).encode())
            if self.stack is None:
                try:
                    deepest = max(self.frames().values(), default=0)
                except (RuntimeError, AttributeError):
                    deepest = 12288     # a driver without the enumeration (CUDA < 12.4): the bundles' fixed stack
                self.stack = max(512, (deepest + 511) // 512 * 512)
                self.limit(0, self.stack)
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
        stack = getattr(self, 'stack', STACK)
        if deepest[1] > stack:
            raise RuntimeError(f'kernel {deepest[0]} needs a {deepest[1]}-byte stack frame; TC_STACK_BYTES is {stack}')

    def api(self, name, *types):
        function = getattr(self.library, name)
        function.argtypes, function.restype = types, c.c_int
        def call(*args):
            status = function(*args)
            if status:
                raise RuntimeError(f"{name}: CUDA error {status}")
        return call

    # TC_TERM_VRAM_REPORT=1 (TEST, a card run's memory accounting): every allocation's size by the driver line that
    # asked for it, for vram_report.
    ALLOCATIONS = {} if os.environ.get('TC_TERM_VRAM_REPORT') == '1' else None

    def alloc(self, size):
        pointer = U64()
        self.allocate(c.byref(pointer), size)
        if Gpu.ALLOCATIONS is not None:
            import sys
            frame = sys._getframe(1)
            site = f'{Path(frame.f_code.co_filename).name}:{frame.f_lineno}'
            count, total = Gpu.ALLOCATIONS.get(site, (0, 0))
            Gpu.ALLOCATIONS[site] = (count + 1, total + int(size))
        return pointer

    def vram_report(self, role):
        """TC_TERM_VRAM_REPORT=1: one JSON line of this process's card memory once its setup is done: the card's used
        and free bytes, the context's stack limit and the local memory it reserves (limit x SMs x the threads an SM
        holds), and the driver's allocations by the line that asked (largest first). None when off."""
        if Gpu.ALLOCATIONS is None:
            return None
        free, total = c.c_size_t(), c.c_size_t()
        self.api("cuMemGetInfo_v2", c.POINTER(c.c_size_t), c.POINTER(c.c_size_t))(c.byref(free), c.byref(total))
        stack = c.c_size_t()
        self.api("cuCtxGetLimit", c.POINTER(c.c_size_t), U32)(c.byref(stack), 0)   # CU_LIMIT_STACK_SIZE
        sms, threads = c.c_int(), c.c_int()
        self.attribute(c.byref(sms), 16, self.device)        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        self.attribute(c.byref(threads), 39, self.device)    # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
        sites = sorted(Gpu.ALLOCATIONS.items(), key=lambda kv: -kv[1][1])
        mib = 1 << 20
        return dict(vram=dict(role=role, card_used_mib=(total.value - free.value) // mib, card_free_mib=free.value // mib,
                              stack_bytes=stack.value, local_reserved_mib=stack.value * sms.value * threads.value // mib,
                              allocated_mib=round(sum(t for _, t in Gpu.ALLOCATIONS.values()) / mib, 1),
                              top=[[site, n, round(t / mib, 2)] for site, (n, t) in sites[:20]]))

    def free(self, pointer):
        if pointer and pointer.value:
            if not hasattr(self, '_deallocate'):
                self._deallocate = self.api("cuMemFree_v2", U64)
            self._deallocate(pointer)

    def alloc_host(self, size):
        pointer = Handle()
        self._alloc_host(c.byref(pointer), size)
        return pointer

    def free_host(self, pointer):
        if pointer and pointer.value:
            self._free_host(pointer)

    def get_function(self, name):
        # Key by (module, name) so shallow copies with another CUmodule (e.g. Live.sink) never collide.
        key = (self.module.value, name)
        kernel = self._funcs.get(key)
        if kernel is None:
            kernel = Handle()
            self.function(c.byref(kernel), self.module, name.encode())
            self._funcs[key] = kernel
        return kernel

    def has_function(self, name):
        try:
            self.get_function(name)
            return True
        except RuntimeError as exc:
            if 'cuModuleGetFunction: CUDA error 500' in str(exc):
                return False
            raise

    def _device_attr(self, attr):
        val = self._device_attrs.get(attr)
        if val is None:
            out = c.c_int()
            self.attribute(c.byref(out), attr, self.device)
            val = out.value
            self._device_attrs[attr] = val
        return val

    def run(self, name, *args, threads=1, blocks=None, cooperative=False, shared=0):
        # shared: dynamic shared memory in bytes for this launch (0: none, as before).
        kernel = self.get_function(name)
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        if shared > self.cooperative_shared.get(kernel.value, 0):
            self.api("cuFuncSetAttribute", Handle, c.c_int, c.c_int)(kernel, 8, shared)  # MAX_DYNAMIC_SHARED_SIZE_BYTES
            self.cooperative_shared[kernel.value] = shared
        if cooperative:
            support = self._device_attr(95)
            sms = self._device_attr(16)
            occ_key = (self.module.value, name, threads, shared)
            active = self._coop_ok.get(occ_key)
            if active is None:
                out = c.c_int()
                self.occupancy(c.byref(out), kernel, threads, shared)
                active = out.value
                self._coop_ok[occ_key] = active
            # TC_SIGNER_SMS=k (environment): a default cooperative grid leaves k SMs free,
            # so the checkpoint signer launched beside the lease (4 blocks) never holds back the lease's blocks: with
            # every SM taken, the lease's grid waited for the signer's blocks to finish (~38 ms, no turn at all).
            # TC_JOB_SMS=k: k more SMs left to the persistent job kernel beside the lease (tc_runtime_jobs).
            if blocks is None: blocks = max(1, sms - int(os.environ.get('TC_SIGNER_SMS', '0')) - int(os.environ.get('TC_JOB_SMS', '0')))
            if not support or not 0 < blocks <= sms * active:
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
        kernel = self.get_function(name)
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        self.launch(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, pointers, None)
        return pointers

    def launch_cooperative_async(self, stream, name, *args, threads=1, blocks=1, shared=0):
        """A cooperative launch on `stream`, returning at once (a persistent kernel beside the lease); the arguments must
        outlive the launch."""
        kernel = self.get_function(name)
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        if shared > self.cooperative_shared.get(kernel.value, 0):
            self.api("cuFuncSetAttribute", Handle, c.c_int, c.c_int)(kernel, 8, shared)
            self.cooperative_shared[kernel.value] = shared
        self.cooperative(kernel, blocks, 1, 1, threads, 1, 1, shared, stream, pointers)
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
