"""Small CUDA driver harness for GPU-only fixtures and opaque setup/readback."""
from contextlib import ExitStack
import ctypes as c
from pathlib import Path
import time
import threading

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
# TC_STACK_BYTES=fit: size the context's stack once at context creation from the deepest local frame across every
# module the process loads (primary + extra_modules), adding SINK_MALLOC_MARGIN for sink modules that call device
# malloc/free (core_b_market_pager.cuh), rounded up to 512 bytes. A module loaded into the context later is only
# checked against that fixed limit (check_stack), never raising cuCtxSetLimit after kernels may already be running.
SINK_MALLOC_MARGIN = 1024
STACK = None if os.environ.get('TC_STACK_BYTES') == 'fit' else int(os.environ.get('TC_STACK_BYTES', '40960'))


def cuda_library():
    try:
        return c.CDLL("libcuda.so.1")
    except OSError:
        return c.CDLL("/usr/lib/wsl/lib/libcuda.so.1")


class Driver:
    def api(self, name, *types):
        function = getattr(self.library, name)
        function.argtypes, function.restype = types, c.c_int
        def call(*args):
            status = function(*args)
            if status:
                raise RuntimeError(f"{name}: CUDA error {status}")
        return call


class SharedContext(Driver):
    """One context with an immutable stack limit, owned by the card daemon."""
    def __init__(self, device=0, stack_bytes=12288):
        if stack_bytes <= 0:
            raise ValueError('stack_bytes must be positive')
        self.device, self.stack = device, stack_bytes
        self.library = cuda_library()
        self.context = Handle()
        self._bind = self.api("cuCtxSetCurrent", Handle)
        self._destroy = self.api("cuCtxDestroy_v2", Handle)
        self.api("cuInit", U32)(0)
        self.api("cuCtxCreate_v2", c.POINTER(Handle), U32, c.c_int)(c.byref(self.context), 0, device)
        try:
            self.api("cuCtxSetLimit", U32, c.c_size_t)(0, self.stack)
        except BaseException:
            self.close()
            raise

    def bind_thread(self):
        self._bind(self.context)

    def close(self):
        if self.context:
            self._destroy(self.context)
            self.context = Handle()


# Resource calls also made directly through gpu.api() by the endpoint's helpers.
# (create function, output argument, destroy function, handle type)
_RESOURCES = (
    ('cuStreamCreate', 0, 'cuStreamDestroy_v2', Handle),
    ('cuStreamCreateWithPriority', 0, 'cuStreamDestroy_v2', Handle),
    ('cuGraphInstantiateWithFlags', 0, 'cuGraphExecDestroy', Handle),
    ('cuStreamEndCapture', 1, 'cuGraphDestroy', Handle),
    ('cuEventCreate', 0, 'cuEventDestroy_v2', Handle),
    ('cuMemAlloc_v2', 0, 'cuMemFree_v2', U64),
    ('cuMemAllocHost_v2', 0, 'cuMemFreeHost', Handle),
    ('cuMemHostAlloc', 0, 'cuMemFreeHost', Handle),
    ('cuModuleLoad', 0, 'cuModuleUnload', Handle),
)
_CREATES = {name: (index, destroy, kind) for name, index, destroy, kind in _RESOURCES}
_DESTROYS = {destroy: kind for _, _, destroy, kind in _RESOURCES}


class Gpu(Driver):
    def __init__(self, fatbin, device=0, extra_modules=(), shared_context=None):
        self._owns_context = shared_context is None
        self.default_stream = None
        self.endpoint_cleanup = None
        self.device = device
        if self._owns_context:
            self.library = cuda_library()
        else:
            self.endpoint_cleanup = ExitStack()
            shared_context.bind_thread()
            self.device = shared_context.device
            self.library = shared_context.library
            self.stack = shared_context.stack
            self._owned = {destroy: set() for destroy in _DESTROYS}
            self._owned_modules = self._owned['cuModuleUnload']
            self._owned_allocs = self._owned['cuMemFree_v2']
            self._owned_host_allocs = self._owned['cuMemFreeHost']
            self._owned_streams = self._owned['cuStreamDestroy_v2']
            self._resource_lock = threading.RLock()
            self._report_lock = self._resource_lock
            self._allocation_sites = {}
            self.ALLOCATIONS = {} if os.getenv('TC_TERM_VRAM_REPORT') == '1' else None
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
        # run() waits only for its own launch stream. Standalone uses the legacy
        # stream and shared endpoints use a nonblocking stream each.
        self.stream_sync = self.api("cuStreamSynchronize", Handle)
        self.stream_new = self.api("cuStreamCreate", c.POINTER(Handle), U32)
        self.stream_query_raw = getattr(self.library, "cuStreamQuery")
        self.stream_query_raw.argtypes, self.stream_query_raw.restype = (Handle,), c.c_int
        self.context, self.module = Handle(), Handle()
        self.preloaded_modules = {}
        self.cooperative_shared = {}
        self._funcs = {}
        self._coop_ok = {}
        self._device_attrs = {}
        if self._owns_context:
            self.init(0)
            self.create(c.byref(self.context), 0, device)
        else:
            self.context = shared_context.context
        try:
            self.stack_fit = self._owns_context and STACK is None
            if not self._owns_context:
                self.default_stream = self.stream()
                self.sync = self._sync_owned_streams
                self._configure_shared_transfers()
            # Load the primary module and any secondary modules before sizing the context stack once.
            # Setting CU_LIMIT_STACK_SIZE before any kernel launches avoids blocking against persistent
            # kernels (such as rx-ingest under TC_TERM_RX_MAPPED=1) and reserves local memory once.
            self.load(c.byref(self.module), str(Path(fatbin).resolve()).encode())
            loaded = [self.module]
            for extra in extra_modules:
                key = Path(extra).resolve()
                if key in self.preloaded_modules:
                    continue
                mod = Handle()
                self.load(c.byref(mod), str(key).encode())
                self.preloaded_modules[key] = mod
                loaded.append(mod)
            if self.stack_fit:
                need = 512
                for mod in loaded:
                    frames = self.frames(mod)
                    deepest = max(frames.values(), default=0)
                    need = max(need, self._round_stack(deepest + self._stack_margin(frames)))
                self.stack = need
            elif self._owns_context:
                self.stack = STACK
            if self._owns_context:
                self.limit(0, self.stack)
                for mod in loaded:
                    self.check_stack(mod)
        except BaseException:
            self.close()
            raise

    def api(self, name, *types):
        if self._owns_context:
            return super().api(name, *types)
        # Independent ctypes prototypes: endpoint helpers can request different
        # (ABI-equivalent) pointer types for the same symbol on different threads.
        function = self.library[name]
        function.argtypes, function.restype = types, c.c_int

        def invoke(*args):
            status = function(*args)
            if status:
                raise RuntimeError(f"{name}: CUDA error {status}")

        if name in _CREATES:
            index, destroy, kind = _CREATES[name]
            def create(*args):
                with self._resource_lock:
                    invoke(*args)
                    handle = c.cast(args[index], c.POINTER(kind))[0]
                    self._owned[destroy].add(handle)
                if name == 'cuModuleLoad':
                    self.check_stack(Handle(handle))
            return create
        if name in _DESTROYS:
            def release(handle):
                with self._resource_lock:
                    invoke(handle)
                    address = getattr(handle, 'value', handle)
                    self._owned[name].discard(address)
                    if name == 'cuMemFree_v2' and address in self._allocation_sites:
                        site, size = self._allocation_sites.pop(address)
                        count, total = self.ALLOCATIONS[site]
                        if count == 1:
                            del self.ALLOCATIONS[site]
                        else:
                            self.ALLOCATIONS[site] = count - 1, total - size
            return release
        return invoke

    def _configure_shared_transfers(self):
        # The synchronous HtoD API accepts pageable Python buffers, but can
        # return after staging. Finish that thread's transfer before another
        # nonblocking stream can consume the destination.
        upload = self.api("cuMemcpyHtoD_v2_ptds", U64, Handle, c.c_size_t)
        sync = self.stream_sync
        def write(*args):
            upload(*args)
            sync(Handle(2))  # CU_STREAM_PER_THREAD
        self.write = write
        self.read = self.api("cuMemcpyDtoH_v2_ptds", Handle, U64, c.c_size_t)
        memset = self.api("cuMemsetD8Async", U64, c.c_ubyte, c.c_size_t, Handle)
        def clear(*args):
            memset(*args, self.default_stream)
            sync(self.default_stream)
        self.clear = clear
        self.stream_sync = lambda stream: sync(self.default_stream if stream is None else stream)
        # No stream (None) is this endpoint's default stream for the asynchronous calls too, the stream stream_sync(None)
        # waits for: transfer_journal's reconcile and FactRecovery.step(None) launch with None and then sync None. On the
        # context's legacy stream such a launch was not waited for there (only a later copy on this thread's per-thread
        # stream happened to wait), and every endpoint's per-thread-stream copies on the card waited for it.
        copy_async = self.copy_dtoh_async
        self.copy_dtoh_async = lambda dst, src, size, stream: copy_async(
            dst, src, size, self.default_stream if stream is None else stream)

    def _sync_owned_streams(self):
        for stream in tuple(self._owned_streams):
            self.stream_sync(Handle(stream))

    @staticmethod
    def _round_stack(need):
        return max(512, (need + 511) // 512 * 512)

    @staticmethod
    def _stack_margin(frames):
        # Both futures and spot sinks call device malloc/free (core_b_market_pager.cuh), whose
        # driver-internal stack frames are absent from CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES.
        return SINK_MALLOC_MARGIN if any(name.startswith('tc_live_sink_') for name in frames) else 0

    def claim_module(self, path):
        """Return a preloaded module handle for `path`, or load it into this context."""
        key = Path(path).resolve()
        mod = self.preloaded_modules.pop(key, None)
        if mod is not None:
            return mod
        mod = Handle()
        self.load(c.byref(mod), str(key).encode())
        return mod

    def frames(self, module=None):
        """{kernel name: its local (stack) frame in bytes} for every kernel of the loaded module."""
        mod = self.module if module is None else module
        try:
            get_count = self.api("cuModuleGetFunctionCount", c.POINTER(c.c_uint), Handle)
            enumerate_funcs = self.api("cuModuleEnumerateFunctions", c.POINTER(Handle), c.c_uint, Handle)
        except AttributeError as exc:
            raise RuntimeError(
                f'CUDA driver lacks module function enumeration ({exc}); refusing unchecked stack limit'
            ) from exc
        count = c.c_uint()
        get_count(c.byref(count), mod)
        funcs = (Handle * count.value)()
        enumerate_funcs(funcs, count.value, mod)
        get = self.api("cuFuncGetAttribute", c.POINTER(c.c_int), c.c_int, Handle)
        name_of = self.api("cuFuncGetName", c.POINTER(c.c_char_p), Handle)
        out = {}
        for f in funcs:
            v, n = c.c_int(), c.c_char_p()
            get(c.byref(v), 3, f)  # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
            name_of(c.byref(n), f); out[n.value.decode()] = v.value
        return out

    def check_stack(self, module=None):
        """Refuse a module with a kernel whose local frame is larger than this process's stack (TC_STACK_BYTES)."""
        frames = self.frames(module)
        deepest = max(frames.items(), key=lambda kv: kv[1]) if frames else ('', 0)
        margin = self._stack_margin(frames) if getattr(self, 'stack_fit', False) else 0
        need = deepest[1] + margin
        stack = getattr(self, 'stack', STACK)
        if need > stack:
            extra = f' (+ {margin}-byte device malloc margin = {need})' if margin else ''
            raise RuntimeError(f'kernel {deepest[0]} needs a {deepest[1]}-byte stack frame{extra}; TC_STACK_BYTES is {stack}')

    # TC_TERM_VRAM_REPORT=1 (TEST, a card run's memory accounting): every allocation's size by the driver line that
    # asked for it, for vram_report.
    _report_lock = threading.Lock()
    ALLOCATIONS = {} if os.environ.get('TC_TERM_VRAM_REPORT') == '1' else None

    def alloc(self, size):
        pointer = U64()
        self.allocate(c.byref(pointer), size)
        if self.ALLOCATIONS is not None:
            import sys
            frame = sys._getframe(1)
            site = f'{Path(frame.f_code.co_filename).name}:{frame.f_lineno}'
            with self._report_lock:
                count, total = self.ALLOCATIONS.get(site, (0, 0))
                self.ALLOCATIONS[site] = (count + 1, total + int(size))
                if not self._owns_context:
                    self._allocation_sites[pointer.value] = site, int(size)
        return pointer

    def vram_report(self, role):
        """TC_TERM_VRAM_REPORT=1: one JSON line of this process's card memory once its setup is done: the card's used
        and free bytes, the context's stack limit and the local memory it reserves (limit x SMs x the threads an SM
        holds), and the driver's allocations by the line that asked (largest first). None when off."""
        if self.ALLOCATIONS is None:
            return None
        free, total = c.c_size_t(), c.c_size_t()
        self.api("cuMemGetInfo_v2", c.POINTER(c.c_size_t), c.POINTER(c.c_size_t))(c.byref(free), c.byref(total))
        stack = c.c_size_t()
        self.api("cuCtxGetLimit", c.POINTER(c.c_size_t), U32)(c.byref(stack), 0)   # CU_LIMIT_STACK_SIZE
        sms, threads = c.c_int(), c.c_int()
        self.attribute(c.byref(sms), 16, self.device)        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        self.attribute(c.byref(threads), 39, self.device)    # CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR
        with self._report_lock:
            sites = sorted(self.ALLOCATIONS.items(), key=lambda kv: -kv[1][1])
        mib = 1 << 20
        return dict(vram=dict(role=role, card_used_mib=(total.value - free.value) // mib, card_free_mib=free.value // mib,
                              stack_bytes=stack.value, local_reserved_mib=stack.value * sms.value * threads.value // mib,
                              allocated_mib=round(sum(t for _, (_, t) in sites) / mib, 1),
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
            self.cooperative(kernel,blocks,1,1,threads,1,1,shared,self.default_stream,pointers)
        else:
            self.launch(kernel, blocks or 1, 1, 1, threads, 1, 1, shared, self.default_stream, pointers, None)
        self.stream_sync(self.default_stream)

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
        """Launch on `stream` and return at once; the arguments must outlive the launch. None: the legacy stream, on the
        shared card host this endpoint's default stream (_configure_shared_transfers)."""
        stream = self.default_stream if stream is None else stream
        kernel = self.get_function(name)
        pointers = (Handle * len(args))(*(c.addressof(arg) for arg in args))
        self.launch(kernel, blocks, 1, 1, threads, 1, 1, 0, stream, pointers, None)
        return pointers

    def launch_cooperative_async(self, stream, name, *args, threads=1, blocks=1, shared=0):
        """A cooperative launch on `stream`, returning at once (a persistent kernel beside the lease); the arguments must
        outlive the launch."""
        stream = self.default_stream if stream is None else stream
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
        self.preloaded_modules.clear()
        if not self.context:
            return
        if self._owns_context:
            self.destroy(self.context)
        else:
            errors = []
            try:
                self.endpoint_cleanup.close()
            except Exception as exc:
                errors.append(str(exc))
            for stream in tuple(self._owned_streams):
                try:
                    self.stream_sync(Handle(stream))
                except RuntimeError as exc:
                    errors.append(str(exc))
            for destroy, handles in self._owned.items():
                if handles:
                    release = self.api(destroy, _DESTROYS[destroy])
                    for handle in tuple(handles):
                        try:
                            release(_DESTROYS[destroy](handle))
                        except RuntimeError as exc:
                            errors.append(str(exc))
            if errors:
                raise RuntimeError('endpoint CUDA teardown failed: ' + ', '.join(errors))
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
