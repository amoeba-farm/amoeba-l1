"""A local term endpoint host. One process and one CUDA context own a physical card."""
import argparse
from collections import OrderedDict
from collections.abc import MutableMapping
from contextlib import contextmanager, nullcontext
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import traceback
import uuid


BRIDGE_INIT_LOCK = threading.Lock()


class ThreadLocalEnviron(MutableMapping):
    """The launcher's complete environment, shared with that endpoint's child threads."""
    def __init__(self, real):
        self.real = real
        self.base = dict(real)

    @property
    def values_for_thread(self):
        return getattr(threading.current_thread(), '_card_env', self.base)

    def __getitem__(self, key):
        return self.values_for_thread[key]

    def __setitem__(self, key, value):
        self.values_for_thread[key] = value

    def __delitem__(self, key):
        del self.values_for_thread[key]

    def __iter__(self):
        return iter(self.values_for_thread)

    def __len__(self):
        return len(self.values_for_thread)

    def copy(self):
        return self.values_for_thread.copy()

    @contextmanager
    def bind(self, env):
        thread = threading.current_thread()
        previous = getattr(thread, '_card_env', None)
        thread._card_env = dict(env)
        try:
            yield
        finally:
            if previous is None:
                del thread._card_env
            else:
                thread._card_env = previous

    def context_fence(self):
        """What a CUDA graph capture on this card holds (cb_term_stream_gpu capture_graph): tc_bridge_create's
        context-wide fence (cuCtxSynchronize) on another endpoint fails while any stream of the context captures
        (CUDA error 900) and invalidates that capture (901), so captures and bridge setups take turns."""
        return BRIDGE_INIT_LOCK

    @contextmanager
    def bridge_environment(self):
        def settings(env):
            return {k: v for k, v in env.items() if k.startswith('TC_BRIDGE_')
                    or k in ('TC_TERM_FRAG_TRACE', 'TC_TERM_FRAG_TRACE_HOST_RECORDS')}

        def apply(old, new):
            for key in old.keys() - new.keys():
                self.real.pop(key, None)
            for key, value in new.items():
                if old.get(key) != value:
                    self.real[key] = value

        # tc_bridge_create ends with a context-wide fence. A later bridge on
        # this card would wait forever behind an open-ended rx-ingest kernel.
        if self.get('TC_BRIDGE_RX_MAPPED', '0') not in ('', '0'):
            raise ValueError('shared card host: persistent mapped RX needs a stream-scoped native bridge setup')
        # The optional diagnostics keep process-lifetime C++ statics, shared by all
        # instances of the library. They cannot report per-endpoint values here.
        if self.get('TC_TERM_FRAG_TRACE') == '1' or self.get('TC_BRIDGE_TEST_STALL_US', '0') not in ('', '0'):
            raise ValueError('shared card host: the native fragment trace and stall injection are process-wide')
        wanted = settings(self)
        with BRIDGE_INIT_LOCK:
            saved = settings(self.real)
            try:
                apply(saved, wanted)
                yield
            finally:
                apply(settings(self.real), saved)


class _EndpointOutput:
    """Keep the existing service term's run.log usable by the gateway and benchmarks."""
    def __init__(self, fallback):
        self.fallback = fallback

    def __getattr__(self, name):
        stream = getattr(threading.current_thread(), '_card_output', None) or self.fallback
        return getattr(stream, name)


@contextmanager
def endpoint_environment():
    # The driver creates Thread and ThreadPoolExecutor workers several layers below
    # endpoint(). Capture their parent's environment and output at Thread.start.
    env = ThreadLocalEnviron(os.environ)
    start = threading.Thread.start
    stdout, stderr = sys.stdout, sys.stderr

    def inherit(thread, *args, **kwargs):
        parent = threading.current_thread()
        if hasattr(parent, '_card_env'):
            thread._card_env = parent._card_env
            thread._card_output = getattr(parent, '_card_output', None)
        return start(thread, *args, **kwargs)

    os.environ = env
    sys.stdout, sys.stderr = _EndpointOutput(stdout), _EndpointOutput(stderr)
    threading.Thread.start = inherit
    try:
        yield env
    finally:
        threading.Thread.start = start
        sys.stdout, sys.stderr = stdout, stderr
        os.environ = env.real


def _line(message):
    return json.dumps(message).encode() + b'\n'


def _connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(os.fspath(path))
        return sock
    except BaseException:
        sock.close()
        raise


def request(path, message, timeout=None):
    with _connect(path) as sock, sock.makefile('rb') as reader:
        if timeout is not None:
            sock.settimeout(timeout)
        sock.sendall(_line(message))
        return json.loads(reader.readline())


class CardHostClient:
    """Popen's lifecycle for one run connection. Half-close requests a clean stop."""
    def __init__(self, path, argv, env, endpoint_id=None):
        self.args = list(argv)
        self.endpoint_id = endpoint_id or uuid.uuid4().hex
        self.returncode = None
        self.error = None
        self._done = threading.Event()
        self._socket = _connect(path)
        try:
            self._socket.sendall(_line(dict(op='run', argv=self.args, env=env, endpoint_id=self.endpoint_id)))
            threading.Thread(target=self._receive, daemon=True).start()
        except BaseException:
            self._socket.close()
            raise

    def _receive(self):
        code = 1
        try:
            with self._socket.makefile('rb') as reader:
                result = json.loads(reader.readline())
            code = result['returncode']
            self.error = result.get('error')
        except Exception as exc:
            self.error = f'card host connection lost: {exc}'
        finally:
            self._socket.close()
            if self.error:
                print(self.error, file=sys.stderr, flush=True)
            self.returncode = code
            self._done.set()

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode

    def terminate(self):
        try:
            self._socket.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # already finished or disconnected

    kill = terminate


def run_endpoint(argv, ctx, stop):
    from cb_term_bridge_process_gpu import endpoint, parse_args
    from cb_term_stream_host import SERVICE_STOP, ServiceStop, service_stop_export
    args = parse_args(argv)
    if args.role is None or args.directory is None or args.roster:
        raise ValueError('card host needs a local endpoint role and run directory')
    with ((args.directory.parent / 'run.log').open('a', buffering=1)
          if os.getenv('TC_TERM_SERVICE') == '1' else nullcontext()) as log:
        thread = threading.current_thread()
        thread._card_output = log
        try:
            endpoint(args, shared_context=ctx, stop_event=stop)
        except ServiceStop as exc:
            if not stop.is_set():
                raise
            # Identity/ready barriers may be cancelled before the stream owner
            # exists. An unexecuted service validator still leaves its stop export.
            if (os.getenv('TC_TERM_SERVICE') == '1' and args.role < 4 and args.funded_corpus
                    and SERVICE_STOP.phase == 'setup' and not getattr(args, 'service_live', None)):
                service_stop_export(args, None, exc)
            return -signal.SIGTERM
        finally:
            del thread._card_output
    return 0


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            msg = json.loads(self.rfile.readline())
            response = self.server.dispatch(msg, self.connection)
        except BaseException:
            response = dict(ok=False, returncode=1, error=traceback.format_exc())
        try:
            self.wfile.write(_line(response))
        except OSError:
            pass  # the launcher went away


class CardHost(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    def __init__(self, path, card, context, environment, runner=run_endpoint):
        self.card, self.context, self.environment = str(card), context, environment
        self.runner = runner
        self.active = {}
        self.connections = set()
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        super().__init__(str(path), _Handler)

    def server_bind(self):
        super().server_bind()
        os.chmod(self.server_address, 0o600)  # restrict access before listen()

    def process_request(self, sock, addr):
        with self.lock:
            self.connections.add(sock)
        super().process_request(sock, addr)

    def shutdown_request(self, sock):
        with self.lock:
            self.connections.discard(sock)
        super().shutdown_request(sock)

    def dispatch(self, msg, sock):
        op = msg['op']
        with self.lock:
            if op == 'ping':
                return dict(ok=True, card=self.card, stack_bytes=self.context.stack, active_endpoints=len(self.active))
            key = msg['endpoint_id']
            if op == 'stop':
                event = self.active.get(key)
                if event:
                    event.set()
                return dict(ok=event is not None)
            if op != 'run' or not isinstance(key, str) or not key or key in self.active or self.stopping.is_set():
                raise ValueError('invalid operation, duplicate endpoint, or card host stopping')
            env, argv = msg['env'], msg['argv']
            if not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values()):
                raise ValueError('endpoint env must contain strings')
            if not isinstance(argv, list) or not all(isinstance(v, str) for v in argv):
                raise ValueError('endpoint argv must be a list of strings')
            self.active[key] = stop = threading.Event()

        def disconnect():
            try:
                sock.recv(1)
            except OSError:
                pass
            stop.set()

        watcher = threading.Thread(target=disconnect)
        try:
            watcher.start()
            with self.environment.bind(dict(env, CUDA_VISIBLE_DEVICES=self.card)):
                code = self.runner(argv, self.context, stop)
            return dict(ok=code == 0, returncode=code)
        finally:
            try:
                sock.shutdown(socket.SHUT_RD)
            except OSError:
                pass
            if watcher.ident is not None:
                watcher.join()
            with self.lock:
                del self.active[key]

    def serve(self):
        self.timeout = 0.1
        try:
            while not self.stopping.is_set():
                self.handle_request()
        finally:
            with self.lock:
                for stop in self.active.values():
                    stop.set()
                for sock in self.connections:
                    try:
                        sock.shutdown(socket.SHUT_RD)
                    except OSError:
                        pass
            self.server_close()  # ThreadingMixIn joins workers, including stop exports.
            Path(self.server_address).unlink(missing_ok=True)


class PagedPoolManager:
    """Exclusive access to a single quiescent paged sink, with one backing allocation per market.

    The caller binds the common genesis and initializes each market with its normal opening
    kernels. Independent service endpoints use separate sinks. Only a caller scheduling a
    paged sink uses this manager. The owning Gpu releases the module and its allocations.
    """
    def __init__(self, sink, hot_slots):
        from gpu_fixture_driver import Handle, U32, U64
        self.sink = sink
        self.bind = sink.api('cuCtxSetCurrent', Handle)
        self.bind(sink.context)
        self.lock = threading.Lock()
        self.result = sink.alloc(6 * 8)
        self.backing = {}  # market id -> (module slot, device address, capacity)
        self.hot = OrderedDict()  # LRU to MRU, market id -> hot index
        self.active = None
        self.failed = False
        self.hot_slots = hot_slots
        _, self.header, self.capacity, hot_cap = self._call(
            'bind_compressed_market', U32(0), U32(0), U64(0), U64(0), words=4)
        if not 0 < hot_slots <= hot_cap:
            raise ValueError(f'compiled sink has {hot_cap} hot slots')
        _, state_bytes = self._call('bind_genesis', U64(0), U64(0), words=2)
        for index in range(hot_slots):
            self._require('bind_hot_slot', U32(index), sink.alloc(state_bytes), U64(state_bytes))

    def _call(self, name, *args, words=1, grid=False):
        from gpu_fixture_driver import U64
        self.sink.run('tc_live_sink_' + name, *args, self.result,
                      **(dict(threads=128, cooperative=True) if grid else {}))
        result = (U64 * words)()
        self.sink.read(result, self.result, ctypes.sizeof(result))
        return list(result)

    def _require(self, name, *args, grid=False):
        if self._call(name, *args, grid=grid)[0] != 1:
            raise RuntimeError(f'paged sink refused {name}')

    def _reserve(self, mid, slot, size):
        from gpu_fixture_driver import U32, U64
        previous = self.backing.get(mid)
        buf = self.sink.alloc(size)
        try:
            self._require('bind_compressed_market', U32(slot), U32(mid), buf, U64(size))
        except BaseException:
            self.sink.free(buf)
            raise
        self.backing[mid] = slot, buf, size
        if previous:
            self.sink.free(previous[1])

    def _image_size(self, slot):
        from gpu_fixture_driver import U32, U64
        _, size = self._call('dehydrate_market', U32(slot), U64(0), U64(0), words=2, grid=True)
        if size < self.header:
            raise RuntimeError(f'invalid compressed image size for slot {slot}: {size}')
        return size

    def _prepare_switch(self):
        # A trade may have grown the active state. The pager needs this space both
        # for its keys on a warm switch and for a full image on a later eviction.
        if self.active is not None:
            slot, _, capacity = self.backing[self.active]
            size = self._image_size(slot)
            if size > capacity:
                self._reserve(self.active, slot, size)

    def _bind_thread(self):
        if self.failed:
            raise RuntimeError('paged sink initialization failed, discard this module')
        self.bind(self.sink.context)

    def _next_hot(self):
        if len(self.hot) < self.hot_slots:
            return len(self.hot)
        return next(iter(self.hot.values()))

    def _selected(self, mid, index):
        if mid not in self.hot and len(self.hot) == self.hot_slots:
            self.hot.popitem(last=False)
        self.hot[mid] = index
        self.hot.move_to_end(mid)
        self.active = mid

    def add_market(self, market_id, initialize):
        """initialize(slot) runs and checks init (slot zero) or init_market on this sink."""
        with self.lock:
            self._bind_thread()
            if market_id in self.backing or not 0 <= market_id < 1 << 32:
                raise ValueError(f'invalid or duplicate market id {market_id}')
            slot = len(self.backing)
            if slot >= self.capacity:
                raise ValueError(f'compiled sink has {self.capacity} market slots')
            self._prepare_switch()
            index = self._next_hot()
            self._reserve(market_id, slot, self.header)
            try:
                initialize(slot)
            except BaseException:
                # init_market may have changed device residency before failing.
                # A partially initialized module cannot safely serve another slot.
                self.failed = True
                raise
            self._selected(market_id, index)

    @contextmanager
    def market(self, market_id):
        """Hold selection for the entire operation, including its synchronized kernel launches."""
        from gpu_fixture_driver import U32, U64
        with self.lock:
            self._bind_thread()
            slot, buf, _ = self.backing[market_id]
            if market_id != self.active:
                self._prepare_switch()
                if market_id in self.hot:
                    index = self.hot[market_id]
                    self._require('select_market', U32(slot), grid=True)
                else:
                    index = self._next_hot()
                    # Querying a cold slot reads its existing image without switching.
                    size = self._image_size(slot)
                    self._require('hydrate_market', U32(slot), U32(index), buf, U64(size), grid=True)
                self._selected(market_id, index)
            try:
                yield self.sink
            finally:
                # An asynchronous launch may still reference this slot when the
                # caller releases it. Shared Gpu.sync waits only for its streams.
                self.sink.sync()

    def stats(self):
        """Authoritative counts from the loaded module, including actual compressed bytes."""
        with self.lock:
            self._bind_thread()
            counts = self._call('market_vram_stats', words=6)
            return dict(zip(('markets', 'hot', 'cold', 'compressed_bytes', 'evictions', 'hydrations'), counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    serve = parser.add_subparsers(dest='command', required=True).add_parser('serve')
    serve.add_argument('--card', required=True)
    serve.add_argument('--socket', required=True, type=Path)
    serve.add_argument('--stack-bytes', default=12288, type=int)
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.card
    from gpu_fixture_driver import SharedContext
    ctx = SharedContext(device=0, stack_bytes=args.stack_bytes)
    try:
        with endpoint_environment() as environment:
            host = CardHost(args.socket, args.card, ctx, environment)
            for sig in (signal.SIGTERM, signal.SIGINT):
                signal.signal(sig, lambda *_: host.stopping.set())
            host.serve()
    finally:
        ctx.close()


if __name__ == '__main__':
    main()
