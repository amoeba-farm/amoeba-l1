#!/usr/bin/env python3
"""hop_probe.py [BYTES] [COUNT] [HOST]: one-way UDP time between two processes, as half the round trip, for a
datagram the size of a v12 vote plus a worm section (default 1,200 bytes). Loopback by default: the path
two processes on one host use (tensor/release/docs/worm.md). Pure
host-side measurement equipment; it touches no chain process."""
import json
import os
import socket
import sys
import time

size = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
count = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
host = sys.argv[3] if len(sys.argv) > 3 else '127.0.0.1'
echo = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
echo.bind((host, 0))
port = echo.getsockname()[1]
pid = os.fork()
if pid == 0:
    while True:
        data, peer = echo.recvfrom(65536)
        if data == b'stop':
            os._exit(0)
        echo.sendto(data, peer)
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.settimeout(1.0)
payload = os.urandom(size)
rtts = []
for i in range(count + 200):
    t = time.perf_counter_ns()
    s.sendto(payload, (host, port))
    s.recvfrom(65536)
    if i >= 200:                      # warm-up excluded
        rtts.append(time.perf_counter_ns() - t)
s.sendto(b'stop', (host, port))
os.waitpid(pid, 0)
rtts.sort()
q = lambda p: rtts[min(len(rtts) - 1, int(p * len(rtts)))] / 2 / 1000
print(json.dumps(dict(hop_probe=dict(bytes=size, count=count, host=host, one_way_us_p50=round(q(0.5), 1),
                                     one_way_us_p99=round(q(0.99), 1), one_way_us_max=round(rtts[-1] / 2000, 1)))))
