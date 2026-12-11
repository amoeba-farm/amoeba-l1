// TC_TERM_NODISK (tensor/release/docs/runtime.md section 3.2): the background vote-file writer.
// The card writes each vote record into a pinned ring slot, fences, publishes `written` and goes on: it has
// already acknowledged, signed and sent the vote. This thread copies the slots, in sequence order, into
// the same preallocated vote file (vote-slots.bin) the synchronous worker (native_vote.c) writes, with the
// same RWF_DSYNC write and readback, and publishes how far it got (`completed`, read only as a lag
// diagnostic). It never writes anything the card reads before deciding. Bytes only: it reads the slot's
// length word and copies the record; it parses nothing.
// The range ring (nodisk_start_ring; tensor/release/docs/runtime.md section 5.2): a term has no record
// count, so the card writes record s into slot (s - 1) % slots and never waits for this thread. The thread copies a
// slot only while it provably still holds its record: the card starts record s + slots only after it published
// s + slots - 1, so a copy is whole when `written`, read again after the copy, is below s + slots - 1 (after the
// card stopped, below s + slots). A record the card lapped is a gap in the vote file (`gaps`, header word 10),
// never a wait; the file is the same ring of `slots` records (record s at slot (s - 1) % slots). Nothing restarts
// from it: the fast key dies with the process.
// A disk that fails (EIO, ENOSPC, a short write, a readback that differs) never stops the validator: the vote file is
// audit material only, so the record is counted (`write_errors`, header word 13; the record in word 14, the errno in
// word 15) and the writer goes on with the next one. That record is missing from the file (as a lapped one is), and
// the term-end audit checks only the records after the last one missing (native_vote.py retained_window). Only a
// protocol fault stops the writer (a sequence out of order, a record of an impossible length, a fixed-layout slot
// already written): those are bugs, not a disk.
// Build: gcc -shared -O2 -fPIC nodisk_vote.c -o libnodisk-vote.so -lpthread
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

struct ring {
  _Alignas(64) _Atomic uint64_t written;
  uint64_t slots;
  uint64_t pad0[6];
  _Alignas(64) _Atomic uint64_t completed;
  _Atomic uint64_t lag_max;
  _Atomic uint64_t gaps;        // the range ring: records the card lapped before this thread copied them
  _Atomic uint64_t last_gap;    // the last such record
  _Atomic uint64_t written_records;  // records written to the file (the rest of `completed` are gaps)
  _Atomic uint64_t write_errors;     // records the disk failed (counted, never fatal: the file is audit material)
  _Atomic uint64_t last_error_record;
  _Atomic uint64_t last_errno;
};
_Static_assert(sizeof(struct ring) == 128, "mapped ring header");
enum { SLOT = 4096 };
struct stamp {uint64_t detected, write_start, read_done, before_release;};
struct writer {
  struct ring *ring;
  struct stamp *trace;
  uint64_t slots;
  int fd;
  int circular;                 // nodisk_start_ring
  _Atomic int error;
  _Atomic int stop;
  pthread_t thread;
  uint64_t done;                // the last record handled (written, or lost to a lap)
  uint64_t written_records;
};
static uint64_t now(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
  return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;
}
static uint64_t index_of(struct writer* w,uint64_t seq) { return w->circular ? (seq-1)%w->slots : seq-1; }
static const uint8_t* slot_of(struct writer* w,uint64_t seq) {
  return (const uint8_t*)(w->ring + 1) + index_of(w,seq)*(uint64_t)SLOT;
}
// The range ring: may slot (seq-1) % slots still hold record seq, `written` being the card's latest?
static int lapped(struct writer* w,uint64_t seq,uint64_t written,int stopped) {
  return written-seq >= w->slots-(stopped ? 0 : 1);
}
static void gap(struct writer* w,uint64_t seq) {
  atomic_fetch_add_explicit(&w->ring->gaps,1,memory_order_relaxed);
  atomic_store_explicit(&w->ring->last_gap,seq,memory_order_relaxed);
  w->done=seq;
  atomic_store_explicit(&w->ring->completed,seq,memory_order_release);
}
// A disk error on record seq: counted, the record left out of the file, the writer goes on.
static void failed(struct writer* w,uint64_t seq,int e) {
  atomic_fetch_add_explicit(&w->ring->write_errors,1,memory_order_relaxed);
  atomic_store_explicit(&w->ring->last_error_record,seq,memory_order_relaxed);
  atomic_store_explicit(&w->ring->last_errno,(uint64_t)e,memory_order_relaxed);
  w->done=seq;
  atomic_store_explicit(&w->ring->completed,seq,memory_order_release);
}
static int consume(struct writer* w,uint64_t seq,int stopped) {
  if (seq!=w->done+1 || (!w->circular && seq>w->slots)) return EPROTO;
  struct stamp* t=&w->trace[index_of(w,seq)];
  const uint8_t* slot=slot_of(w,seq);
  uint8_t payload[SLOT], reread[SLOT];
  uint32_t n;
  if (w->circular) {
    if (lapped(w,seq,atomic_load_explicit(&w->ring->written,memory_order_acquire),stopped)) { gap(w,seq); return 0; }
    memcpy(payload,slot,SLOT);
    atomic_thread_fence(memory_order_acquire);  // the copy's loads before the check's
    if (lapped(w,seq,atomic_load_explicit(&w->ring->written,memory_order_acquire),stopped)) { gap(w,seq); return 0; }
    memcpy(&n,payload,4);
  } else {
    memcpy(&n,slot,4);
    if (n>=32 && n<=SLOT-4) memcpy(payload,slot,n+4);  // the card does not touch a published slot again
  }
  t->detected=now();
  if (n<32 || n>SLOT-4) return EMSGSIZE;
  const off_t at=(off_t)index_of(w,seq)*SLOT;
  uint32_t zero=UINT32_MAX;
  ssize_t nread;
  do { nread=pread(w->fd,&zero,4,at); } while (nread<0 && errno==EINTR);
  if (nread!=4) { failed(w,seq,nread<0 ? errno : EIO); return 0; }
  if (zero && !(w->circular && seq>w->slots)) return EEXIST;  // write-once slots (the ring: until its first lap)
  struct iovec vec={payload,n+4};
  t->write_start=now();
  ssize_t wrote;
  do { wrote=pwritev2(w->fd,&vec,1,at,RWF_DSYNC); } while (wrote<0 && errno==EINTR);
  if (wrote!=(ssize_t)(n+4)) { failed(w,seq,wrote<0 ? errno : EIO); return 0; }
  do { nread=pread(w->fd,reread,n+4,at); } while (nread<0 && errno==EINTR);
  if (nread!=(ssize_t)(n+4)) { failed(w,seq,nread<0 ? errno : EIO); return 0; }
  t->read_done=now();
  if (memcmp(reread,payload,n+4)) { failed(w,seq,EBADMSG); return 0; }
  w->done=seq;
  ++w->written_records;
  atomic_store_explicit(&w->ring->written_records,w->written_records,memory_order_relaxed);
  t->before_release=now();
  atomic_store_explicit(&w->ring->completed,seq,memory_order_release);
  return 0;
}
// Host idle (udp_bridge/idle.inc): the writer naps 25 us between looks while records arrived
// within TC_HOST_IDLE_VOTE_SPIN_US (default 10 ms; else TC_HOST_IDLE_SPIN_US), then its naps double up to
// TC_HOST_IDLE_VOTE_MAX_US (default 1 ms; else TC_HOST_IDLE_MAX_US). Nothing waits on this file (no disk on the
// path): a quiet validator's writer then costs about a thousand wake-ups a second instead of forty thousand.
// TC_HOST_IDLE=0 or TC_HOST_IDLE_VOTE=0: the 25 us naps always, as before.
static uint64_t idle_setting(const char* own, const char* all, uint64_t fallback) {
  const char* v=getenv(own);
  if (!v || !*v) v=getenv(all);
  return v && *v ? strtoull(v,NULL,10) : fallback;
}
static void* run(void* ptr) {
  struct writer* w=ptr;
  pthread_setname_np(pthread_self(),"vote-writer");
  const uint64_t park_ns=25000;
  const int idle_on=idle_setting("TC_HOST_IDLE_VOTE","TC_HOST_IDLE",1)!=0;
  const uint64_t spin_ns=idle_setting("TC_HOST_IDLE_VOTE_SPIN_US","TC_HOST_IDLE_SPIN_US",10000)*1000;
  uint64_t max_ns=idle_setting("TC_HOST_IDLE_VOTE_MAX_US","TC_HOST_IDLE_MAX_US",1000)*1000;
  if (max_ns<park_ns) max_ns=park_ns;
  uint64_t last_record=now(), nap=park_ns;
  for (;;) {
    const int stopping=atomic_load_explicit(&w->stop,memory_order_acquire);
    const uint64_t written=atomic_load_explicit(&w->ring->written,memory_order_acquire);
    if (written==w->done) {
      if (stopping) break;
      if (idle_on && now()-last_record>=spin_ns) { if (nap<max_ns) nap=nap*2<max_ns?nap*2:max_ns; }
      else nap=park_ns;
      const struct timespec park={0,(long)nap};
      nanosleep(&park,NULL);
      continue;
    }
    last_record=now();
    nap=park_ns;
    const uint64_t behind=written-w->done;
    if (behind>atomic_load_explicit(&w->ring->lag_max,memory_order_relaxed))
      atomic_store_explicit(&w->ring->lag_max,behind,memory_order_relaxed);
    const int e=consume(w,w->done+1,stopping);
    if (e) { atomic_store_explicit(&w->error,e,memory_order_release); break; }
  }
  return NULL;
}
// fd: the preallocated vote file (vote-slots.bin). ring: the mapped ring (header + slots). trace: 4 words
// per slot. Returns the writer, or NULL.
static void* start(int fd,void* ring,void* trace,uint64_t slots,int is_ring) {
  if (!slots || (is_ring && slots<2)) return NULL;
  struct writer* w=calloc(1,sizeof(*w));
  if (!w) return NULL;
  w->fd=dup(fd); w->ring=ring; w->trace=trace; w->slots=slots; w->circular=is_ring;
  if (w->fd<0 || pthread_create(&w->thread,NULL,run,w)) {
    if (w->fd>=0) close(w->fd);
    free(w); return NULL;
  }
  return w;
}
void* nodisk_start(int fd,void* ring,void* trace,uint64_t slots) { return start(fd,ring,trace,slots,0); }
// The range ring: `slots` records used as a ring in both the mapped ring and the file (trace row (s - 1) % slots).
void* nodisk_start_ring(int fd,void* ring,void* trace,uint64_t slots) { return start(fd,ring,trace,slots,1); }
// Stops after every published slot is written (the drain is part of stopping, after the run's clock).
int nodisk_stop(void* ptr,uint64_t* done) {
  struct writer* w=ptr;
  atomic_store_explicit(&w->stop,1,memory_order_release);
  pthread_join(w->thread,NULL);
  int e=atomic_load_explicit(&w->error,memory_order_acquire);
  *done=w->done; close(w->fd); free(w); return e;
}
int nodisk_error(void* ptr) {
  struct writer* w=ptr;
  return atomic_load_explicit(&w->error,memory_order_acquire);
}
