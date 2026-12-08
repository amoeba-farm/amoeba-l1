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

struct box {
  _Alignas(64) _Atomic uint64_t offered;
  uint32_t length;
  _Alignas(64) _Atomic uint64_t completed;
  uint8_t footer[32];
  _Alignas(64) uint8_t bytes[4084];
};
_Static_assert(__builtin_offsetof(struct box,bytes)==128 && sizeof(struct box)==4224,"mapped layout");
struct stamp {uint64_t detected, write_start, read_done, before_release;};
struct worker {
  struct box *box;
  struct stamp *trace;
  uint32_t slots, fault_seq;
  int ring;          /* 1 wraps trace and file; 2 wraps only the trace */
  int fd;
  _Atomic int error;
  _Atomic int stop;
  pthread_t thread;
  uint64_t durable;
};
static uint64_t now(void) {
  struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t);
  return (uint64_t)t.tv_sec*1000000000ull+t.tv_nsec;
}
static int consume(struct worker* w,uint64_t seq) {
  if (seq!=w->durable+1 || (!w->ring && seq>w->slots)) return EPROTO;
  const uint64_t slot=w->ring ? (seq-1)%w->slots : seq-1;
  struct stamp* t=&w->trace[slot];
  t->detected=now();
  const uint32_t n=w->box->length;
  if (n<32 || n>sizeof(w->box->bytes)) return EMSGSIZE;
  const uint64_t file_slot=w->ring==2 ? seq-1 : slot;
  if (file_slot>(uint64_t)INT64_MAX/4096) return EFBIG;
  const off_t at=(off_t)file_slot*4096;
  // x86_64 rental fixed vote-slot framing uses a little-endian uint32 length.
  uint8_t payload[4096], reread[4096];
  uint32_t zero=UINT32_MAX;
  memcpy(payload,&n,4); memcpy(payload+4,w->box->bytes,n);
  ssize_t nread;
  do { nread=pread(w->fd,&zero,4,at); } while (nread<0 && errno==EINTR);
  if (!nread && w->ring==2 && seq>w->slots) zero=0;
  else if (nread!=4) return nread<0 ? errno : EIO;
  /* The range ring reuses a slot only after its record's range retired (tensor/release/docs/runtime.md 5.2). */
  if (zero && !(w->ring==1 && seq>w->slots)) return EEXIST;
  struct iovec vec={payload,n+4};
  t->write_start=now();
  ssize_t wrote;
  do { wrote=pwritev2(w->fd,&vec,1,at,RWF_DSYNC); } while (wrote<0 && errno==EINTR);
  if (wrote!=(ssize_t)(n+4)) return wrote<0 ? errno : EIO;
  do { nread=pread(w->fd,reread,n+4,at); } while (nread<0 && errno==EINTR);
  if (nread!=(ssize_t)(n+4)) return nread<0 ? errno : EIO;
  t->read_done=now();

  if (memcmp(reread,payload,n+4)) return EBADMSG;
  memcpy(w->box->footer,reread+4+n-32,32);
  w->durable=seq;
  t->before_release=now();
  atomic_store_explicit(&w->box->completed,seq,memory_order_release);
  return 0;
}
static void* run(void* ptr) {
  struct worker* w=ptr;
  const struct timespec park={0,25000};
  while (!atomic_load_explicit(&w->stop,memory_order_acquire)) {
    uint64_t seq=atomic_load_explicit(&w->box->offered,memory_order_acquire);
    if (seq==w->durable) {nanosleep(&park,NULL);continue;}
    w->error=consume(w,seq);
    if (w->error) break;
  }
  return NULL;
}
static void* start(int fd,void* box,void* trace,uint32_t slots,uint32_t fault_seq,int ring) {
  if (fault_seq || (ring && !slots)) return NULL;
  struct worker* w=calloc(1,sizeof(*w));
  if (!w) return NULL;
  w->fd=dup(fd); w->box=box;w->trace=trace;w->slots=slots;w->fault_seq=fault_seq;w->ring=ring;
  if (w->fd<0 || pthread_create(&w->thread,NULL,run,w)) {
    if (w->fd>=0) close(w->fd);
    free(w);return NULL;
  }
  return w;
}
void* lane_start(int fd,void* box,void* trace,uint32_t slots,uint32_t fault_seq) {
  return start(fd,box,trace,slots,fault_seq,0);
}
/* The range ring: the same lane over a fixed file of `slots` records used as a ring. */
void* lane_start_ring(int fd,void* box,void* trace,uint32_t slots) {
  return start(fd,box,trace,slots,0,1);
}
void* lane_start_archive(int fd,void* box,void* trace,uint32_t slots) {
  return start(fd,box,trace,slots,0,2);
}
int lane_stop(void *ptr,uint64_t *durable) {
  struct worker* w=ptr;
  atomic_store_explicit(&w->stop,1,memory_order_release);
  pthread_join(w->thread,NULL);
  int e=w->error;*durable=w->durable;close(w->fd);free(w);return e;
}

int lane_error(struct worker* w) {return atomic_load_explicit(&w->error,memory_order_acquire);}
