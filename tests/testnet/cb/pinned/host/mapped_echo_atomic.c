#include <stdint.h>

_Static_assert(__atomic_always_lock_free(sizeof(uint64_t), 0), "mapped echoes require lock-free 64-bit atomics");

uint64_t tc_mapped_echo_acquire(const uint64_t *marker) {
    return __atomic_load_n(marker, __ATOMIC_ACQUIRE);
}

void tc_mapped_echo_release(uint64_t *marker, uint64_t phase) {
    __atomic_store_n(marker, phase, __ATOMIC_RELEASE);
}
