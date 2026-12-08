#include <stdint.h>

void store_release(uint64_t* address, uint64_t value) {
    __atomic_store_n(address, value, __ATOMIC_RELEASE);
}

uint64_t load_acquire(const uint64_t* address) {
    return __atomic_load_n(address, __ATOMIC_ACQUIRE);
}
