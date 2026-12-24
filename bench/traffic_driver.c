/* Calls one kernel from build_kernel.py on random inputs, under Cachegrind.
 *
 * Usage: driver CALLS EVICT_BYTES RANK A_SIZES... B_SIZES... [C_SIZES...]
 * With CALLS=0 everything but the kernel runs; the difference between the two
 * runs is the kernel's own cache traffic. The caches are emptied before the call. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_RANK 3
typedef struct {
    float *allocated, *aligned;
    int64_t offset, dims[2 * MAX_RANK]; /* sizes, then strides */
} memref;

#ifndef KERNEL
#error "compile with -DKERNEL=_mlir_ciface_<name>"
#endif
extern void KERNEL(memref *result, memref *a, memref *b, memref *c);

int main(int argc, char **argv) {
    int calls = atoi(argv[1]);
    size_t evict = strtoull(argv[2], NULL, 10);
    int rank = atoi(argv[3]);
    int inputs = (argc - 4) / rank;
    memref in[3] = {0}, out = {0};
    uint32_t x = 1;
    for (int i = 0; i < inputs; i++) {
        size_t n = 1;
        for (int d = 0; d < rank; d++)
            n *= (size_t)(in[i].dims[d] = atoll(argv[4 + i * rank + d]));
        int64_t stride = 1;
        for (int d = rank - 1; d >= 0; d--) {
            in[i].dims[rank + d] = stride;
            stride *= in[i].dims[d];
        }
        in[i].allocated = in[i].aligned = aligned_alloc(4096, (n * 4 + 4095) & ~(size_t)4095);
        for (size_t j = 0; j < n; j++) {
            x = x * 1664525u + 1013904223u;
            in[i].aligned[j] = (float)(x >> 8) / (1 << 24) - 0.5f;
        }
    }
    volatile char *other = malloc(evict);
    memset((void *)other, 1, evict);
    for (size_t j = 0; j < evict; j += 64)
        (void)other[j];
    for (int i = 0; i < calls; i++)
        KERNEL(&out, &in[0], &in[1], &in[2]);
    if (calls)
        printf("%f\n", out.aligned[out.offset]);
    return 0;
}
