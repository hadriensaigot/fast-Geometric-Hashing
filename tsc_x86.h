#ifndef _TSC_X86_H
#define _TSC_X86_H

#if defined(__GNUC__) || defined(__linux__)
    #define VOLATILE __volatile__
    #define ASM __asm__
#else
    #define ASM asm
    #define VOLATILE
#endif

#define myInt64 unsigned long long
#define INT32 unsigned int

typedef union {
    myInt64 int64;
    struct { INT32 lo, hi; } int32;
} tsc_counter;

#define RDTSC(cpu_c) \
    ASM VOLATILE ("rdtsc" : "=a" ((cpu_c).int32.lo), "=d"((cpu_c).int32.hi))

#define CPUID() \
    ASM VOLATILE ("cpuid" : : "a" (0) : "bx", "cx", "dx" )

#define COUNTER_VAL(a) ((a).int64)

inline void init_tsc() { /* no init needed */ }

inline myInt64 start_tsc() {
    tsc_counter start;
    CPUID();
    RDTSC(start);
    return COUNTER_VAL(start);
}

inline myInt64 stop_tsc(myInt64 start) {
    tsc_counter end;
    RDTSC(end);
    CPUID();
    return COUNTER_VAL(end) - start;
}

#endif
