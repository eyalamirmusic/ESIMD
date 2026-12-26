// AVX-512 backend entry points, for the math and half-float functions only. This is the ONLY
// translation unit compiled with the AVX-512 flags (-mavx512f/bw/dq/vl /
// /arch:AVX512, applied per-source by CMake), under the same rules as
// Tu/Avx2.cpp: single-arch x86-64 only, arch-guarded, and reached only through a
// function pointer after cpu::hasAvx512() returns true.

#if defined(__x86_64__) || defined(_M_X64)

#include "../Backend/Avx512.h"
#include "../Backends.h"
#include "../Kernels/HalfFloat.h"
#include "../Kernels/Math.h"

namespace esimd::backends
{

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void exp_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void exp2_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Exp2, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void log_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void log2_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log2, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void log10_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Log10, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void pow_avx512(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Pow, backend::Avx512>(a, b, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void sin_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Sin, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void cos_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Cos, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void tan_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tan, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void atan_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Atan, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void atan2_avx512(const float* a, const float* b, float* out, int count)
{
    kernels::mapPairsImpl<kernels::Atan2, backend::Avx512>(a, b, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void tanh_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::Tanh, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void fastSin_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastSin, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void fastCos_avx512(const float* a, float* out, int count)
{
    kernels::mapImpl<kernels::FastCos, backend::Avx512>(a, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void widenHalves_avx512(const std::uint16_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Avx512>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void widenHalves_avx512(const std::uint32_t* in, float* out, int count)
{
    kernels::widenHalvesImpl<backend::Avx512>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void narrowToHalves_avx512(const float* in, std::uint16_t* out, int count)
{
    kernels::narrowToHalvesImpl<backend::Avx512>(in, out, count);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx512f,avx512bw,avx512dq,avx512vl")))
#endif
void roundToHalves_avx512(const float* in, float* out, int count)
{
    kernels::roundToHalvesImpl<backend::Avx512>(in, out, count);
}

} // namespace esimd::backends

#endif
