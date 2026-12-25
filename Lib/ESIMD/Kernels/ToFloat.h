#pragma once

#include "../Backend/Scalar.h"

namespace esimd::kernels
{

// Internal linkage on purpose; see Kernels/FindByte.h.
namespace
{

// Each lane must be below 2^31.
template <class B>
typename B::F32 toFloat(typename B::U32 lanes)
{
    return B::F32::fromInt(B::I32::fromUnsigned(lanes));
}

} // namespace
} // namespace esimd::kernels
