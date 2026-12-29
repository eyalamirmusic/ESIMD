#pragma once

namespace esimd::tests
{

// The functions of <ESIMD/VectorMath.h> over arrays. Every count is a multiple of the
// lanes of an F32.
struct VectorMath
{
    using Function = void (*)(const float* a, float* out, int count) noexcept;
    using PairFunction = void (*)(const float* a,
                                  const float* b,
                                  float* out,
                                  int count) noexcept;
    using TripleFunction = void (*)(const float* a,
                                    const float* b,
                                    const float* c,
                                    float* out,
                                    int count) noexcept;

    Function exp;
    Function exp2;
    Function log;
    Function log2;
    Function log10;
    Function tan;
    Function atan;
    Function tanh;
    Function fastSin;
    Function fastCos;
    PairFunction pow;
    PairFunction atan2;
    Function roundHalfAway;
    PairFunction roundProductHalfAway;
    TripleFunction fusedMultiplyAdd;
};

} // namespace esimd::tests
