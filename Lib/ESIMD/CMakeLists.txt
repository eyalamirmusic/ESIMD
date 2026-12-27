add_library(ESIMD STATIC)
target_include_directories(ESIMD PUBLIC ${CMAKE_CURRENT_LIST_DIR}/..)
target_compile_features(ESIMD PUBLIC cxx_std_20)

target_sources(ESIMD PRIVATE
        Dispatch/Cpu.cpp
        Dispatch/Dispatch.cpp
        Tu/ArrayOps.cpp
        Tu/MirroredCrop.cpp
        Tu/Scalar.cpp
        Tu/Baseline.cpp)

# The AVX2 backend is a separately compiled, runtime-selected translation unit.
# It takes no per-source LTO opt-out: IPO is off for this whole target below.
esimd_target_supports_avx2(ESIMD _esimd_has_avx2)
if (_esimd_has_avx2)
    _esimd_add_avx2_sources(ESIMD "" Tu/Avx2.cpp)
    # PUBLIC so consumers (tests, callers) see a consistent declaration of the
    # AVX2 entry points and the dispatcher references a symbol that exists.
    target_compile_definitions(ESIMD PUBLIC ESIMD_HAS_AVX2=1)

    # The AVX-512 backend (math and half-float functions only) follows every rule above.
    _esimd_add_avx512_sources(ESIMD Tu/Avx512.cpp)
    target_compile_definitions(ESIMD PUBLIC ESIMD_HAS_AVX512=1)
endif ()

# WebAssembly SIMD128 is the baseline ISA of a whole module, not a dispatched
# one: an engine without it rejects any module that holds a single SIMD opcode,
# so there is no per-TU boundary to protect the way there is for AVX2, and no
# runtime fallback to keep clean. The flag is therefore PUBLIC rather than
# per-source: consumers compile at the ISA the module will run on anyway, which
# is what Vector.h (built at the consumer's settings) needs, and Backends.h
# sees the same __wasm_simd128__ in the library and in every includer. It is
# also a link option, since a consumer's LTO compiles at link time.
if (EMSCRIPTEN AND ESIMD_WASM_SIMD)
    target_compile_options(ESIMD PUBLIC -msimd128)
    target_link_options(ESIMD INTERFACE -msimd128)
endif ()

esimd_set_warnings(ESIMD)

# Never IPO/LTO this target, whatever the enclosing project sets. The runtime
# AVX2 dispatch is a deliberately non-inlinable boundary: under LTO the
# optimizer could hoist AVX2 code into a baseline caller (on MSVC /LTCG there is
# no per-function target attribute to prevent it), which would fault on
# pre-AVX2 CPUs. Nothing is lost -- the boundary is non-inlinable by design --
# and this target's native objects still link fine against LTO ones.
set_target_properties(ESIMD PROPERTIES
        INTERPROCEDURAL_OPTIMIZATION FALSE
        INTERPROCEDURAL_OPTIMIZATION_RELEASE FALSE
        INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO FALSE
        INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL FALSE)

# Build the kernels at the platform maximum optimization in EVERY config
# (including Debug): at -O0/-Od the intrinsics spill badly and the whole point of
# this library -- fast hot loops -- is lost. The helper keeps results bit-exact
# with the scalar oracle (no fast-math, no FMA contraction), leaves debug info
# intact, and handles the cl / clang-cl / GCC driver differences.
esimd_force_optimization(ESIMD)
# Private, so that the kernels a consumer compiles through VectorMath.h, at flags of
# its own, keep the guard of Backend/Contraction.h.
target_compile_definitions(ESIMD PRIVATE ESIMD_FP_CONTRACTION_OFF=1)

if (ESIMD_UNITY_BUILD)
    set_target_properties(ESIMD PROPERTIES UNITY_BUILD ON)
endif ()

file(GLOB_RECURSE _esimd_headers "${CMAKE_CURRENT_SOURCE_DIR}/*.h")
target_sources(ESIMD PRIVATE ${_esimd_headers})
set_source_files_properties(${_esimd_headers} PROPERTIES HEADER_FILE_ONLY TRUE)
