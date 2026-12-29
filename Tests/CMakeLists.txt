find_package(NanoTest REQUIRED)
find_package(EADataStructures REQUIRED)

nano_add_executable(ESIMDTests
        SOURCES
        ESIMDTests.cpp
        AtomicsTests.cpp
        Avx2SourceTests.cpp
        ConversionTests.cpp
        GuardedFloats.cpp
        HalfFloatTests.cpp
        IsaTiers.cpp
        KernelExportTests.cpp
        KernelRegistration.cpp
        LaneOperationTests.cpp
        LoopTests.cpp
        MixedWidthTests.cpp
        SampleFormatTests.cpp
        VectorMathTests.cpp
        TARGETS ESIMD ea_data_structures)

find_package(Threads REQUIRED)
target_link_libraries(ESIMDTests PRIVATE Threads::Threads)

esimd_target_kernel_sources(ESIMDTests
        AtomicKernels.cpp
        ExportedKernels.cpp
        LaneOperationKernels.cpp
        LoopKernels.cpp
        MixedWidthKernels.cpp
        RegisteredKernels.cpp
        VectorMathKernels.cpp)

esimd_target_avx2_sources(ESIMDTests Avx2Source.cpp)
esimd_target_supports_avx2(ESIMDTests _esimd_tests_have_avx2)
if (NOT _esimd_tests_have_avx2)
    target_sources(ESIMDTests PRIVATE Avx2SourceFallback.cpp)
endif ()

add_executable(ESIMDBench ESIMDBench.cpp)
target_link_libraries(ESIMDBench PRIVATE ESIMD ea_data_structures)
esimd_target_kernel_sources(ESIMDBench InterpolationKernels.cpp)

# Under Emscripten both run in node, through the CMAKE_CROSSCOMPILING_EMULATOR
# that emcmake sets; the benchmark's frames outgrow the default 16 MB heap.
if (EMSCRIPTEN)
    foreach (_esimd_target ESIMDTests ESIMDBench)
        target_link_options(${_esimd_target} PRIVATE -sALLOW_MEMORY_GROWTH=1)
    endforeach ()
endif ()

# A benchmark is only meaningful optimized, so force it -- but only outside
# Debug: a Debug run is never representative, and skipping the call there keeps
# esimd_force_optimization's directory-scoped /RTC1 strip off ESIMDTests, which
# shares this directory and wants its Debug runtime checks intact. The block keeps
# the helper's edits to the other configurations' flags off ESIMDTests too; the
# Debug ones pass through, since a multi-config generator needs them (D8016).
if (NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    block(PROPAGATE CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
        esimd_force_optimization(ESIMDBench)
    endblock()
endif ()
