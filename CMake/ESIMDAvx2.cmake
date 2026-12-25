# Whether a target can carry a source file compiled for AVX2: single-arch x86-64
# only. A per-source -mavx2 cannot be expressed per slice in an Apple universal
# (arm64;x86_64) compile, so a universal target has no AVX2 file and its x86-64
# slice stays on the SSE2 baseline. The target's Apple architecture list (which
# can hold both) is preferred, otherwise the single system processor. Emscripten
# names its processor x86, which the match below already skips; it is excluded by
# name too, since wasm has no AVX2 and no CPUID to select it with.
function(esimd_target_supports_avx2 target result)
    get_target_property(archs ${target} OSX_ARCHITECTURES)
    if (NOT archs)
        set(archs "${CMAKE_SYSTEM_PROCESSOR}")
    endif ()

    set(x86 OFF)
    set(arm OFF)
    foreach (arch IN LISTS archs)
        if (arch MATCHES "^(x86_64|amd64|AMD64|x64)$")
            set(x86 ON)
        elseif (arch MATCHES "^(arm64|arm64e|aarch64)$")
            set(arm ON)
        endif ()
    endforeach ()

    if (x86 AND NOT arm AND NOT EMSCRIPTEN)
        set(${result} ON PARENT_SCOPE)
    else ()
        set(${result} OFF PARENT_SCOPE)
    endif ()
endfunction()

function(_esimd_absolute_paths result)
    set(paths)
    foreach (path IN LISTS ARGN)
        cmake_path(ABSOLUTE_PATH path
                BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
        list(APPEND paths "${path}")
    endforeach ()

    set(${result} "${paths}" PARENT_SCOPE)
endfunction()

# Adds sources compiled with an ISA flag above the target's baseline. The flag
# must reach these files and no other, so they stay out of the unity blobs and
# precompiled headers built at the target's baseline.
#
# Source properties are visible only in the directory that sets them, hence
# TARGET_DIRECTORY, and absolute paths so that both commands name the same file
# when the target was created in another directory.
function(_esimd_add_isa_sources target options)
    _esimd_absolute_paths(sources ${ARGN})

    target_sources(${target} PRIVATE ${sources})
    set_property(SOURCE ${sources} TARGET_DIRECTORY ${target}
            APPEND PROPERTY COMPILE_OPTIONS ${options})
    set_property(SOURCE ${sources} TARGET_DIRECTORY ${target}
            PROPERTY SKIP_UNITY_BUILD_INCLUSION ON)
    set_property(SOURCE ${sources} TARGET_DIRECTORY ${target}
            PROPERTY SKIP_PRECOMPILE_HEADERS ON)
endfunction()

# Shared by the library's own Tu/Avx2.cpp and esimd_target_avx2_sources.
#
# The flags must only add to the target's own, or a kernel tier could come out
# narrower than the baseline. On clang-cl the last /arch wins, so /arch:AVX2 would
# take AVX-512 away from a target built with it; cl keeps the widest.
function(_esimd_add_avx2_sources target extra_options)
    if (MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(options /arch:AVX2)
    else ()
        set(options -mavx2 -mfma)
    endif ()

    _esimd_add_isa_sources(${target} "${options};${extra_options}" ${ARGN})
endfunction()

# For the library's own Tu/Avx512.cpp only. A target can carry it wherever
# esimd_target_supports_avx2 holds.
function(_esimd_add_avx512_sources target)
    if (MSVC)
        set(options /arch:AVX512)
    else ()
        set(options -mavx512f -mavx512bw -mavx512dq -mavx512vl)
    endif ()

    _esimd_add_isa_sources(${target} "${options}" ${ARGN})
endfunction()

# esimd_target_avx2_sources(<target> <source>...)
#
# Adds sources compiled for AVX2 and FMA to a target, or nothing where
# esimd_target_supports_avx2 says the target cannot carry them.
#
# The target's IPO setting belongs to its owner, so only these files opt out of
# LTO: they become native objects, which no link-time optimizer can inline or
# hoist into a baseline caller. Source options follow the target's, so the
# opt-out wins over an earlier -flto or /GL.
function(esimd_target_avx2_sources target)
    esimd_target_supports_avx2(${target} supported)
    if (NOT supported)
        return()
    endif ()

    if (MSVC AND NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(no_lto /GL-)
    else ()
        set(no_lto -fno-lto)
    endif ()

    _esimd_add_avx2_sources(${target} "${no_lto}" ${ARGN})
endfunction()

# esimd_target_kernel_sources(<target> <source>...)
#
# Compiles each source once per instruction set the target can carry: at the
# target's own settings, and again wherever esimd_target_avx2_sources would add a
# file. <ESIMD/KernelTiers.h> exports each compile and chooses at runtime.
#
# This call never compiles for more than those two: consumers are promised that a
# later tier has to be asked for (docs/claude/CMakeRules.md).
#
# One target cannot compile one file under two sets of flags, so the second
# compile is a generated file that includes the source. Properties set on the
# source itself do not reach it; set them on the target.
#
# The definition is PUBLIC so that a target using these kernels through this one
# chooses from the same tiers. It is not ESIMD_HAS_AVX2, which describes the ESIMD
# target: the architectures of this one may differ.
function(esimd_target_kernel_sources target)
    _esimd_absolute_paths(sources ${ARGN})
    target_sources(${target} PRIVATE ${sources})

    esimd_target_supports_avx2(${target} supported)
    if (NOT supported)
        return()
    endif ()

    get_target_property(binary_dir ${target} BINARY_DIR)
    set(avx2_sources)
    foreach (source IN LISTS sources)
        cmake_path(GET source STEM LAST_ONLY stem)
        cmake_path(GET source EXTENSION LAST_ONLY extension)
        string(SHA256 path_hash "${source}")
        string(SUBSTRING "${path_hash}" 0 8 path_hash)

        set(avx2_source
                "${binary_dir}/esimd_kernels/${target}/${stem}-${path_hash}-avx2${extension}")
        file(CONFIGURE OUTPUT "${avx2_source}" CONTENT
                "#define ESIMD_COMPILING_AVX2_TIER\n#include \"@source@\"\n" @ONLY)
        list(APPEND avx2_sources "${avx2_source}")
    endforeach ()

    esimd_target_avx2_sources(${target} ${avx2_sources})
    target_compile_definitions(${target} PUBLIC ESIMD_HAS_AVX2_KERNELS=1)
endfunction()
