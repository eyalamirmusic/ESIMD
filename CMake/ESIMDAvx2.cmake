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

# Shared by the library's own Tu/Avx2.cpp and esimd_target_avx2_sources. The ISA
# flag must reach these files and no other, so they stay out of the unity blobs
# and precompiled headers built at the target's baseline.
#
# Source properties are visible only in the directory that sets them, hence
# TARGET_DIRECTORY, and absolute paths so that both commands name the same file
# when the target was created in another directory.
function(_esimd_add_avx2_sources target extra_options)
    set(sources)
    foreach (source IN LISTS ARGN)
        cmake_path(ABSOLUTE_PATH source
                BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" NORMALIZE)
        list(APPEND sources "${source}")
    endforeach ()

    if (MSVC)
        set(options /arch:AVX2)
    else ()
        set(options -mavx2 -mfma)
    endif ()

    target_sources(${target} PRIVATE ${sources})
    set_property(SOURCE ${sources} TARGET_DIRECTORY ${target}
            APPEND PROPERTY COMPILE_OPTIONS ${options} ${extra_options})
    set_property(SOURCE ${sources} TARGET_DIRECTORY ${target}
            PROPERTY SKIP_UNITY_BUILD_INCLUSION ON)
    set_property(SOURCE ${sources} TARGET_DIRECTORY ${target}
            PROPERTY SKIP_PRECOMPILE_HEADERS ON)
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
