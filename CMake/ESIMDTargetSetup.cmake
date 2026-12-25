function(esimd_set_warnings target)
    if (MSVC)
        target_compile_options(${target} PRIVATE /W4)
    elseif (CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif ()

    # A 64-bit count assigned into an int is silent under -Wall -Wextra, so the
    # one warning that catches it is on wherever it exists. Clang only: GCC has
    # no equivalent short of -Wconversion, which is a far larger and much
    # noisier set, and MSVC already reports it as C4244 under /W4.
    if (CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND NOT MSVC)
        target_compile_options(${target} PRIVATE -Wshorten-64-to-32)
    endif ()
endfunction()

# Force a target to compile at the platform's maximum *speed* optimization in
# EVERY configuration -- including Debug -- without enabling fast-math: IEEE FP
# semantics and bit-exact results are preserved (no multiply-add contraction).
# Intended for hot numeric / SIMD kernels that are pointless at -O0 / -Od. Debug
# info (-g / /Zi) is left untouched, so the target stays debuggable, just fast.
#
# Under MSVC, removing the Debug-only /RTC1 and /Od, and the /Ob0 and /Ob1 that
# limit inlining outside Release, edits the *directory-scoped* flags (hence
# PARENT_SCOPE), so keep each force-optimized target in its own subdirectory --
# the usual case. The rest of the project keeps the defaults.
# Under MSVC the target is not scanned for C++ modules, so it cannot use them.
#
# A consumer that shares a precompiled header across its targets must leave
# this one out: the flags below are not the ones such an image was created
# under, and MSVC rejects the mismatch outright.
function(esimd_force_optimization target)
    if (MSVC)
        # The cl/clang-cl Debug defaults fight optimization: /RTC1 is a hard
        # error under any /O level (D8016) and /Od warns when overridden by /O2
        # (D9025). Strip both before forcing the level below.
        foreach (lang C CXX)
            string(REGEX REPLACE "/RTC[1csu]+" "" CMAKE_${lang}_FLAGS_DEBUG
                    "${CMAKE_${lang}_FLAGS_DEBUG}")
            string(REGEX REPLACE "/Od" "" CMAKE_${lang}_FLAGS_DEBUG
                    "${CMAKE_${lang}_FLAGS_DEBUG}")
            set(CMAKE_${lang}_FLAGS_DEBUG "${CMAKE_${lang}_FLAGS_DEBUG}"
                    PARENT_SCOPE)

            # CMake's /Ob0 (Debug) and /Ob1 (RelWithDebInfo, MinSizeRel)
            # survive a later /O2 or -O3 and leave the backends' lane operators
            # as calls. They have to be removed, not overridden: a later /Ob2
            # warns on cl (D9025) and does not cancel /Ob0 on clang-cl. Without
            # them the level forced below implies full inlining.
            foreach (config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
                string(REGEX REPLACE "/Ob[01]" "" CMAKE_${lang}_FLAGS_${config}
                        "${CMAKE_${lang}_FLAGS_${config}}")
                set(CMAKE_${lang}_FLAGS_${config}
                        "${CMAKE_${lang}_FLAGS_${config}}" PARENT_SCOPE)
            endforeach ()
        endforeach ()

        # A scanned target gets its own `import std` BMI target (CMake 4.5),
        # built under the target's options, so /O2 below, but under the
        # directory flags and MSVC_RUNTIME_CHECKS of wherever CMake first made
        # the std module, so /RTC1 too: D8016 in Debug. ESIMD imports no
        # modules, so its force-optimized targets skip the scan; a consumer's
        # own targets keep theirs.
        set_target_properties(${target} PROPERTIES CXX_SCAN_FOR_MODULES OFF)

        # clang-cl reports CXX_COMPILER_ID==Clang but parses the MSVC-style
        # driver, so its GCC-style flags must tunnel through /clang: or they are
        # silently dropped -- and a dropped -ffp-contract=off lets clang-cl fuse
        # FMA, breaking bit-exactness. Real cl has no /O3 (tops out at /O2) and
        # never contracts FP by default (/fp:precise).
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            target_compile_options(${target} PRIVATE
                    /clang:-O3 /clang:-ffp-contract=off)
        else ()
            target_compile_options(${target} PRIVATE /O2)
        endif ()
    else ()
        target_compile_options(${target} PRIVATE -O3 -ffp-contract=off)
    endif ()
endfunction()
