# Build configurations

The everyday configure, build and test commands are in `CLAUDE.md`. Tests and
the benchmark are on when ESIMD is the top-level project; a consumer gets the
library alone unless it sets `ESIMD_BUILD_TESTS`.

## Other configurations

```bash
# What CI runs on every desktop lane: Debug, the unity build and ccache
# (Windows adds -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded; the two
# Non-Unity lanes pass -DESIMD_UNITY_BUILD=OFF instead)
cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Debug -DESIMD_UNITY_BUILD=ON \
      -DCMAKE_CXX_COMPILER_LAUNCHER=ccache

# A universal build has no AVX2 or AVX-512 file (see docs/claude/CMakeRules.md)
cmake -G Ninja -B build-universal -DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"

# WebAssembly (emsdk activated, emsdk_env.sh sourced): SIMD128 by default,
# -DESIMD_WASM_SIMD=OFF for the scalar build. emcmake sets node from emsdk as
# CMAKE_CROSSCOMPILING_EMULATOR, so ctest runs the suite under it
emcmake cmake -G Ninja -B build-wasm -DCMAKE_BUILD_TYPE=Debug
cmake --build build-wasm
ctest --test-dir build-wasm --output-on-failure
node build-wasm/Tests/ESIMDBench.js
```

## Options

- `ESIMD_UNITY_BUILD` (default `OFF`): compiles the library as a CMake unity
  build. The AVX2 and AVX-512 files are always kept out of the blob
  (`SKIP_UNITY_BUILD_INCLUSION`), since their ISA flags must reach no other file.
  Off by default because a unity build collapses the per-file entries in
  `compile_commands.json` that LSP tooling reads; Claude keeps it off.
- `ESIMD_BUILD_TESTS` (default `OFF`, on when top-level): builds `ESIMDTests`
  and `ESIMDBench`, which fetch NanoTest and ea_data_structures via CPM
  (`CMake/FindNanoTest.cmake`, `CMake/FindEADataStructures.cmake`). The
  library itself fetches nothing and links nothing.
- `ESIMD_WASM_SIMD` (default `ON`, defined only under Emscripten): adds
  `-msimd128` to the library as a PUBLIC compile option and an INTERFACE link
  option (see `docs/claude/CMakeRules.md`). Off, the wasm build is the scalar
  fallback.

## Co-developing with a consumer

A consumer that fetches ESIMD through CPM builds against a local checkout with
`-DCPM_ESIMD_SOURCE=$HOME/Code/ESIMD`. Use `$HOME`, not `~`: CMake does not
expand it and tilde expansion is suppressed inside quotes. A plain configure
fetches `main` from GitHub, so a change must be pushed before a consumer's CI
sees it.
