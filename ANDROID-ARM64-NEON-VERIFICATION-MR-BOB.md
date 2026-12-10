# Mr Bob Android ARM64 NEON — verification notes

## Target configuration

- Android Bionic / `aarch64-linux-android`
- Android NDK r27c `27.2.12479018`, API 24
- ARMv8-A + NEON (`-march=armv8-a+simd`)
- DotProd disabled; the current NNUE inference uses signed int16 accumulator
  weights plus a signed-int8/unsigned-uint8 dense output layer, for which the
  implemented baseline NEON widening arithmetic is appropriate.
- PIE, Android linker `/system/bin/linker64`, 16 KiB PT_LOAD alignment.
- Static NDK C++ runtime selected with `-static-libstdc++`.

## Local checks completed

- `scripts/check-android-stack.py`: passed.
- `scripts/fetch-network.sh`: Bash syntax passed.
- `.github/workflows/android.yml`: parsed successfully; jobs are
  `native-arm64-validation` and `build-android-arm64`.
- All 22 C++ `.cpp` translation units passed host x86-64 `-fsyntax-only`
  compilation with the existing AVX2 configuration.
- The Android-specific `src/uci_commands.cpp` pthread branch passed a separate
  host syntax check with `-D__ANDROID__`.
- An isolated AArch64 Clang NEON intrinsic probe mirroring the implemented
  widening, pair-saturation, narrowing, and reduction operations compiled and
  generated NEON instructions (`SMULL`, `ADDP`, `SQXTN`, `SQXTUN`, `ADDV`).
- Host `-fstack-usage` measurements at `-O2` reported approximately:
  - `Search::pvSearch`: 4,512 bytes per frame.
  - `Search::qsearch`: 1,760 bytes per frame.
  - `Search::pvSearchRoot`: 1,904 bytes per frame.
- The dominant main-search frame estimate over 269 plies is about 1.16 MiB
  (269 x 4,512 bytes), before accounting for call-chain overhead. This is a
  host compiler estimate, not an Android compiler measurement.
- `HistoryData` is about 1.23 MiB and `ThreadData` about 1.24 MiB in the host
  layout measurement; `ThreadData` is stored in a `std::vector`, so these large
  history objects are heap-backed rather than allocated in the search frame.
- Board size was about 36.7 KiB on the host ABI. NNUE inference scratch arrays
  in `NNCPP::evaluate` account for about 4.6 KiB.

## Stack assessment

A 4 MiB Android search-worker stack provides useful headroom over the estimated
1.16 MiB main recursive search-frame budget. The engine's quiescence search
previously lacked its own recursion limit; it now checks `MAX_PLY - 1` before
recursing further and returns a dampened static evaluation at that boundary.
The Android pthread explicitly requests 4 MiB, while desktop thread creation is
unchanged.

This is not a measured Android stack watermark. The Android compiler may
produce different frame sizes, and the 4 MiB choice still requires a deep-search
stress test on the target device.

## Network

The uploaded source archive did not contain the embedded NNUE file. The source
references `../nets/b_bobbrain_20_0.002269.nnue` from `src/main.cpp`. The
workflow fetches that exact upstream path and checks the serialized size
(16,930,048 bytes) before compiling. The network is not bundled in the source
or modified-only archive. A temporary zero-filled fixture used during local
compile investigations was removed and is not packaged.

## Not yet verified

- Full native ARM64 differential-test execution on GitHub's ARM64 runner.
- Complete Android NDK r27c engine build.
- Final Android ELF checks on the produced binary.
- DroidFish UCI startup, NNUE load, and deep-search runtime on device.

The workflow will run the NEON arithmetic tests on a native ARM64 runner, build
the full engine, and verify AArch64 PIE, Bionic interpreter, 16 KiB LOAD
alignment, absence of `libc++_shared.so`/musl dependencies, and actual NEON
instructions before publishing the artifact.
