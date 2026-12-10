
<img src="logo.png" width="480">


# Mr Bob - Chess Engine
A Chess engine made using C++.

**Engine:**

Universal Chess Interface (UCI)
You can call the makefile in the src folder to create the binary.
You can then use the binary in any UCI GUI to use it.

**Acknowledgements:**

This engine wouldn't be where it is now without [Chess Programming Wiki](https://www.chessprogramming.org/Main_Page), where I have spent many hours
looking at the documentation. I have also looked at various programming topics from [talkchess forums](http://talkchess.com/forum3/viewforum.php?f=7)
which has helped tremendously. Special thanks to the [Koivisto team](https://github.com/Luecx/Koivisto) team who are kind enough to give many advice for this engine, and Casey Chou for the logo.
And thanks to many open source engines where I've gained inspiration from, most notably [Ethereal](https://github.com/AndyGrant/Ethereal) and [Stockfish](https://github.com/official-stockfish/Stockfish).




**Techniques Used in Engine:**

More information about Mr Bob can be found on chessprogramming wiki [here](https://www.chessprogramming.org/Mr_Bob).

## Android ARM64 NEON build

An Android/Bionic ARM64 build is available through the repository's GitHub Actions workflow. It targets Android API 24 and ARMv8-A with NEON enabled; it does not enable AVX2 or DotProd. The default NNUE is embedded in the executable using `INCBIN`. If the network is absent from a source archive, `scripts/fetch-network.sh` downloads the exact filename referenced by `src/main.cpp` from the upstream `bobsquared/Mr_Bob_Chess` repository and verifies its expected serialized size before compilation.

The Android build includes NEON implementations for the NNUE dense output layer, ReLU activation, and incremental int16 accumulator updates. Existing x86 AVX2 implementations remain enabled on x86 builds; Android uses the ARM NEON path instead.

The Android search worker uses a 4 MiB pthread stack. Quiescence search is capped at `MAX_PLY` to prevent a long forcing sequence from exceeding the bounded search stack. Desktop thread creation and stack sizing are unchanged.

Build locally from the repository root after installing Android NDK r27c:

```sh
make -C src android-arm64 ANDROID_NDK_HOME=/path/to/android-ndk-r27c
```

The resulting executable is written to `dist/mr-bob-android-arm64-neon`.
