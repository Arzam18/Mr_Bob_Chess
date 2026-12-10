debug = no
debug_gdb = no
debug_zobrist = no
popcount = yes
avx2 = yes
native = yes
EXE ?= ../bob

CXX ?= g++
CXXFLAGS := -Wall -Wextra -std=c++20 -static -pthread -Wl,--whole-archive -lpthread -Wl,--no-whole-archive
OBCXXFLAGS := -Wall -Wextra -std=c++20 -pthread -Wl,--whole-archive -lpthread -Wl,--no-whole-archive

ifeq ($(debug), no)
CXXFLAGS += -DNDEBUG
OBCXXFLAGS += -DNDEBUG
endif

ifeq ($(debug_gdb), yes)
CXXFLAGS += -g
OBCXXFLAGS += -g
endif

ifeq ($(popcount), yes)
CXXFLAGS += -msse3 -mpopcnt -DPOPCOUNT
OBCXXFLAGS += -msse3 -mpopcnt -DPOPCOUNT
endif

ifeq ($(avx2), yes)
CXXFLAGS += -DUSE_AVX2 -mavx2
OBCXXFLAGS += -mavx2
else
CXXFLAGS += -msse2
OBCXXFLAGS += -msse2
endif

ifeq ($(native), yes)
CXXFLAGS += -march=native
OBCXXFLAGS += -march=native
endif

ifeq ($(debug_zobrist), yes)
CXXFLAGS += -DDEBUGHASH
endif

SOURCES := syzygy/fathom/src/tbprobe.c nnue/layers/concatenate.cpp board/syzygy_probe.cpp board/detections.cpp board/debug.cpp board/see.cpp board/fen.cpp board/move.cpp board/bitboard.cpp board/magic_bitboards.cpp defs.cpp board/movegen.cpp board/legality.cpp perft.cpp eval.cpp search.cpp uci.cpp uci_commands.cpp board/movepick.cpp transpositionTable.cpp timeman.cpp thread_search.cpp

.PHONY: engine openbench tuner2 android-arm64 arm64-native

openbench: $(SOURCES)
	$(CXX) -O3 -o $(EXE) $(OBCXXFLAGS) main.cpp $(SOURCES)

engine: $(SOURCES)
	$(CXX) -O3 -o $(EXE) $(CXXFLAGS) main.cpp $(SOURCES)

tuner2: $(SOURCES)
	$(CXX) -O3 -fopenmp -o tuner -DTUNER $(CXXFLAGS) tuner.cpp $(SOURCES)

# Android Bionic baseline ARM64 NEON build. Invoke with ANDROID_CXX pointing
# to NDK's aarch64-linux-android24-clang++ (or the desired API-level driver).
ANDROID_API ?= 24
ANDROID_NDK_HOME ?=
ANDROID_CXX ?= $(ANDROID_NDK_HOME)/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android$(ANDROID_API)-clang++
ANDROID_EXE ?= ../dist/mr-bob-android-arm64-neon
ANDROID_FLAGS := -O3 -Wall -Wextra -std=c++20 -DNDEBUG -DPOPCOUNT -pthread -fPIE -march=armv8-a+simd
ANDROID_LDFLAGS := -pie -static-libstdc++ -Wl,-z,relro,-z,now -Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384

android-arm64: $(SOURCES)
	@test -x "$(ANDROID_CXX)" || { echo "Android compiler not found: $(ANDROID_CXX)" >&2; exit 1; }
	@mkdir -p "$(dir $(ANDROID_EXE))"
	$(ANDROID_CXX) $(ANDROID_FLAGS) -o "$(ANDROID_EXE)" main.cpp $(SOURCES) $(ANDROID_LDFLAGS)
	@echo "Built Android ARM64 NEON executable: $(ANDROID_EXE)"

# Native ARM64 host build, used by CI to execute the NEON differential test.
ARM64_NATIVE_CXX ?= g++
ARM64_NATIVE_EXE ?= ../dist/mr-bob-linux-arm64-neon-test
arm64-native: $(SOURCES)
	@mkdir -p "$(dir $(ARM64_NATIVE_EXE))"
	$(ARM64_NATIVE_CXX) -O3 -Wall -Wextra -std=c++20 -DNDEBUG -DPOPCOUNT -pthread -march=armv8-a+simd -o "$(ARM64_NATIVE_EXE)" main.cpp $(SOURCES)
	@echo "Built native ARM64 NEON test executable: $(ARM64_NATIVE_EXE)"
