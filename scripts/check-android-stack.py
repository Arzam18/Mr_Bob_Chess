#!/usr/bin/env python3
"""Source-level stack/large-object audit for Mr Bob's Android build."""
from pathlib import Path
import re
root = Path(__file__).resolve().parents[1]
checks = [
    ("NNUE scratch buffers", root / "src/nnue/nncpp.h", [r"catBuffer\[1536\]", r"l1ReluBuffer\[1536\]", r"l2Buffer\[4\]"]),
    ("Board move history", root / "src/board/bitboard.h", [r"MoveInfo moves\[1024\]"]),
    ("recursive search ply cap", root / "src/defs.h", [r"#define MAX_PLY 269"]),
    ("Android worker stack", root / "src/uci_commands.cpp", [r"pthread_attr_setstacksize\(&attr, androidSearchStackBytes\)", r"4U \* 1024U \* 1024U"]),
]
for label, path, patterns in checks:
    text = path.read_text(encoding="utf-8")
    missing = [pattern for pattern in patterns if not re.search(pattern, text)]
    if missing:
        raise SystemExit(f"FAIL: {label}: declarations/patterns missing: {missing}")
    print(f"PASS: {label}")
search = (root / "src/search.cpp").read_text(encoding="utf-8")
qsearch = search[search.find("int Search::qsearch"):search.find("int Search::pvSearch")]
if "ply >= MAX_PLY - 1" not in qsearch:
    raise SystemExit("FAIL: qsearch is not bounded by MAX_PLY")
print("PASS: qsearch recursion is capped at MAX_PLY")
thread_data = (root / "src/thread_search.h").read_text(encoding="utf-8")
thread_impl = (root / "src/thread_search.cpp").read_text(encoding="utf-8")
if "HistoryData historyData" not in thread_data or "std::vector<ThreadData> threadData" not in thread_impl:
    raise SystemExit("FAIL: ThreadData/history table heap ownership structure changed")
print("PASS: ThreadData/history tables are held in the threadData vector (heap-backed)")
print("NOTE: This is a source-level audit, not a measured stack watermark. Android search pthread reserves 4 MiB.")
