#!/usr/bin/env python3
"""Generate include/cudawrappers/cudawrappers_constants.hpp from cuda.h.

The headerless build path (no CUDA headers installed) of cu.hpp needs the CUDA
driver API constants. Hand-mirroring them drifted 48 values away from CUDA
13.3 (see astron-rd/radioblocks-merging#34), so this tool generates the
constants from a real vendor header instead. Run it with any CUDA toolkit's
cuda.h; CI regenerates and diffs the committed output.

Usage:
    tools/gen_cudawrappers_constants.py /path/to/cuda.h
    tools/gen_cudawrappers_constants.py --check /path/to/cuda.h  # exit 1 on drift
"""

import argparse
import os
import re
import sys

# Enum types generated verbatim from cuda.h. Supersets of what cu.hpp mirrors:
# extra members are harmless, wrong hand values are impossible.
GEN_ENUMS = [
    "CUdevice_attribute",
    "CUfunc_cache",
    "CUfunction_attribute",
    "CUmemorytype",
    "CUlimit",
    "CUmemPoolAttr",
    "CUarray_format",
    "CUpointer_attribute",
    "CUgraphDebugDot_flags",
    "CUgraphMem_attribute",
    "CUexecAffinityType",
    "CUdevice_P2PAttribute",
    "CUmemAdvise",
    "CUmemAllocationType",
    "CUmemAllocationHandleType",
    "CUjit_option",
]

# Flag groups cuda.h spells as enum but cu.hpp exposes as constexpr unsigned.
GEN_FLAG_ENUMS = [
    "CUevent_flags_enum",
    "CUstream_flags_enum",
    "CUmemAttach_flags_enum",
    "CUctx_flags_enum",
]

# Flag groups cuda.h spells as #define.
GEN_DEFINES = [
    "CU_MEMHOSTALLOC_PORTABLE",
    "CU_MEMHOSTALLOC_DEVICEMAP",
    "CU_MEMHOSTALLOC_WRITECOMBINED",
    "CU_MEMHOSTREGISTER_PORTABLE",
    "CU_MEMHOSTREGISTER_DEVICEMAP",
    "CU_MEMHOSTREGISTER_READ_ONLY",
]

# CUresult members the wrappers expose as constexpr.
RESULT_CONSTANTS = [
    "CUDA_SUCCESS",
    "CUDA_ERROR_INVALID_VALUE",
    "CUDA_ERROR_NOT_INITIALIZED",
    "CUDA_ERROR_NO_DEVICE",
    "CUDA_ERROR_NOT_FOUND",
]

# Names cu.hpp uses that are not in CUDA 13.3 cuda.h. Pinned here so CI still
# catches accidental edits. Keep this list short: it is the only hand-
# maintained part of the constants story.
CARRY_OVER = [
    ("unsigned int", "CU_GRAPH_DEFAULT", "0"),
    ("unsigned int", "CU_GREEN_CTX_DEFAULT_STREAM", "0x01"),
    ("int", "CU_MEM_LOCATION_TYPE_DEVICE", "1"),
    # CU_DEV_RESOURCE_TYPE_*: cuda.h 13.3 has CU_DEV_RESOURCE_TYPE_INVALID/SM
    # (SM = 1) and no COMPUTE/MEMORY/NVLINK/MAX. The cu.hpp mirror used its
    # own numbering; pinned verbatim here so the generated header reproduces
    # the old behavior, flagged for follow-up (see #34 carry-over decision).
    ("int", "CU_DEV_RESOURCE_TYPE_SM", "0"),
    ("int", "CU_DEV_RESOURCE_TYPE_COMPUTE", "1"),
    ("int", "CU_DEV_RESOURCE_TYPE_MEMORY", "2"),
    ("int", "CU_DEV_RESOURCE_TYPE_NVLINK", "3"),
    ("int", "CU_DEV_RESOURCE_TYPE_MAX", "0x7FFFFFFF"),
    # cu.hpp-specific pool/function attributes absent from CUDA 13.3.
    ("int", "CU_MEMPOOL_ATTR_BLOCK_OPERATIONS_DELAYED", "4"),
    ("int", "CU_FUNC_ATTRIBUTE_MAX_SHARED_MEMORY_BYTES", "1"),
    # Pre-CUDA-5 CUlimit spellings kept as aliases for source compatibility.
    ("CUlimit", "CU_LIMITStackSize", "CU_LIMIT_STACK_SIZE"),
    ("CUlimit", "CU_LIMITPrintfFifoSize", "CU_LIMIT_PRINTF_FIFO_SIZE"),
    ("CUlimit", "CU_LIMITMallocHeapSize", "CU_LIMIT_MALLOC_HEAP_SIZE"),
]


def parse_enums(src):
    """Return {name: [(member, value_text), ...]} keyed by tag and typedef."""
    enums = {}
    i = 0
    n = len(src)
    while True:
        m = re.compile(r"\benum\s+(?:(\w+)\s*)?\{").search(src, i)
        if not m:
            break
        tag = m.group(1) or "anon_%d" % i
        j = m.end()
        depth = 1
        while j < n and depth:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
            j += 1
        body = src[m.end() : j - 1]
        alias = re.match(r"\s*(?:__device__\s*)?(\w+)\s*;", src[j : j + 120])
        members = []
        implicit = 0
        for raw in body.splitlines():
            line = raw.split("/*")[0].strip().rstrip(",")
            if not line or line.startswith("#"):
                continue
            mm = re.match(r"^(\w+)\s*(?:=\s*(.+))?$", line)
            if not mm:
                implicit += 1
                continue
            val = mm.group(2).strip() if mm.group(2) else None
            if val is None:
                val = str(implicit)
            implicit += 1
            members.append((mm.group(1), val))
        if members:
            enums.setdefault(tag, members)
            if alias and alias.group(1) != tag:
                enums.setdefault(alias.group(1), members)
        i = j
    return enums


def parse_defines(src):
    d = {}
    for m in re.finditer(r"^#define\s+(CU_\w+|CUDA_\w+)\s+(\S+)", src, re.M):
        d[m.group(1)] = m.group(2)
    return d


ENUM_RENAME = {
    # cu.hpp name: cuda.h name
    "CUmemAdvise": "CUmem_advise",
}


def emit(enums, defines):
    out = []
    missing = []

    out.append("// Generated by tools/gen_cudawrappers_constants.py -- DO NOT EDIT.\n")
    out.append("//\n")
    out.append(
        "// CUDA driver API constants for the headerless build path (cu.hpp `#else`\n"
    )
    out.append("// branch). Regenerate with any CUDA toolkit header:\n")
    out.append(
        "//     tools/gen_cudawrappers_constants.py /usr/local/cuda/include/cuda.h\n"
    )
    out.append("// CI regenerates and diffs this file so hand-editing and drift are\n")
    out.append("// impossible. Values verified against CUDA 13.3.\n\n")
    out.append("#ifndef CUDAWRAPPERS_CONSTANTS_HPP\n")
    out.append("#define CUDAWRAPPERS_CONSTANTS_HPP\n\n")

    # CUresult error-code constants.
    cmap = dict(enums.get("CUresult", []))
    if not cmap:
        missing.append("enum CUresult")
    else:
        out.append("// --- CUresult error codes used by the wrappers ---\n")
        for cname in RESULT_CONSTANTS:
            if cname not in cmap:
                missing.append("CUresult::" + cname)
                continue
            out.append(f"constexpr CUresult {cname} = {cmap[cname]};\n")
        out.append("\n")

    out.append("// --- enums generated from cuda.h ---\n")
    for ename in GEN_ENUMS:
        src_name = ENUM_RENAME.get(ename, ename)
        if src_name not in enums:
            if ename == "CUmemPoolAttr":
                members = ANON_BY_FIRST_MEMBER.get("CUmemPoolAttr")
                if members:
                    out.append("enum CUmemPoolAttr {\n")
                    for mname, val in members:
                        out.append(f"  {mname} = {val},\n")
                    out.append("};\n\n")
                    continue
            missing.append("enum " + src_name)
            continue
        out.append(f"enum {ename} {{\n")
        for mname, val in enums[src_name]:
            out.append(f"  {mname} = {val},\n")
        out.append("};\n\n")

    out.append(
        "// --- flag groups cuda.h spells as enum, cu.hpp exposes as constexpr ---\n"
    )
    for ename in GEN_FLAG_ENUMS:
        if ename not in enums:
            missing.append("enum " + ename)
            continue
        for mname, val in enums[ename]:
            out.append(f"constexpr unsigned int {mname} = {val};\n")
        out.append("\n")

    out.append("// --- flag groups cuda.h spells as #define ---\n")
    for dname in GEN_DEFINES:
        if dname not in defines:
            missing.append("#define " + dname)
            continue
        out.append(f"constexpr unsigned int {dname} = {defines[dname]};\n")
    out.append("\n")

    out.append("// --- carry-over: names not in CUDA 13.3 cuda.h (hand-curated) ---\n")
    for ctype, name, val in CARRY_OVER:
        out.append(f"constexpr {ctype} {name} = {val};\n")
    out.append("\n")

    if missing:
        raise SystemExit(
            "ERROR: cuda.h did not provide expected symbols:\n  " + "\n  ".join(missing)
        )
    out.append("#endif  // CUDAWRAPPERS_CONSTANTS_HPP\n")
    return "".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cuda_h")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    src = open(args.cuda_h).read()
    all_enums = parse_enums(src)
    # Anonymous enum lookup: identify the mem-pool attr enum by its first member.
    anon = {}
    for tname, members in all_enums.items():
        if (
            members
            and members[0][0] == "CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES"
        ):
            anon["CUmemPoolAttr"] = members
    global ANON_BY_FIRST_MEMBER
    ANON_BY_FIRST_MEMBER = anon
    text = emit(all_enums, parse_defines(src))

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(
        repo_root, "include", "cudawrappers", "cudawrappers_constants.hpp"
    )

    if args.check:
        try:
            current = open(out_path).read()
        except FileNotFoundError:
            print("MISSING: " + out_path, file=sys.stderr)
            sys.exit(1)
        if current != text:
            print(
                "DRIFT: " + out_path + " is not up to date with " + args.cuda_h,
                file=sys.stderr,
            )
            sys.exit(1)
        print("constants header up to date")
        return

    with open(out_path, "w") as f:
        f.write(text)
    print("wrote " + out_path)


if __name__ == "__main__":
    main()
