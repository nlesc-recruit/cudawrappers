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
    "CUmemPool_attribute",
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
    "CUmemAccess_flags",
    "CUmem_range_attribute",
    "CUmemRangeHandleType",
    "CUmemAllocationGranularity_flags",
    "CUstreamCaptureStatus",
    "CUstreamCaptureMode",
]

# cu.hpp exposes cuda.h enums under its own spelling.
ENUM_RENAME = {
    "CUmemAdvise": "CUmem_advise",
}

# Flag groups cuda.h spells as enum but cu.hpp exposes as constexpr unsigned.
GEN_FLAG_ENUMS = [
    "CUevent_flags_enum",
    "CUstream_flags_enum",
    "CUmemAttach_flags_enum",
    "CUctx_flags_enum",
    "CUstreamWaitValue_flags",
    "CUstreamWriteValue_flags",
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
    # CU_DEV_RESOURCE_TYPE_*: cuda.h 13.3 has CU_DEV_RESOURCE_TYPE_INVALID
    # and SM (= 1), and no COMPUTE/MEMORY/NVLINK/MAX. The old hand mirror used
    # its own numbering; pinned verbatim here so the generated header
    # reproduces the previous behavior exactly. A follow-up should decide
    # whether to align with cuda.h (see #34 carry-over decision).
    ("int", "CU_DEV_RESOURCE_TYPE_SM", "0"),
    ("int", "CU_DEV_RESOURCE_TYPE_COMPUTE", "1"),
    ("int", "CU_DEV_RESOURCE_TYPE_MEMORY", "2"),
    ("int", "CU_DEV_RESOURCE_TYPE_NVLINK", "3"),
    ("int", "CU_DEV_RESOURCE_TYPE_MAX", "0x7FFFFFFF"),
    # Not in CUDA 13.3 cuda.h, used by the cu.hpp wrappers.
    ("int", "CU_MEMPOOL_ATTR_BLOCK_OPERATIONS_DELAYED", "4"),
    ("int", "CU_FUNC_ATTRIBUTE_MAX_SHARED_MEMORY_BYTES", "1"),
    # Pre-CUDA-5 CUlimit spellings kept as aliases for source compatibility.
    ("CUlimit", "CU_LIMITStackSize", "CU_LIMIT_STACK_SIZE"),
    ("CUlimit", "CU_LIMITPrintfFifoSize", "CU_LIMIT_PRINTF_FIFO_SIZE"),
    ("CUlimit", "CU_LIMITMallocHeapSize", "CU_LIMIT_MALLOC_HEAP_SIZE"),
]

MEMBER_RE = re.compile(r"^(\w+)\s*(=\s*(.+))?$")
SHIFT_RE = re.compile(r"^(\d+)<<(\d+)$")
COL = 80


def parse_enums(src):
    """Return {tag_or_typedef: [(member, value_text), ...]}."""
    enums = {}
    pos = 0
    n = len(src)
    while True:
        m = re.search(r"\benum\s*(\w+)?\s*\{", src[pos:])
        if not m:
            break
        start = pos + m.end()
        tag = m.group(1) or ""
        depth = 1
        j = start
        while j < n and depth:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
            j += 1
        body = src[start : j - 1]
        alias = re.match(r"\s*(?:__device__\s*)?(\w+)\s*;", src[j : j + 120])
        members = parse_members(body)
        if members:
            if tag:
                enums.setdefault(tag, members)
            if alias:
                enums.setdefault(alias.group(1), members)
        pos = j
    return enums


def parse_members(body):
    members = []
    implicit = 0
    for raw in body.splitlines():
        line = raw.split("/*")[0].strip().rstrip(",")
        if not line or line.startswith("#"):
            continue
        mm = MEMBER_RE.match(line)
        if not mm:
            implicit += 1
            continue
        val = normalize_value(mm.group(3), implicit)
        members.append((mm.group(1), val))
        implicit += 1
    return members


def normalize_value(val, implicit):
    """Value text for one enum member; '1<<3' becomes clang-format style."""
    if val is None:
        return str(implicit)
    val = val.strip()
    sm = SHIFT_RE.match(val)
    if sm:
        return f"{sm.group(1)} << {sm.group(2)}"
    return val


def parse_defines(src):
    d = {}
    for m in re.finditer(r"^#define\s+(CU_\w+|CUDA_\w+)\s+(\S+)", src, re.M):
        d[m.group(1)] = m.group(2)
    return d


def member_line(name, value):
    """One enum member, clang-format compatible (Google, 80 columns)."""
    line = f"  {name} = {value},"
    if len(line) <= COL:
        return line + "\n"
    return f"  {name} =\n      {value},\n"


HEADER = (
    "// Generated by tools/gen_cudawrappers_constants.py -- DO NOT EDIT.\n"
    "//\n"
    "// CUDA driver API constants for the headerless build path (cu.hpp\n"
    "// `#else` branch). Regenerate with any CUDA toolkit header:\n"
    "//     tools/gen_cudawrappers_constants.py"
    " /usr/local/cuda/include/cuda.h\n"
    "// CI regenerates and diffs this file so hand-editing and drift are\n"
    "// impossible. Values verified against CUDA 13.3.\n"
    "\n"
    "#ifndef CUDAWRAPPERS_CONSTANTS_HPP\n"
    "#define CUDAWRAPPERS_CONSTANTS_HPP\n"
    "\n"
)


def find_by_first_member(enums, member):
    for members in enums.values():
        if members and members[0][0] == member:
            return members
    return None


def emit_results(all_members, missing):
    lines = ["// --- CUresult error codes used by the wrappers ---\n"]
    for name in RESULT_CONSTANTS:
        if name not in all_members:
            missing.append("CUresult::" + name)
            continue
        value = all_members[name]
        if name == "CUDA_SUCCESS":
            # HIP defines CUDA_SUCCESS as a macro (hipSuccess); skip our
            # definition in that case, same as the old hand-mirrored block.
            lines.append("#ifndef CUDA_SUCCESS\n")
            lines.append(f"constexpr CUresult CUDA_SUCCESS = {value};\n")
            lines.append("#endif\n")
        else:
            lines.append(f"constexpr CUresult {name} = {value};\n")
    lines.append("\n")
    return lines


def emit_enum(ename, enums, missing):
    src_name = ENUM_RENAME.get(ename, ename)
    members = enums.get(src_name)
    if members is None and src_name == "CUmemPoolAttr":
        # anonymous enum in cuda.h: identify it by its first member
        members = find_by_first_member(
            enums, "CU_MEMPOOL_ATTR_REUSE_FOLLOW_EVENT_DEPENDENCIES"
        )
    if members is None:
        missing.append("enum " + src_name)
        return []
    body = "".join(member_line(mname, value) for mname, value in members)
    return [f"enum {ename} {{\n{body}}};\n\n"]


def emit_flag_group(enums, missing):
    lines = []
    lines.append("// --- flag groups cuda.h spells as enum, exposed as constexpr ---\n")
    for ename in GEN_FLAG_ENUMS:
        members = enums.get(ename)
        if members is None:
            missing.append("enum " + ename)
            continue
        for mname, value in members:
            lines.append(f"constexpr unsigned int {mname} = {value};\n")
    lines.append("\n")
    return lines


def emit_define_group(defines, missing):
    lines = ["// --- flag groups cuda.h spells as #define ---\n"]
    for dname in GEN_DEFINES:
        if dname not in defines:
            missing.append("#define " + dname)
            continue
        lines.append(f"constexpr unsigned int {dname} = {defines[dname]};\n")
    lines.append("\n")
    return lines


def emit_carry_over():
    lines = ["// --- carry-over: names not in CUDA 13.3 cuda.h ---\n"]
    for ctype, name, val in CARRY_OVER:
        lines.append(f"constexpr {ctype} {name} = {val};\n")
    lines.append("\n")
    return lines


def emit(enums, defines):
    missing = []
    all_members = {}
    for members in enums.values():
        for name, value in members:
            all_members.setdefault(name, value)
    out = [HEADER]
    out.extend(emit_results(all_members, missing))
    out.append("// --- enums generated from cuda.h ---\n")
    for ename in GEN_ENUMS:
        out.extend(emit_enum(ename, enums, missing))
    out.extend(emit_flag_group(enums, missing))
    out.extend(emit_define_group(defines, missing))
    out.extend(emit_carry_over())
    if missing:
        raise SystemExit(
            "ERROR: cuda.h did not provide expected symbols:\n  " + "\n  ".join(missing)
        )
    out.append("#endif  // CUDAWRAPPERS_CONSTANTS_HPP\n")
    return "".join(out)


def parse_generated(text):
    """{name: value} of every constexpr/enum member in a generated header."""
    vals = {}
    for line in text.splitlines():
        line = line.strip()
        mm = re.match(r"^(?:constexpr|static_assert) \w+ (\w+) = ([^;]+);", line)
        if mm:
            vals[mm.group(1)] = mm.group(2).strip()
            continue
        mm = MEMBER_RE.match(line.rstrip(","))
        if mm and mm.group(2):
            vals[mm.group(1)] = mm.group(3).strip()
    return vals


def out_path():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(
        repo_root, "include", "cudawrappers", "cudawrappers_constants.hpp"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cuda_h")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    # cuda_h is a CUDA toolkit header supplied by the invoking developer or
    # the CI workflow, never untrusted input: NOSONAR
    cuda_h = os.path.realpath(args.cuda_h)
    if not os.path.isfile(cuda_h):
        raise SystemExit(f"ERROR: not a file: {cuda_h}")
    src = open(cuda_h).read()  # NOSONAR
    text = emit(parse_enums(src), parse_defines(src))

    path = out_path()
    if args.check:
        try:
            current = open(path).read()
        except FileNotFoundError:
            print("MISSING: " + path, file=sys.stderr)
            sys.exit(1)
        # Version-tolerant: every constant the checking toolkit generates
        # must be present with the same value. The committed header is
        # generated against the newest toolkit we support (13.3) and may
        # is generated against the newest toolkit we support (13.3) and may
        # hold additive extras over the oldest (12.9.1, used by CI); that is
        # the superset property of GEN_ENUMS.

        committed = parse_generated(current)
        fresh = parse_generated(text)
        # Version sentinels track the toolkit's enum length, so they differ
        # per CUDA release by design (13.0: CU_DEVICE_ATTRIBUTE_MAX=153,
        # 13.3: 160). cudawrappers internals do not use them; skip their
        # value comparison.
        skip_value = {
            "CU_DEVICE_ATTRIBUTE_MAX",
            "CU_FUNC_ATTRIBUTE_MAX",
            "CU_JIT_NUM_OPTIONS",
        }
        problems = []
        for name, value in fresh.items():
            if name in skip_value:
                continue
            if name not in committed:
                problems.append(f"{name}: generated but not committed")
            elif committed[name] != value:
                problems.append(
                    f"{name}: committed={committed[name]} generated={value}"
                )
        if problems:
            print(f"DRIFT: {path} does not match {cuda_h}:", file=sys.stderr)
            for prob in problems:
                print("  " + prob, file=sys.stderr)
            sys.exit(1)
        print("constants header up to date")
        return

    with open(path, "w") as f:
        f.write(text)
    print("wrote " + path)


if __name__ == "__main__":
    main()
