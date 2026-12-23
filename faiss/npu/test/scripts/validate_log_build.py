#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# Licensed under the MIT License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/license/mit
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import os
import re
import shlex
import sys
from pathlib import Path


VERBOSE_ALLOCATION_STRING = "Allocated %zu bytes (aligned to %zu)"
MASK_PATTERN = re.compile(r"^(?:-D|/D)FAISS_NPU_LOG_MASK(?:=(.*))?$")
OPTIMIZATION_PATTERN = re.compile(r"^(?:-O(?:[0-3sg]|fast|g)?|/O[12x]|/Od)$")


def fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def parse_cache(cache_file: Path) -> dict:
    if not cache_file.is_file():
        raise ValueError(f"{cache_file} not found")

    values = {}
    for line in cache_file.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("//", "#")) or "=" not in line:
            continue
        key, value = line.split("=", 1)
        name = key.split(":", 1)[0]
        values[name] = value
    return values


def command_tokens(entry: dict) -> list:
    if "arguments" in entry:
        return entry["arguments"]
    command = entry.get("command", "")
    return shlex.split(command, posix=os.name != "nt")


def mask_definitions(tokens: list) -> list:
    definitions = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in ("-D", "/D") and index + 1 < len(tokens):
            token = token + tokens[index + 1]
            index += 1
        match = MASK_PATTERN.match(token)
        if match:
            definitions.append(match.group(1))
        index += 1
    return definitions


def is_production_npu_source(source: Path, source_root: Path) -> bool:
    try:
        relative = source.resolve().relative_to(source_root / "faiss" / "npu")
    except ValueError:
        return False
    return source.suffix.lower() == ".cpp" and not {"test", "examples"}.intersection(
        part.lower() for part in relative.parts
    )


def find_libraries(build_dir: Path, requested: list) -> list:
    if requested:
        libraries = [path.resolve() for path in requested]
    else:
        names = {"libfaiss.a", "libfaiss.dylib", "faiss.dll", "faiss.lib"}
        libraries = [
            path.resolve()
            for path in build_dir.rglob("*")
            if path.is_file()
            and (path.name in names or path.name == "libfaiss.so" or path.name.startswith("libfaiss.so."))
        ]
        dll_paths = {path.with_suffix(".dll").resolve() for path in libraries}
        libraries = [path for path in libraries if not (path.suffix.lower() == ".lib" and path in dll_paths)]

    existing = [path for path in libraries if path.is_file()]
    missing = [path for path in libraries if not path.is_file()]
    if missing:
        raise ValueError("library artifact not found: " + ", ".join(map(str, missing)))
    if not existing:
        raise ValueError(f"no faiss static/shared library found under {build_dir}")
    return existing


def is_optimized(tokens: list) -> bool:
    flags = [token for token in tokens if OPTIMIZATION_PATTERN.match(token)]
    if not flags:
        return False
    return flags[-1].lower() not in ("-o0", "/od")


def count_bytes(path: Path, needle: bytes) -> int:
    if not needle:
        raise ValueError("debug probe must not be empty")
    count = 0
    overlap = b""
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            data = overlap + chunk
            offset = 0
            while True:
                position = data.find(needle, offset)
                if position < 0:
                    break
                count += 1
                offset = position + len(needle)
            overlap = data[-(len(needle) - 1) :] if len(needle) > 1 else b""
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate NPU log compile masks and built FAISS libraries.")
    parser.add_argument("build_dir", type=Path)
    parser.add_argument(
        "--library",
        type=Path,
        action="append",
        help="library artifact to inspect; may be supplied more than once",
    )
    parser.add_argument("--debug-string", default=VERBOSE_ALLOCATION_STRING)
    ns = parser.parse_args()

    build_dir = ns.build_dir.resolve()
    try:
        cache = parse_cache(build_dir / "CMakeCache.txt")
        source_root = Path(cache["CMAKE_HOME_DIRECTORY"]).resolve()
        compiled_mask = int(cache["FAISS_NPU_LOG_MASK"])
        if not 0 <= compiled_mask <= 15:
            return fail("CMake cache FAISS_NPU_LOG_MASK must be an integer from 0 to 15")

        source_file = source_root / "faiss" / "npu" / "StandardNpuResources.cpp"
        source_text = source_file.read_text(encoding="utf-8")
        marker_position = source_text.find(ns.debug_string)
        log_position = source_text.rfind("FAISS_NPU_LOG(", 0, marker_position)
        if (
            marker_position < 0
            or log_position < 0
            or "FAISS_NPU_LVL_VERBOSE" not in source_text[log_position:marker_position]
        ):
            return fail(
                f"verbose allocation probe {ns.debug_string!r} is not a current FAISS_NPU_LVL_VERBOSE format string in {source_file}"
            )

        compile_file = build_dir / "compile_commands.json"
        if not compile_file.is_file():
            return fail(f"{compile_file} not found")
        compile_commands = json.loads(compile_file.read_text(encoding="utf-8"))

        npu_entries = []
        for entry in compile_commands:
            directory = Path(entry.get("directory", build_dir))
            source = Path(entry["file"])
            if not source.is_absolute():
                source = directory / source
            if is_production_npu_source(source, source_root):
                npu_entries.append((entry, command_tokens(entry), source.resolve()))
        if not npu_entries:
            return fail("no production faiss/npu C++ compile commands found")

        failures = []
        for entry, tokens, source in npu_entries:
            definitions = mask_definitions(tokens)
            if definitions != [str(compiled_mask)]:
                failures.append(f"{source}: expected one FAISS_NPU_LOG_MASK={compiled_mask}, found {definitions}")

        marker_source = (source_root / "faiss" / "npu" / "StandardNpuResources.cpp").resolve()
        marker_commands = [tokens for _, tokens, source in npu_entries if source == marker_source]
        if not marker_commands:
            failures.append(f"no compile command found for {marker_source}")
            optimized = False
        else:
            optimized = all(is_optimized(tokens) for tokens in marker_commands)

        libraries = find_libraries(build_dir, ns.library or [])
        probe = ns.debug_string.encode("utf-8")
        verbose_enabled = bool(compiled_mask & 8)
        for library in libraries:
            count = count_bytes(library, probe)
            print(f"library={library}")
            print(f"verbose_allocation_string_count={count}")
            if verbose_enabled and count == 0:
                failures.append(f"{library}: VERBOSE is enabled but the allocation probe string is absent")
            elif not verbose_enabled and optimized and count > 0:
                failures.append(
                    f"{library}: VERBOSE is disabled but the allocation probe string is present in an optimized build"
                )

        print(f"faiss_npu_compile_commands={len(npu_entries)}")
        print(f"FAISS_NPU_LOG_MASK={compiled_mask}")
        if not verbose_enabled and not optimized:
            print("verbose_allocation_string_check=skipped (VERBOSE excluded; build is not optimized)")
        if failures:
            for message in failures:
                print("error: " + message, file=sys.stderr)
            return 1
    except (KeyError, OSError, ValueError, json.JSONDecodeError) as error:
        return fail(str(error))

    print("NPU log build validation passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
