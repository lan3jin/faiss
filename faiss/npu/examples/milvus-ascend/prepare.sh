#!/usr/bin/env bash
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

# Prepare fixed Knowhere/Milvus sources and apply the five supplied patches.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "$HERE/common.sh"
load_config "${1:-$HERE/review.env}"
source "$HERE/versions.env"
command -v git >/dev/null || fail '需要 Git。'
mode="${SOURCE_MODE:-download}"
[[ "$mode" = download || "$mode" = preloaded ]] || fail 'SOURCE_MODE 只能是 download 或 preloaded。'
for file in impl/FlatIndex.cpp impl/FlatIndex.h ops/ops_build.sh; do
    [[ -f "$FAISS_NPU_SOURCE_DIR/faiss/npu/$file" ]] || fail "Faiss NPU 源码缺少 ${file}。请使用包含完整示例的 Faiss 源码。"
done

prepare_source() {
    local dst=$1 url=$2 ref=$3 expected=$4
    local actual_root physical_root actual_head
    if [[ ! -e "$dst" && ! -L "$dst" ]]; then
        [[ "$mode" = download ]] || fail "本地预置源码不存在：$dst"
        mkdir -p -- "$(dirname -- "$dst")"
        git clone --branch "$ref" --depth 1 "$url" "$dst"
    fi
    actual_root="$(git -C "$dst" rev-parse --show-toplevel)" || fail "无法读取 Git 根目录：$dst"
    physical_root="$(CDPATH= cd "$dst" && pwd -P)" || exit 1
    [[ "$actual_root" = "$physical_root" ]] || fail "不是独立源码目录：$dst"
    actual_head="$(git -C "$dst" rev-parse HEAD)" || fail "无法读取源码提交：$dst"
    [[ "$actual_head" = "$expected" ]] || fail "源码版本不匹配：$dst"
}

# A repeated run may contain our complete patch set, but must not silently
# accept unrelated user changes. A private Git index checks the expected tree
# without staging, resetting or changing the source tree's own index.
check_source_contents() {
    local dst=$1 expected=$2
    shift 2
    local status extras
    status="$(git -C "$dst" status --porcelain=v1 --untracked-files=all)" || fail "无法读取源码状态：$dst"
    [[ -n "$status" ]] || return 0
    git -C "$dst" diff --cached --quiet || fail "源码有已暂存改动，未应用补丁：$dst"
    local index_dir index_file rc=0
    index_dir="$(mktemp -d)" || exit 1
    index_file="$index_dir/index"
    GIT_INDEX_FILE="$index_file" git -C "$dst" read-tree "$expected" || rc=1
    if (( rc == 0 )); then
        for patch in "$@"; do
            GIT_INDEX_FILE="$index_file" git -C "$dst" apply --cached "$patch" || { rc=1; break; }
        done
    fi
    if (( rc == 0 )); then
        GIT_INDEX_FILE="$index_file" git -C "$dst" diff --quiet || rc=1
        extras="$(GIT_INDEX_FILE="$index_file" git -C "$dst" ls-files --others --exclude-standard)" || rc=1
        [[ -z "$extras" ]] || rc=1
    fi
    rm -f -- "$index_file" "$index_file.lock"
    rmdir -- "$index_dir"
    (( rc == 0 )) || fail "源码包含额外修改或补丁不完整；未覆盖文件，请使用干净源码：$dst"
}

milvus_patches=(
    "$HERE/patches/milvus-2.5.19-ascend-c2-build-index.patch"
    "$HERE/patches/milvus-2.5.19-ascend-c3-service-st.patch"
    "$HERE/patches/milvus-2.5.19-ascend-c4-performance-st.patch"
    "$HERE/patches/milvus-2.5.19-ascend-compaction-st.patch"
)
knowhere_patch="$HERE/patches/knowhere-v2.5.13-ascend.patch"
for patch in "$knowhere_patch" "${milvus_patches[@]}"; do
    [[ -r "$patch" ]] || fail "缺少示例补丁：$(basename "$patch")。请使用包含全部五个补丁的 Faiss 源码。"
done

prepare_source "$KNOWHERE_SOURCE_DIR" "$KNOWHERE_REPO_URL" "$KNOWHERE_REF" "$KNOWHERE_COMMIT"
prepare_source "$MILVUS_SOURCE_DIR" "$MILVUS_REPO_URL" "$MILVUS_REF" "$MILVUS_COMMIT"
check_source_contents "$KNOWHERE_SOURCE_DIR" "$KNOWHERE_COMMIT" "$knowhere_patch"
check_source_contents "$MILVUS_SOURCE_DIR" "$MILVUS_COMMIT" "${milvus_patches[@]}"

apply_one() {
    local dst=$1 patch=$2
    if git -C "$dst" apply --reverse --check "$patch" 2>/dev/null; then
        printf '已应用，保留：%s\n' "$(basename "$patch")"
    else
        git -C "$dst" apply --check "$patch"
        git -C "$dst" apply "$patch"
        printf '已应用：%s\n' "$(basename "$patch")"
    fi
}

apply_one "$KNOWHERE_SOURCE_DIR" "$knowhere_patch"
for patch in "${milvus_patches[@]}"; do
    apply_one "$MILVUS_SOURCE_DIR" "$patch"
done
git -C "$KNOWHERE_SOURCE_DIR" diff --check
git -C "$MILVUS_SOURCE_DIR" diff --check
printf '源码准备完成。下一步执行 build.sh ops。\n'
