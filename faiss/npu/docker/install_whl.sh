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

set -euo pipefail

# Wheel URL resolution (highest priority first):
#   1. test_wheel_url_base below – hard-coded internal daily-test wheel; set it
#      to "" once the release is published to switch to released wheels.
#   2. FAISS_ASCEND_WHEEL_URL    – pipeline-injected wheel URL (release build).
#   3. release_wheel_url_base    – public gitcode release for open-source users.
readonly test_wheel_url_base="https://mindcluster.obs.cn-north-4.myhuaweicloud.com/faiss/daily/version/26.3.0/20261203.7"
readonly release_wheel_url_base="https://gitcode.com/Ascend/faiss/releases/download/v26.3.0"

case "$(uname -m)" in
    x86_64)
        readonly WHEEL_ARCH="x86_64"
        ;;
    aarch64)
        readonly WHEEL_ARCH="aarch64"
        ;;
    *)
        echo "[ERROR] unsupported architecture: $(uname -m)" >&2
        exit 1
        ;;
esac
readonly WHEEL_FILENAME="faiss_ascend-1.13.2-26.3.0-py3-none-linux_${WHEEL_ARCH}.whl"

if [[ -n "${test_wheel_url_base:-}" ]]; then
    readonly wheel_url="${test_wheel_url_base}/${WHEEL_FILENAME}"
elif [[ -n "${FAISS_ASCEND_WHEEL_URL:-}" ]]; then
    readonly wheel_url="${FAISS_ASCEND_WHEEL_URL}"
else
    readonly wheel_url="${release_wheel_url_base}/${WHEEL_FILENAME}"
fi
readonly cann_setenv="/usr/local/Ascend/ascend-toolkit/set_env.sh"

export PIP_INDEX_URL="${PIP_INDEX_URL:-https://repo.huaweicloud.com/repository/pypi/simple}"
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-120}"
export PIP_RETRIES="${PIP_RETRIES:-10}"

if [[ ! "${PIP_DEFAULT_TIMEOUT}" =~ ^[1-9][0-9]*$ ]]; then
    echo "[ERROR] PIP_DEFAULT_TIMEOUT must be a positive integer" >&2
    exit 2
fi
if [[ ! "${PIP_RETRIES}" =~ ^[0-9]+$ ]]; then
    echo "[ERROR] PIP_RETRIES must be a non-negative integer" >&2
    exit 2
fi

if [[ ! -r /etc/os-release ]]; then
    echo "[ERROR] /etc/os-release is missing; unsupported base image" >&2
    exit 1
fi

source /etc/os-release
os_id="${ID,,}"

case "${os_id}" in
    ubuntu)
        export DEBIAN_FRONTEND=noninteractive
        apt-get update
        apt-get install -y --no-install-recommends \
            build-essential \
            ca-certificates \
            gawk \
            libopenblas-dev \
            libopenblas0 \
            python3-dev \
            python3-pip \
            swig
        rm -rf /var/lib/apt/lists/*
        ;;
    openeuler)
        if command -v dnf >/dev/null 2>&1; then
            package_manager="dnf"
            package_manager_install_options=(-y --setopt=install_weak_deps=False)
        elif command -v yum >/dev/null 2>&1; then
            package_manager="yum"
            # Legacy yum does not support or install weak dependencies.
            package_manager_install_options=(-y)
        else
            echo "[ERROR] neither dnf nor yum is available in the openEuler image" >&2
            exit 1
        fi
        "${package_manager}" install "${package_manager_install_options[@]}" \
            ca-certificates \
            gawk \
            gcc \
            gcc-c++ \
            make \
            openblas \
            openblas-devel \
            python3-devel \
            python3-pip \
            swig
        "${package_manager}" clean all
        rm -rf /var/cache/dnf /var/cache/yum
        ;;
    *)
        echo "[ERROR] unsupported operating system ID: ${ID}" >&2
        exit 1
        ;;
esac

python3 -m pip install --upgrade --no-cache-dir "pip==24.2"

python3 -m pip install --no-cache-dir \
    "build==1.2.1" \
    "cmake==3.26.4" \
    "numpy==1.26.4" \
    "packaging==24.1" \
    "setuptools==69.5.1" \
    "wheel==0.43.0"

if [[ ! -r "${cann_setenv}" ]]; then
    echo "[ERROR] CANN environment script not found: ${cann_setenv}" >&2
    exit 1
fi

# CANN set_env.sh may reference unset variables; temporarily disable nounset.
set +u
source "${cann_setenv}"
set -u

if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
    echo "[ERROR] ASCEND_HOME_PATH is empty after sourcing ${cann_setenv}" >&2
    exit 1
fi
if [[ ! -d "${ASCEND_HOME_PATH}/opp" ]]; then
    echo "[ERROR] CANN operator directory not found: ${ASCEND_HOME_PATH}/opp" >&2
    exit 1
fi

# The pinned runtime dependencies (numpy and packaging) are installed above, so
# install the wheel without re-resolving them.
echo "[INFO] installing faiss-ascend wheel from: ${wheel_url}"
python3 -m pip install --no-cache-dir --no-deps "${wheel_url}"

# Load the runtime in fresh interactive root shells, including docker exec -it.
if ! grep -Fqx "source \"${cann_setenv}\"" /root/.bashrc 2>/dev/null; then
    if ! printf '\nsource "%s"\n' "${cann_setenv}" >> /root/.bashrc 2>/dev/null; then
        echo "[WARN] failed to update /root/.bashrc; run: source ${cann_setenv}" >&2
    fi
fi
# SSH login shells do not inherit Docker ENV, so pin the container's python3
# first in PATH in interactive shells to keep docker exec -it and ssh aligned.
python3_bin_dir="$(dirname "$(command -v python3)")"
if ! grep -Fqx "export PATH=\"${python3_bin_dir}:\$PATH\"" /root/.bashrc 2>/dev/null; then
    if ! printf '\nexport PATH="%s:$PATH"\n' "${python3_bin_dir}" >> /root/.bashrc 2>/dev/null; then
        echo "[WARN] failed to update /root/.bashrc; set PATH manually" >&2
    fi
fi
