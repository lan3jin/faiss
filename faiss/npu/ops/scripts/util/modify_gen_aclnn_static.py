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

# pylint: disable=duplicate-code
import sys
import os
from pathlib import Path
import subprocess
import logging as log


def shell_exec(cmd, shell=False):
    try:
        with subprocess.Popen(cmd, shell) as ps:
            ps.communicate(timeout=180)
    except BaseException as e:
        log.error("shell_exec error: %s", e)
        sys.exit(1)


def search_file(aclnn_cpp):
    op_type = None
    index = 0
    with open(aclnn_cpp, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            index = index + 1
            if "_op_resource.h" in line:
                op_type = line.replace("_op_resource.h\"", "").replace("#include \"", "").strip()
            if "EXTERN_OP_RESOURCE" in line or "namespace op {" in line:
                break
    return (op_type, index)


def modify_gen_aclnn(build_path):
    auto_gen_cpps = Path(os.path.join(build_path, "autogen")).rglob("aclnn*.cpp")
    for aclnn_cpp in auto_gen_cpps:
        (op_type, index) = search_file(aclnn_cpp)
        if op_type:
            shell_exec(
                ["bash", "-c", f"""sed -i 's/{op_type}_op_resource.h/op_resource.h/g' {aclnn_cpp}"""], shell=False
            )
            shell_exec(
                ["bash", "-c", f"""sed -i 's/{op_type}_RESOURCES/AUTO_GEN_OP_RESOURCE({op_type})/g' {aclnn_cpp}"""],
                shell=False,
            )
            shell_exec(["bash", "-c", f"sed -i '{index}i\\EXTERN_OP_RESOURCE({op_type})' {aclnn_cpp}"], shell=False)


if __name__ == '__main__':
    modify_gen_aclnn(sys.argv[1])
