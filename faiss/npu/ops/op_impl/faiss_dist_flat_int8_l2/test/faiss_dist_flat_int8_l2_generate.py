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

# pylint: disable=R0801

import sys

import numpy as np

CODE_NUM = 16384 * 16
DIM = 512
QUERY_NUM = 1
ZREGION_HEIGHT = 16
CORE_NUM = 40


def l2_output_scale(dim):
    scale_tmp = min(dim // 64, max(dim // 128 + 1, 4))
    return 0.01 / scale_tmp


def write_meta(filename):
    items = (
        ("CODE_NUM", CODE_NUM),
        ("dim", DIM),
        ("query_num", QUERY_NUM),
        ("zregion_height", ZREGION_HEIGHT),
        ("core_num", CORE_NUM),
    )
    with open(filename, "w", encoding="utf-8") as meta_file:
        meta_file.writelines(f"{key}={value}\n" for key, value in items)


def main():
    expected_dist = np.full((QUERY_NUM, CODE_NUM), 2.0 * l2_output_scale(DIM), dtype=np.float16)
    expected_dist[:, 0::DIM] = np.float16(0.0)
    expected_dist.tofile("int8_l2_expected_dist.bin")
    write_meta("int8_l2_meta.txt")
    print(f"Generated INT8 L2 reference: CODE_NUM={CODE_NUM}, dim={DIM}, query_num={QUERY_NUM}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
