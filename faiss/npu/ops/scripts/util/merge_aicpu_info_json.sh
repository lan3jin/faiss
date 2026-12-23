#!/bin/bash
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

echo $@
top_dir=$1
output_json=$2
first_json=$3
shift 3

merge_json_tool="${top_dir}/scripts/util/insert_op_info.py"
>$output_json

if [[ -f "$first_json" ]]
then
    cp -f $first_json $output_json
else
    echo "[ERROR] ${first_json} is not a file"
    exit 1
fi

for single_json in "$@"
do
    if [[ -f "${single_json}" ]]
    then
        python3 ${top_dir}/scripts/util/insert_op_info.py ${single_json} ${output_json}
    else
        echo "[ERROR] ${single_json} is not a file"
    fi
done
