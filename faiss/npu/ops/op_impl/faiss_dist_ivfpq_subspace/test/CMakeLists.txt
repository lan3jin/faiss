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

cmake_minimum_required(VERSION 3.16)
project(testFaissDistIvfpqSubspace)

get_filename_component(OPS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
include(${OPS_ROOT}/cmake/op_test_common.cmake)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})

add_ascend_test(testFaissDistIvfpqSubspace test_faiss_dist_ivfpq_subspace.cpp)
