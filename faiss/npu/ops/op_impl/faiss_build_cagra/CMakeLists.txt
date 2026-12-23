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

add_all_modules_sources(
  OPTYPE
    faiss_cagra_nnd_init
    faiss_cagra_nnd_sample_reverse
    faiss_cagra_nnd_local_join
    faiss_cagra_nnd_update
    faiss_cagra_prune_reverse
    faiss_cagra_merge
  ACLNNTYPE
    aclnn
    aclnn
    aclnn
    aclnn
    aclnn
    aclnn)
