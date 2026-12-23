/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * All rights reserved.
 *
 * Licensed under the MIT License (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://opensource.org/license/mit
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "register/op_def_registry.h"

namespace ops {
class FaissCagraMerge : public OpDef {
   public:
    explicit FaissCagraMerge(const char* name) : OpDef(name) {
        this->Input("pruned_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("reverse_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("reverse_counts")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Output("graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(FaissCagraMerge);
} // namespace ops
