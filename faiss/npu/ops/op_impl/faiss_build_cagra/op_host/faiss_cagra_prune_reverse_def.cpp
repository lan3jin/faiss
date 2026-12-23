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
class FaissCagraPruneReverse : public OpDef {
   public:
    explicit FaissCagraPruneReverse(const char* name) : OpDef(name) {
        this->Input("intermediate_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Output("pruned_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Output("reverse_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Output("reverse_counts")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Attr("output_degree").AttrType(REQUIRED).Int();
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(FaissCagraPruneReverse);
} // namespace ops
