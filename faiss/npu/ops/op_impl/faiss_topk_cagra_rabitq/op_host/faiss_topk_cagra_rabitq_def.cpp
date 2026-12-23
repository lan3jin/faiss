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
class FaissTopkCagraRabitq : public OpDef {
   public:
    explicit FaissTopkCagraRabitq(const char* name) : OpDef(name) {
        this->Input("query")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Input("knn_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("visited_hashmap_ptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("ptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Input("precompute_all")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Input("code")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT8})
                .Format({ge::FORMAT_ND});
        this->Input("rotated_qq_ptr_all")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT8})
                .Format({ge::FORMAT_ND});
        this->Output("result_distances_ptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Output("result_indices_ptr")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Attr("top_k").AttrType(REQUIRED).Int();
        this->AICore().AddConfig("ascend950");
    }
};
OP_ADD(FaissTopkCagraRabitq);
} // namespace ops
