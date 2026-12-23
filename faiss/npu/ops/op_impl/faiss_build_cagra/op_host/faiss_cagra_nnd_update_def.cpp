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
class FaissCagraNndUpdate : public OpDef {
   public:
    explicit FaissCagraNndUpdate(const char* name) : OpDef(name) {
        this->Input("graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("distances")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Input("forward_new")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("sizes")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("candidate_ids")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Input("candidate_distances")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Input("candidate_counts")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Output("next_graph")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->Output("next_distances")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND});
        this->Output("update_count")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND});
        this->AICore().AddConfig("ascend950");
    }
};

OP_ADD(FaissCagraNndUpdate);
} // namespace ops
