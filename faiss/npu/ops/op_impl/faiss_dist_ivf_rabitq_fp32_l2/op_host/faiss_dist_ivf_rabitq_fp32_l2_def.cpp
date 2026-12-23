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
class FaissDistIvfRabitqFp32L2 : public OpDef {
   public:
    explicit FaissDistIvfRabitqFp32L2(const char* name) : OpDef(name) {
        this->Input("queryl2")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("querylut")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("centroidslut")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("queryid") // 需要计算的查询的id
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("centroidsid") // 需要计算的质心的id
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("centroidsl2") // 需要计算的质心到查询的l2距离
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("base") // codes地址
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT8})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("offset") // 偏移地址
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("actual_size") // 计算大小
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT32})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("indexl2")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("indexl1")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("indexl2offset")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("indexl1offset")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("ids")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("filter_attrs")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("result")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("min_result")
                .ParamType(REQUIRED)
                .DataType({ge::DT_FLOAT})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("flag")
                .ParamType(REQUIRED)
                .DataType({ge::DT_UINT16})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("topk_ids")
                .ParamType(REQUIRED)
                .DataType({ge::DT_INT64})
                .Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("metric_type").AttrType(REQUIRED).Int();
        this->Attr("topk").AttrType(REQUIRED).Int();

        this->AICore()
                .AddConfig("ascend910b")
                .AddConfig("ascend910_93")
                .AddConfig("ascend950");
    }
};

OP_ADD(FaissDistIvfRabitqFp32L2);
} // namespace ops
