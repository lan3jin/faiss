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

/*!
 * \file tiling_util.cpp
 * \brief
 */

#include "op_host/tiling_util.h"
#include "platform/platform_ascendc.h"

namespace Ops {
namespace Math {
namespace OpTiling {
static const gert::Shape g_vec_1_shape = {1};

static bool IsRegbaseSocVersion(NpuArch npuArch) {
    const static std::set<NpuArch> regbaseArch = {NpuArch::DAV_3510};

    return regbaseArch.find(npuArch) != regbaseArch.end();
}

bool IsRegbaseSocVersion(const gert::TilingParseContext* context) {
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto arch = ascendcPlatform.GetCurNpuArch();
    return IsRegbaseSocVersion(arch);
}

bool IsRegbaseSocVersion(const gert::TilingContext* context) {
    auto ascendcPlatform =
            platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto arch = ascendcPlatform.GetCurNpuArch();
    return IsRegbaseSocVersion(arch);
}

const gert::Shape& EnsureNotScalar(const gert::Shape& inShape) {
    if (inShape.IsScalar()) {
        return g_vec_1_shape;
    }
    return inShape;
}
} // namespace OpTiling
} // namespace Math
} // namespace Ops
