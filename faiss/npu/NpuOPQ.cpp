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

#include <faiss/npu/NpuOPQ.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/utils/DeviceUtils.h>

namespace faiss {
namespace npu {

NpuOPQMatrix::NpuOPQMatrix(NpuResourcesProvider* provider, int d, int M, int d2)
        : OPQMatrix(d, M, d2) {
    FAISS_THROW_IF_NOT_MSG(provider != nullptr, "provider must not be null");
    impl = std::make_shared<OPQ>(
            provider->getResources(), d, M, d2 == -1 ? d : d2);
}

NpuOPQMatrix::~NpuOPQMatrix() = default;

void NpuOPQMatrix::train(idx_t n, const float* x) {
    // 与 CPU 对齐: OPQMatrix::M 是公开成员, 允许构造后修改,
    // 训练前同步到 impl (d2 % M == 0 由 impl 校验)。
    DeviceScope scope(device);
    impl->setNumSubQuantizers(M);
    impl->train(
            n, x, niter, niter_pq_0, niter_pq, max_train_points, verbose, A);
    is_trained = true;
    is_orthonormal = true;
}

void NpuOPQMatrix::apply_noalloc(idx_t n, const float* x, float* xt) const {
    FAISS_THROW_IF_NOT_MSG(is_trained, "Transformation not trained yet");
    FAISS_THROW_IF_NOT_FMT(
            A.size() == (size_t)d_out * d_in,
            "Rotation matrix A size %zu != d_out(%d) * d_in(%d)",
            A.size(),
            d_out,
            d_in);
    DeviceScope scope(device);
    impl->apply(n, x, A.data(), xt);
}

} // namespace npu
} // namespace faiss
