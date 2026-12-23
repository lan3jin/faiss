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

#include <faiss/impl/FaissAssert.h>
#include <faiss/npu/impl/CagraConnectivity.h>

#include <algorithm>
#include <numeric>

namespace faiss {
namespace npu {
namespace {
constexpr uint32_t kNodeMask = 0x7fffffffU;

uint32_t findRoot(std::vector<uint32_t>& parents, uint32_t node) {
    uint32_t root = node;
    while (parents[root] != root) {
        root = parents[root];
    }
    while (parents[node] != node) {
        uint32_t parent = parents[node];
        parents[node] = root;
        node = parent;
    }
    return root;
}

bool addBackboneEdge(
        uint32_t lhs,
        uint32_t rhs,
        uint32_t maximumDegree,
        std::vector<std::vector<uint32_t>>& backbone) {
    if (lhs == rhs || backbone[lhs].size() >= maximumDegree ||
        backbone[rhs].size() >= maximumDegree ||
        std::find(backbone[lhs].begin(), backbone[lhs].end(), rhs) !=
                backbone[lhs].end()) {
        return false;
    }
    backbone[lhs].push_back(rhs);
    backbone[rhs].push_back(lhs);
    return true;
}

} // namespace

void guaranteeConnectivity(
        const std::vector<uint32_t>& intermediate,
        uint32_t nodeNum,
        uint32_t intermediateDegree,
        uint32_t outputDegree,
        std::vector<uint32_t>& graph) {
    FAISS_THROW_IF_NOT_MSG(
            intermediateDegree > 0 && outputDegree > 0 &&
                    outputDegree <= intermediateDegree &&
                    intermediateDegree < nodeNum,
            "CAGRA connectivity requires 0 < outputDegree <= intermediateDegree < nodeNum");
    FAISS_THROW_IF_NOT_MSG(
            static_cast<uint64_t>(nodeNum) * intermediateDegree <=
                            intermediate.size() &&
                    static_cast<uint64_t>(nodeNum) * outputDegree <=
                            graph.size(),
            "CAGRA connectivity buffers are too small");
    if (outputDegree < 2) {
        return;
    }
    uint32_t maxBackboneDegree = std::max(2U, outputDegree / 2);
    std::vector<uint32_t> parents(nodeNum);
    std::iota(parents.begin(), parents.end(), 0U);
    std::vector<std::vector<uint32_t>> backbone(nodeNum);
    uint32_t components = nodeNum;
    for (uint32_t rank = 0; rank < intermediateDegree && components > 1;
         ++rank) {
        for (uint32_t row = 0; row < nodeNum; ++row) {
            uint32_t neighbor =
                    intermediate
                            [static_cast<size_t>(row) * intermediateDegree +
                             rank] &
                    kNodeMask;
            if (neighbor >= nodeNum || neighbor == row) {
                continue;
            }
            uint32_t lhsRoot = findRoot(parents, row);
            uint32_t rhsRoot = findRoot(parents, neighbor);
            if (lhsRoot != rhsRoot &&
                addBackboneEdge(row, neighbor, maxBackboneDegree, backbone)) {
                parents[rhsRoot] = lhsRoot;
                --components;
            }
        }
    }
    std::vector<std::vector<uint32_t>> groups(nodeNum);
    for (uint32_t node = 0; node < nodeNum; ++node) {
        groups[findRoot(parents, node)].push_back(node);
    }
    uint32_t mainRoot = 0;
    for (uint32_t root = 1; root < nodeNum; ++root) {
        if (groups[root].size() > groups[mainRoot].size()) {
            mainRoot = root;
        }
    }
    size_t mainCursor = 0;
    for (uint32_t root = 0; root < nodeNum; ++root) {
        if (root == mainRoot || groups[root].empty()) {
            continue;
        }
        uint32_t source = nodeNum;
        for (uint32_t node : groups[root]) {
            if (backbone[node].size() < maxBackboneDegree) {
                source = node;
                break;
            }
        }
        uint32_t target = nodeNum;
        for (size_t i = 0; i < groups[mainRoot].size(); ++i) {
            uint32_t node =
                    groups[mainRoot][mainCursor++ % groups[mainRoot].size()];
            if (backbone[node].size() < maxBackboneDegree) {
                target = node;
                break;
            }
        }
        FAISS_THROW_IF_NOT_MSG(
                source < nodeNum && target < nodeNum &&
                        addBackboneEdge(
                                source, target, maxBackboneDegree, backbone),
                "Unable to add a CAGRA connectivity edge");
        // Each component is a tree with a free endpoint. Include newly joined
        // nodes so later bridges can use their remaining backbone capacity.
        groups[mainRoot].insert(
                groups[mainRoot].end(),
                groups[root].begin(),
                groups[root].end());
    }
    std::vector<uint32_t> merged(outputDegree);
    for (uint32_t row = 0; row < nodeNum; ++row) {
        uint32_t size = 0;
        for (uint32_t node : backbone[row]) {
            merged[size++] = node;
        }
        const size_t offset = static_cast<size_t>(row) * outputDegree;
        auto append = [&](uint32_t begin, uint32_t end, uint32_t target) {
            for (uint32_t rank = begin; rank < end && size < target; ++rank) {
                uint32_t candidate = graph[offset + rank];
                if (candidate < nodeNum && candidate != row &&
                    std::find(
                            merged.begin(), merged.begin() + size, candidate) ==
                            merged.begin() + size) {
                    merged[size++] = candidate;
                }
            }
        };
        uint32_t protectedDegree = outputDegree / 2;
        uint32_t protectedTarget = std::max(protectedDegree, size);
        append(0, protectedDegree, protectedTarget);
        append(protectedDegree, outputDegree, protectedTarget);
        append(protectedDegree, outputDegree, outputDegree);
        append(0, protectedDegree, outputDegree);
        FAISS_THROW_IF_NOT_MSG(
                size == outputDegree,
                "Connectivity merge produced an incomplete CAGRA row");
        std::copy(merged.begin(), merged.end(), graph.begin() + offset);
    }
}

} // namespace npu
} // namespace faiss
