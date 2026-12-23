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

#include <faiss/impl/FaissException.h>
#include <faiss/npu/impl/CagraConnectivity.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

namespace faiss {
namespace npu {
namespace {

std::vector<uint32_t> componentGraph(
        uint32_t count,
        uint32_t componentSize,
        uint32_t degree) {
    std::vector<uint32_t> graph(static_cast<size_t>(count) * degree);
    for (uint32_t row = 0; row < count; ++row) {
        const uint32_t begin = row / componentSize * componentSize;
        for (uint32_t rank = 0; rank < degree; ++rank) {
            graph[static_cast<size_t>(row) * degree + rank] =
                    begin + (row - begin + rank + 1) % componentSize;
        }
    }
    return graph;
}

void expectStronglyConnectedGraph(
        const std::vector<uint32_t>& graph,
        uint32_t count,
        uint32_t degree) {
    ASSERT_EQ(graph.size(), static_cast<size_t>(count) * degree);
    std::vector<std::vector<uint32_t>> forward(count), reverse(count);
    for (uint32_t row = 0; row < count; ++row) {
        std::vector<bool> seen(count, false);
        for (uint32_t rank = 0; rank < degree; ++rank) {
            const uint32_t node =
                    graph[static_cast<size_t>(row) * degree + rank];
            ASSERT_LT(node, count);
            EXPECT_NE(node, row);
            EXPECT_FALSE(seen[node]);
            seen[node] = true;
            forward[row].push_back(node);
            reverse[node].push_back(row);
        }
    }
    // Both directions must be reachable: weak connectivity alone is
    // insufficient.
    for (const auto* edges : {&forward, &reverse}) {
        std::vector<bool> seen(count, false);
        std::vector<uint32_t> pending{0};
        seen[0] = true;
        for (size_t i = 0; i < pending.size(); ++i) {
            for (uint32_t node : (*edges)[pending[i]]) {
                if (!seen[node]) {
                    seen[node] = true;
                    pending.push_back(node);
                }
            }
        }
        EXPECT_EQ(pending.size(), count);
    }
}

TEST(TestCagraConnectivity, JoinsComponentsAndMasksIntermediateFlags) {
    for (uint32_t count : {12U, 24U, 64U}) {
        auto intermediate = componentGraph(count, 4, 3);
        for (auto& node : intermediate) {
            node |= 0x80000000U;
        }
        auto graph = componentGraph(count, 4, 2);
        // Degree-two backbones must keep accepting components via new nodes.
        guaranteeConnectivity(intermediate, count, 3, 2, graph);
        ASSERT_NO_FATAL_FAILURE(expectStronglyConnectedGraph(graph, count, 2));
    }
}

TEST(TestCagraConnectivity, PreservesValidRowsInConnectedGraph) {
    constexpr uint32_t count = 8;
    const auto intermediate = componentGraph(count, count, 5);
    auto graph = componentGraph(count, count, 4);
    guaranteeConnectivity(intermediate, count, 5, 4, graph);
    ASSERT_NO_FATAL_FAILURE(expectStronglyConnectedGraph(graph, count, 4));
}

TEST(TestCagraConnectivity, RejectsIncompleteMerge) {
    constexpr uint32_t count = 8;
    const auto intermediate = componentGraph(count, count, 4);
    std::vector<uint32_t> graph(count * 4, UINT32_MAX);
    EXPECT_THROW(
            guaranteeConnectivity(intermediate, count, 4, 4, graph),
            FaissException);
}

TEST(TestCagraConnectivity, RejectsInvalidShapesBeforeWriting) {
    auto intermediate = componentGraph(8, 8, 4);
    auto graph = componentGraph(8, 8, 2);
    const auto original = graph;
    for (uint32_t degree : {0U, 1U, 8U}) {
        EXPECT_THROW(
                guaranteeConnectivity(intermediate, 8, degree, 2, graph),
                FaissException);
    }
    intermediate.pop_back();
    EXPECT_THROW(
            guaranteeConnectivity(intermediate, 8, 4, 2, graph),
            FaissException);
    EXPECT_EQ(graph, original);
    intermediate.push_back(0);
    graph.pop_back();
    const auto shortGraph = graph;
    EXPECT_THROW(
            guaranteeConnectivity(intermediate, 8, 4, 2, graph),
            FaissException);
    EXPECT_EQ(graph, shortGraph);
}

TEST(TestCagraConnectivity, DegreeOneLeavesOriginalGraphUnchanged) {
    const auto intermediate = componentGraph(4, 4, 2);
    auto graph = componentGraph(4, 4, 1);
    const auto original = graph;
    guaranteeConnectivity(intermediate, 4, 2, 1, graph);
    EXPECT_EQ(graph, original);
}

} // namespace
} // namespace npu
} // namespace faiss

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
