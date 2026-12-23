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

#ifndef FAISS_BUILD_CAGRA_KERNEL_TAIL_H
#define FAISS_BUILD_CAGRA_KERNEL_TAIL_H

namespace {
__simt_callee__ __aicore__ inline bool IsSampledNew(
        uint32_t node,
        __gm__ const uint32_t* forwardNew,
        uint32_t sampleSize) {
    for (uint32_t i = 0; i < sampleSize; ++i) {
        if (forwardNew[i] == node) {
            return true;
        }
    }
    return false;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kThreadsPerBlock) inline void NndUpdateSimt(
        __gm__ const uint32_t* graph,
        __gm__ const float* distances,
        __gm__ const uint32_t* forwardNew,
        __gm__ const uint32_t* sizes,
        __gm__ const uint32_t* candidateIds,
        __gm__ const float* candidateDistances,
        __gm__ const uint32_t* candidateCounts,
        __gm__ uint32_t* nextGraph,
        __gm__ float* nextDistances,
        __gm__ uint32_t* updateCount,
        uint32_t nodeNum,
        uint32_t intermediateDegree,
        uint32_t sampleDegree,
        uint32_t candidateDegree,
        uint32_t blockId,
        uint32_t blockNum) {
    // The host must zero updateCount before every launch.
    if (intermediateDegree == 0 ||
        intermediateDegree > kPruneTeamSize * kPruneSlotsPerLane ||
        intermediateDegree >= nodeNum || blockNum == 0) {
        return;
    }
    uint32_t threadId = AscendC::Simt::GetThreadIdx<0>();
    uint32_t stride = blockNum * kThreadsPerBlock;
    for (uint32_t row = blockId * kThreadsPerBlock + threadId; row < nodeNum;
         row += stride) {
        uint64_t graphOffset = static_cast<uint64_t>(row) * intermediateDegree;
        uint64_t sampleOffset = static_cast<uint64_t>(row) * sampleDegree;
        uint32_t sampleSize =
                sizes[static_cast<uint64_t>(row) * kSizeFieldCount +
                      kForwardNewSizeIndex];
        if (sampleSize > sampleDegree) {
            sampleSize = sampleDegree;
        }
        for (uint32_t rank = 0; rank < intermediateDegree; ++rank) {
            uint32_t flaggedNode = graph[graphOffset + rank];
            uint32_t rawNode = RawNode(flaggedNode);
            if (IsNew(flaggedNode) &&
                IsSampledNew(rawNode, forwardNew + sampleOffset, sampleSize)) {
                flaggedNode = rawNode | kOldMask;
            }
            nextGraph[graphOffset + rank] = flaggedNode;
            nextDistances[graphOffset + rank] = distances[graphOffset + rank];
        }

        uint32_t count = candidateCounts[row];
        if (count > candidateDegree) {
            count = candidateDegree;
        }
        uint32_t inserted = 0;
        uint64_t candidateOffset = static_cast<uint64_t>(row) * candidateDegree;
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t node = candidateIds[candidateOffset + i];
            float distance = candidateDistances[candidateOffset + i];
            if (node >= nodeNum || node == row ||
                !Better(distance,
                        node,
                        nextDistances[graphOffset + intermediateDegree - 1],
                        nextGraph[graphOffset + intermediateDegree - 1])) {
                continue;
            }
            uint32_t position = intermediateDegree;
            bool duplicate = false;
            for (uint32_t rank = 0; rank < intermediateDegree; ++rank) {
                uint32_t currentNode = nextGraph[graphOffset + rank];
                if (RawNode(currentNode) == node) {
                    duplicate = true;
                    break;
                }
                if (position == intermediateDegree &&
                    Better(distance,
                           node,
                           nextDistances[graphOffset + rank],
                           currentNode)) {
                    position = rank;
                }
            }
            if (duplicate || position == intermediateDegree) {
                continue;
            }
            for (uint32_t rank = intermediateDegree - 1; rank > position;
                 --rank) {
                nextGraph[graphOffset + rank] =
                        nextGraph[graphOffset + rank - 1];
                nextDistances[graphOffset + rank] =
                        nextDistances[graphOffset + rank - 1];
            }
            nextGraph[graphOffset + position] = node;
            nextDistances[graphOffset + position] = distance;
            ++inserted;
        }
        if (inserted != 0) {
            AscendC::Simt::AtomicAdd(updateCount, inserted);
        }
    }
}

__simt_vf__ __aicore__
LAUNCH_BOUND(kThreadsPerBlock) inline void FaissCagraPruneReverseSimt(
        __gm__ const uint32_t* intermediateGraph,
        __gm__ uint32_t* prunedGraph,
        __gm__ uint32_t* reverseGraph,
        __gm__ uint32_t* reverseCounts,
        uint32_t nodeNum,
        uint32_t intermediateDegree,
        uint32_t outputDegree,
        uint32_t blockId,
        uint32_t blockNum) {
    // The host must zero reverseCounts before this launch.
    if (intermediateDegree == 0 ||
        intermediateDegree > kPruneTeamSize * kPruneSlotsPerLane ||
        intermediateDegree >= nodeNum || outputDegree == 0 ||
        outputDegree > intermediateDegree || blockNum == 0) {
        return;
    }
    uint32_t threadId = AscendC::Simt::GetThreadIdx<0>();
    uint32_t laneId = threadId % kPruneTeamSize;
    uint32_t teamId = threadId / kPruneTeamSize;
    uint32_t stride = blockNum * kPruneTeamsPerBlock;
    // One 32-thread team cooperates on a row. Keeping 16 independent teams in
    // every 512-thread block preserves row-level concurrency on A5 while
    // parallelizing detour scans.
    for (uint32_t row = blockId * kPruneTeamsPerBlock + teamId; row < nodeNum;
         row += stride) {
        uint64_t outputOffset = static_cast<uint64_t>(row) * outputDegree;
        uint64_t intermediateOffset =
                static_cast<uint64_t>(row) * intermediateDegree;
        // A5 CAGRA supports M up to 128. Each lane owns kPruneSlotsPerLane
        // ranks and keeps their candidate/detour values in registers so output
        // selection does not reread them from GM.
        uint32_t laneCandidates[kPruneSlotsPerLane];
        uint32_t laneDetours[kPruneSlotsPerLane];
        for (uint32_t slot = 0; slot < kPruneSlotsPerLane; ++slot) {
            laneCandidates[slot] = kInvalidNode;
            laneDetours[slot] = 0;
            uint32_t rank = laneId + slot * kPruneTeamSize;
            if (rank < intermediateDegree) {
                laneCandidates[slot] =
                        RawNode(intermediateGraph[intermediateOffset + rank]);
                if (laneCandidates[slot] >= nodeNum) {
                    laneDetours[slot] = kInvalidNode;
                }
            }
        }

        // Load every D-neighbor row once with coalesced lanes and reuse it for
        // all later A->B candidates. This reduces expensive GM reads per row
        // from O(M^3) to O(M^2).
        for (uint32_t viaRank = 0; viaRank + 1 < intermediateDegree;
             ++viaRank) {
            uint32_t via =
                    RawNode(intermediateGraph[intermediateOffset + viaRank]);
            if (via >= nodeNum) {
                continue;
            }
            uint64_t viaOffset =
                    static_cast<uint64_t>(via) * intermediateDegree;
            uint32_t viaNeighbors[kPruneSlotsPerLane];
            for (uint32_t slot = 0; slot < kPruneSlotsPerLane; ++slot) {
                viaNeighbors[slot] = kInvalidNode;
                uint32_t rank = laneId + slot * kPruneTeamSize;
                if (rank < intermediateDegree) {
                    viaNeighbors[slot] =
                            RawNode(intermediateGraph[viaOffset + rank]);
                }
            }
            for (uint32_t candidateRank = viaRank + 1;
                 candidateRank < intermediateDegree;
                 ++candidateRank) {
                uint32_t candidate = RawNode(
                        intermediateGraph[intermediateOffset + candidateRank]);
                if (candidate >= nodeNum) {
                    continue;
                }
                uint32_t found = 0;
                for (uint32_t slot = 0; slot < kPruneSlotsPerLane; ++slot) {
                    found |= (viaNeighbors[slot] == candidate);
                }
                uint32_t matches = __popc(__ballot(found != 0));
                if (candidateRank % kPruneTeamSize == laneId) {
                    uint32_t slot = candidateRank / kPruneTeamSize;
                    laneDetours[slot] += matches;
                }
            }
        }
        uint32_t selectedMask0 = 0;
        uint32_t selectedMask1 = 0;
        uint32_t selectedMask2 = 0;
        uint32_t selectedMask3 = 0;
        for (uint32_t outRank = 0; outRank < outputDegree; ++outRank) {
            uint32_t bestRank = kInvalidNode;
            uint32_t bestDetours = kInvalidNode;
            for (uint32_t slot = 0; slot < kPruneSlotsPerLane; ++slot) {
                uint32_t rank = laneId + slot * kPruneTeamSize;
                if (rank >= intermediateDegree) {
                    continue;
                }
                uint32_t mask = 1U << (rank % kPruneTeamSize);
                bool selected = rank < kPruneTeamSize
                        ? (selectedMask0 & mask) != 0
                        : rank < 2 * kPruneTeamSize
                        ? (selectedMask1 & mask) != 0
                        : rank < 3 * kPruneTeamSize
                        ? (selectedMask2 & mask) != 0
                        : (selectedMask3 & mask) != 0;
                uint32_t candidate = laneCandidates[slot];
                uint32_t detours = laneDetours[slot];
                if (selected || candidate >= nodeNum) {
                    continue;
                }
                if (detours < bestDetours ||
                    (detours == bestDetours && rank < bestRank)) {
                    bestDetours = detours;
                    bestRank = rank;
                }
            }

            for (uint32_t offset = kPruneTeamSize / 2; offset > 0;
                 offset >>= 1) {
                uint32_t otherDetours =
                        __shfl_xor(bestDetours, offset, kPruneTeamSize);
                uint32_t otherRank =
                        __shfl_xor(bestRank, offset, kPruneTeamSize);
                if (otherDetours < bestDetours ||
                    (otherDetours == bestDetours && otherRank < bestRank)) {
                    bestDetours = otherDetours;
                    bestRank = otherRank;
                }
            }

            uint32_t selectedBit = 1U << (bestRank % kPruneTeamSize);
            if (bestRank < kPruneTeamSize) {
                selectedMask0 |= selectedBit;
            } else if (bestRank < 2 * kPruneTeamSize) {
                selectedMask1 |= selectedBit;
            } else if (bestRank < 3 * kPruneTeamSize) {
                selectedMask2 |= selectedBit;
            } else {
                selectedMask3 |= selectedBit;
            }

            if (laneId == 0) {
                uint32_t bestNode = bestRank < intermediateDegree
                        ? RawNode(intermediateGraph
                                          [intermediateOffset + bestRank])
                        : kInvalidNode;
                if (bestNode >= nodeNum) {
                    bestNode = (row + outRank + 1U) % nodeNum;
                    while (bestNode == row ||
                           RowContains(
                                   prunedGraph + outputOffset,
                                   outRank,
                                   bestNode)) {
                        bestNode = (bestNode + 1U) % nodeNum;
                    }
                }
                prunedGraph[outputOffset + outRank] = bestNode;
                uint32_t reverseSlot =
                        AscendC::Simt::AtomicAdd(reverseCounts + bestNode, 1U);
                if (reverseSlot < outputDegree) {
                    reverseGraph
                            [static_cast<uint64_t>(bestNode) * outputDegree +
                             reverseSlot] = row;
                }
            }
        }
    }
}

__simt_vf__ __aicore__
LAUNCH_BOUND(kThreadsPerBlock) inline void FaissCagraMergeSimt(
        __gm__ const uint32_t* prunedGraph,
        __gm__ const uint32_t* reverseGraph,
        __gm__ const uint32_t* reverseCounts,
        __gm__ uint32_t* graph,
        uint32_t nodeNum,
        uint32_t outputDegree,
        uint32_t blockId,
        uint32_t blockNum) {
    if (outputDegree == 0 || outputDegree > kMaxPruneIntermediateDegree ||
        outputDegree >= nodeNum || blockNum == 0) {
        return;
    }
    uint32_t threadId = AscendC::Simt::GetThreadIdx<0>();
    uint32_t stride = blockNum * kThreadsPerBlock;
    for (uint32_t row = blockId * kThreadsPerBlock + threadId; row < nodeNum;
         row += stride) {
        uint64_t rowOffset = static_cast<uint64_t>(row) * outputDegree;
        for (uint32_t rank = 0; rank < outputDegree; ++rank) {
            graph[rowOffset + rank] = prunedGraph[rowOffset + rank];
        }
        uint32_t protectedDegree = outputDegree / 2;
        uint32_t reverseSize = reverseCounts[row] < outputDegree
                ? reverseCounts[row]
                : outputDegree;
        uint32_t writePosition = protectedDegree;
        for (uint32_t i = 0; i < reverseSize && writePosition < outputDegree;
             ++i) {
            uint32_t candidate = reverseGraph[rowOffset + i];
            bool duplicate = false;
            for (uint32_t rank = 0; rank < outputDegree; ++rank) {
                duplicate |= (graph[rowOffset + rank] == candidate);
            }
            if (candidate < nodeNum && candidate != row && !duplicate) {
                graph[rowOffset + writePosition] = candidate;
                ++writePosition;
            }
        }
    }
}
} // namespace

#endif
