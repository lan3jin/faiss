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

#ifndef FAISS_DIST_IVFPQ_IP_TILING_H
#define FAISS_DIST_IVFPQ_IP_TILING_H

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "faiss_dist_ivfpq_ip/op_kernel/faiss_dist_ivfpq_ip_tiling_data.h"
#include "log/log.h"

namespace optiling {

enum class ReduceMode { L2, IP };
constexpr uint32_t IVFPQ_ONE = 1;
constexpr uint32_t IVFPQ_NUM_32 = 32;
constexpr uint32_t IVFPQ_TOPK_OUTTER_NUM = 4096;
constexpr uint32_t IVFPQ_BLOCK_MAX_SIZE = 16384;
constexpr uint32_t IVFPQ_BLOCK_SIZE_M32 = 8192;
constexpr uint32_t IVFPQ_CODE_BLOCK_SIZE = 262144;
constexpr uint32_t IVFPQ_MAX_SHARE_MEM = 1024 * 216;

class IvfpqTiling {
   public:
    ge::graphStatus ProcessTiling(
            gert::TilingContext* context,
            AscendcIvfpqSearchDistanceTopKTilingData& tilingData,
            ReduceMode reduceMode) {
        if (context == nullptr) {
            OP_LOGE("FaissDistIvfpqIp", "tiling context is null");
            return ge::GRAPH_FAILED;
        }

        context_ = context;
        tilingData_ = &tilingData;

        if (reduceMode == ReduceMode::L2) {
            reduceMode_ = 0;
        } else {
            reduceMode_ = 1;
        }

        if (GetNpuInfo() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_, "GetNpuInfo failed");
            return ge::GRAPH_FAILED;
        }
        if (ProcessInput() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_, "ProcessInput failed");
            return ge::GRAPH_FAILED;
        }
        if (TopKTiling() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_, "TopKTiling failed");
            return ge::GRAPH_FAILED;
        }
        if (FillTilingData() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_, "FillTilingData failed");
            return ge::GRAPH_FAILED;
        }
        if (SetExtraConfig() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_, "SetExtraConfig failed");
            return ge::GRAPH_FAILED;
        }

        return ge::GRAPH_SUCCESS;
    }

   private:
    ge::graphStatus GetNpuInfo() {
        auto ascendcPlatform =
                platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        aivNum_ = ascendcPlatform.GetCoreNumAiv();
        ascendcPlatform.GetCoreMemSize(
                platform_ascendc::CoreMemType::UB, ubSize_);
        workSpaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus TopKTiling() {
        auto platformInfo =
                platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
        uint32_t maxSize = 0;
        minSize_ = 0;
        uint32_t blockSize = IVFPQ_TOPK_OUTTER_NUM;
        uint32_t dtypeSize = sizeof(float);
        bool isLargest = (reduceMode_ == 1);
        // 块内数据循环topk，单轮topk内轴设置为4096，外轴设置为1
        AscendC::TopKTilingFunc(
                platformInfo,
                blockSize, // inner
                1,         // outter
                topk_,
                dtypeSize,
                false,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                tilingData_->topkTilingData);

        // 块内数据循环topk，单轮topk内轴设置为4096，外轴设置为1
        AscendC::GetTopKMaxMinTmpSize(
                platformInfo,
                blockSize,
                1,
                false,
                false,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                ge::DataType::DT_FLOAT,
                maxSize,
                minSize_);

        // block内按照16384进行分块，
        perCoreInnerBlockDealSize_ = subSpaceNum_ >= IVFPQ_NUM_32
                ? IVFPQ_BLOCK_SIZE_M32
                : IVFPQ_BLOCK_MAX_SIZE;
        // 单核处理16384大小数据需要循环的次数，按照内轴长度4096进行循环topk
        singleCoretotalBlock_ =
                perCoreInnerBlockDealSize_ / IVFPQ_TOPK_OUTTER_NUM;

        // 非首轮topk，包含累计topk结果，此时内轴长度就是 (topk *
        // singleCoretotalBlock_+1)
        AscendC::TopKTilingFunc(
                platformInfo,
                topk_ * (singleCoretotalBlock_ + 1), // inner
                1,                                   // outter
                topk_,
                dtypeSize,
                true,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                tilingData_->topkTilingDataWhole);

        // 首轮topk，不包含累计topk结果，此时内轴长度就是 topk *
        // singleCoretotalBlock_
        AscendC::TopKTilingFunc(
                platformInfo,
                topk_ * (singleCoretotalBlock_), // inner
                1,                               // outter
                topk_,
                dtypeSize,
                true,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                tilingData_->topkTilingDataSingle);

        // 单轮最多可以处理多少个block topk的结果
        mergeBeginTopNumInLoop_ = IVFPQ_TOPK_OUTTER_NUM / topk_;
        // 单轮最多可以处理的实际长度
        uint32_t mergeBeginBlockSize = mergeBeginTopNumInLoop_ * topk_;
        // 多少轮可以处理完全部block的topk结果
        mergeBeginBlockLoopTime_ =
                (codeBlockNum_ * topk_) / mergeBeginBlockSize;
        AscendC::TopKTilingFunc(
                platformInfo,
                mergeBeginBlockSize, // inner
                1,                   // outter
                topk_,
                dtypeSize,
                true,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                tilingData_->topkTilingDataMergeBegin);

        AscendC::GetTopKMaxMinTmpSize(
                platformInfo,
                mergeBeginBlockSize,
                1,
                false,
                true,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                ge::DataType::DT_FLOAT,
                maxSize,
                minSizeMergeBegin_);
        // 尾块处理
        uint32_t mergeBeginTailBlockSize = codeBlockNum_ * topk_ -
                mergeBeginBlockSize * mergeBeginBlockLoopTime_;
        if (mergeBeginTailBlockSize == 0) {
            mergeBeginTailBlockLoopTime_ = 0;
            mergeBeginTailTopNumInLoop_ = 0;
        } else {
            mergeBeginTailBlockLoopTime_ = 1;
            mergeBeginTailTopNumInLoop_ = mergeBeginTailBlockSize / topk_;
        }
        // 尾块topk的tiling方法
        if (mergeBeginTailBlockSize != 0) {
            AscendC::TopKTilingFunc(
                    platformInfo,
                    mergeBeginTailBlockSize, // inner
                    1,                       // outter
                    topk_,
                    dtypeSize,
                    true,
                    AscendC::TopKMode::TOPK_NORMAL,
                    isLargest,
                    tilingData_->topkTilingDataMergeBeginTail);
            AscendC::GetTopKMaxMinTmpSize(
                    platformInfo,
                    mergeBeginTailBlockSize,
                    1,
                    false,
                    true,
                    AscendC::TopKMode::TOPK_NORMAL,
                    isLargest,
                    ge::DataType::DT_FLOAT,
                    maxSize,
                    minSizeMergeBeginTail_);
        }

        // 最终归并topk
        // 内轴长度为 topk_ * (mergeBeginBlockLoopTime_ +
        // mergeBeginTailBlockLoopTime_)
        AscendC::TopKTilingFunc(
                platformInfo,
                topk_ *
                        (mergeBeginBlockLoopTime_ +
                         mergeBeginTailBlockLoopTime_), // inner
                1,                                      // outter
                topk_,
                dtypeSize,
                true,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                tilingData_->topkTilingDataMergeEnd);
        AscendC::GetTopKMaxMinTmpSize(
                platformInfo,
                topk_ *
                        (mergeBeginBlockLoopTime_ +
                         mergeBeginTailBlockLoopTime_),
                1,
                false,
                true,
                AscendC::TopKMode::TOPK_NORMAL,
                isLargest,
                ge::DataType::DT_FLOAT,
                maxSize,
                minSizeMergeEnd_);
        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ParamDimCheck(
            const gert::Shape queryPQShape,
            const gert::Shape codeBaseShape,
            const gert::Shape codeOffsetShape,
            const gert::Shape codeSizeShape,
            const gert::Shape coarseBiasShape,
            const gert::Shape topkShape) {
        auto queryPQDimNum = queryPQShape.GetDimNum();
        auto codeBaseDimNum = codeBaseShape.GetDimNum();
        auto codeOffsetDimNum = codeOffsetShape.GetDimNum();
        auto codeSizeDimNum = codeSizeShape.GetDimNum();
        auto coarseBiasDimNum = coarseBiasShape.GetDimNum();
        auto topkDimNum = topkShape.GetDimNum();
        if (queryPQDimNum != 3U) {
            OP_LOGE(context_, "queryPQDimNum must be 3");
            return ge::GRAPH_FAILED;
        }

        if (codeBaseDimNum != 1U) {
            OP_LOGE(context_, "codeBaseDimNum must be 1");
            return ge::GRAPH_FAILED;
        }

        if (codeOffsetDimNum != 2U) {
            OP_LOGE(context_, "codeOffsetDimNum must be 2");
            return ge::GRAPH_FAILED;
        }

        if (codeSizeDimNum != 2U) {
            OP_LOGE(context_, "codeSizeDimNum must be 2");
            return ge::GRAPH_FAILED;
        }

        if (coarseBiasDimNum != 2U) {
            OP_LOGE(context_, "coarseBiasDimNum must be 2");
            return ge::GRAPH_FAILED;
        }

        if (topkDimNum != 1U) {
            OP_LOGE(context_, "topkDimNum must be 1");
            return ge::GRAPH_FAILED;
        }

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus ParamValueCheck() {
        if (subSpaceNum_ != 2 && subSpaceNum_ != 4 && subSpaceNum_ != 8 &&
            subSpaceNum_ != 16 && subSpaceNum_ != 32) {
            OP_LOGE(context_, "subSpaceNum must be one of 2, 4, 8, 16, 32");
            return ge::GRAPH_FAILED;
        }

        if (ksub_ != 256) {
            OP_LOGE(context_, "ksub must be 256");
            return ge::GRAPH_FAILED;
        }

        if (codeSizeNum_ != codeBlockNum_) {
            OP_LOGE(context_, "codeSize dim1 must equal codeBlockNum");
            return ge::GRAPH_FAILED;
        }

        if (codeBlockNum_ > 256) {
            OP_LOGE(context_, "codeBlockNum must be less than or equal to 256");
            return ge::GRAPH_FAILED;
        }

        if (topk_ == 0 || topk_ > IVFPQ_TOPK_OUTTER_NUM) {
            OP_LOGE(context_, "topk must be in range [1, 4096]");
            return ge::GRAPH_FAILED;
        }

        return ge::GRAPH_SUCCESS;
    }

    virtual ge::graphStatus ProcessInput() {
        // InTensor
        auto queryPQShape = context_->GetInputShape(0)
                                    ->GetStorageShape(); // 第0个输入 queryPQ
        auto codeBaseShape = context_->GetInputShape(1)
                                     ->GetStorageShape(); // 第1个输入 codeBase
        auto codeOffsetShape =
                context_->GetInputShape(2)
                        ->GetStorageShape(); // 第2个输入 codeOffset
        auto codeSizeShape = context_->GetInputShape(3)
                                     ->GetStorageShape(); // 第3个输入 codeSize
        auto coarseBiasShape = context_->GetInputShape(4)->GetStorageShape();
        auto topkShape = context_->GetInputShape(5)->GetStorageShape();

        auto ret = ParamDimCheck(
                queryPQShape,
                codeBaseShape,
                codeOffsetShape,
                codeSizeShape,
                coarseBiasShape,
                topkShape);
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }

        batch_ = static_cast<uint32_t>(queryPQShape.GetDim(0));
        subSpaceNum_ = static_cast<uint32_t>(queryPQShape.GetDim(1));
        ksub_ = static_cast<uint32_t>(queryPQShape.GetDim(2));
        codeBaseSize_ = static_cast<uint32_t>(codeBaseShape.GetDim(0));
        codeBlockNum_ = static_cast<uint32_t>(codeOffsetShape.GetDim(1));
        codeSizeNum_ = static_cast<uint32_t>(codeSizeShape.GetDim(1));
        if (coarseBiasShape.GetDim(0) != queryPQShape.GetDim(0) ||
            coarseBiasShape.GetDim(1) != codeOffsetShape.GetDim(1)) {
            OP_LOGE(context_,
                    "coarseBias shape must match [batch, codeBlockNum]");
            return ge::GRAPH_FAILED;
        }
        topk_ = static_cast<uint32_t>(topkShape.GetDim(0));
        codeBlockSize_ = IVFPQ_CODE_BLOCK_SIZE;

        ret = ParamValueCheck();
        return ret;
    }

    ge::graphStatus FillTilingData() {
        tilingData_->subSpaceNum = subSpaceNum_;
        tilingData_->ksub = ksub_;
        tilingData_->codeBaseSize = codeBaseSize_;
        tilingData_->codeBlockSize = codeBlockSize_;
        tilingData_->codeBlockNum = codeBlockNum_;
        tilingData_->usedAivNum = aivNum_;
        tilingData_->reduceMode = reduceMode_;
        tilingData_->tilingKey = tilingKey_;

        tilingData_->singleCoretotalBlock = singleCoretotalBlock_;
        tilingData_->minSize = minSize_;
        tilingData_->topk = topk_;
        tilingData_->perCoreInnerBlockDealSize = perCoreInnerBlockDealSize_;
        tilingData_->topkOutterNum = IVFPQ_TOPK_OUTTER_NUM;

        tilingData_->mergeBeginTopNumInLoop = mergeBeginTopNumInLoop_;
        tilingData_->mergeBeginTailTopNumInLoop = mergeBeginTailTopNumInLoop_;
        tilingData_->mergeBeginBlockLoopTime = mergeBeginBlockLoopTime_;
        tilingData_->mergeBeginTailBlockLoopTime = mergeBeginTailBlockLoopTime_;
        tilingData_->minSizeMergeBegin = minSizeMergeBegin_;
        tilingData_->minSizeMergeBeginTail = minSizeMergeBeginTail_;
        tilingData_->minSizeMergeEnd = minSizeMergeEnd_;

        tilingData_->batch = batch_;

        return ge::GRAPH_SUCCESS;
    }

    ge::graphStatus SetExtraConfig() {
        // 共享内存设置
        context_->SetLocalMemorySize(IVFPQ_MAX_SHARE_MEM);
        context_->SetBlockDim(tilingData_->usedAivNum);
        context_->SetTilingKey(tilingData_->tilingKey);

        size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
        if (currentWorkspace == nullptr) {
            OP_LOGE(context_, "GetWorkspaceSizes returned null");
            return ge::GRAPH_FAILED;
        }
        currentWorkspace[0] = workSpaceSize_;

        return ge::GRAPH_SUCCESS;
    }

   private:
    gert::TilingContext* context_ = nullptr;
    AscendcIvfpqSearchDistanceTopKTilingData* tilingData_ = nullptr;

    uint32_t aivNum_ = 0;
    uint32_t libapiSize_ = 0;
    uint32_t workSpaceSize_ = 0;
    uint64_t ubSize_ = 0;
    uint64_t tilingKey_ = 0;

    uint32_t subSpaceNum_ = 0;
    uint32_t ksub_ = 0;
    uint32_t codeBaseSize_ = 0;
    uint32_t codeBlockNum_ = 0;
    uint32_t codeSizeNum_ = 0;

    uint32_t reduceMode_ = 0;

    uint32_t codeBlockSize_ = 0;

    uint32_t minSize_ = 0;
    uint32_t singleCoretotalBlock_ = 0;

    uint32_t perCoreInnerBlockDealSize_ = 0;

    uint32_t topk_ = 0;

    uint32_t mergeBeginTopNumInLoop_ = 0;
    uint32_t mergeBeginTailTopNumInLoop_ = 0;
    uint32_t mergeBeginBlockLoopTime_ = 0;
    uint32_t mergeBeginTailBlockLoopTime_ = 0;
    uint32_t minSizeMergeBegin_ = 0;
    uint32_t minSizeMergeBeginTail_ = 0;
    uint32_t minSizeMergeEnd_ = 0;
    uint32_t batch_ = 0;
};

} // namespace optiling
#endif
