# 为 Faiss NPU 贡献

感谢您考虑为 Faiss NPU 做出贡献！我们欢迎任何形式的贡献，包括错误修复、功能增强、文档改进等，甚至只是反馈。无论您是经验丰富的开发者还是第一次参与开源项目，您的帮助都是非常宝贵的。

您可以通过多种方式支持本项目：

- 通过[Faiss NPU 新手任务池](https://gitcode.com/Ascend/faiss/issues/7)参与贡献。
- 完成社区任务，领取奖励：[昇腾开源软件社区任务](https://www.hiascend.com/developer/activities/details/5dbf59b2dce14f91afb157f5a52f332d#tab0)。
- 审查Pull Request并协助其他贡献者。
- 传播项目：在博客文章、社交媒体上分享 Faiss NPU，或给仓库点个⭐。

参与贡献前，请先签署开放项目贡献者许可协议（[CLA](https://clasign.osinfra.cn/sign/gitee_ascend-1611222220829317930)），提前了解《[社区行为规范](https://gitcode.com/Ascend/community/blob/master/docs/contributor/code-of-conduct.md)》。

## 贡献方式

### Pull Request

提交PR前，请先了解《[Pull Request (PR) 提交流程指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/pr-guide.md)》 和[PR最佳实践](#pr最佳实践)，掌握从Fork到提交、从代码审查到合并的完整PR流程，包括CI检查、标签要求和合并规范。

### Issue

提交Issue前，请先了解《[Issue 创建与处理指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/issue-guide.md)》，学习如何有效创建、分类和管理Issue，包括问题报告、功能请求的规范格式。

### SIG会议

如贡献涉及patch、头文件宏、API接口等重要更新，需提交社区在SIG例会进行评审。社区定期例会与活动参见[会议日历](https://meeting.ascend.osinfra.cn/?sig=sig-MindSeriesSDK)。

## PR最佳实践

1. **Fork仓库**：在GitCode平台代码仓库右上角点击"Fork"按钮，Fork一份源代码到个人仓

2. **克隆到本地**：

   将Fork到个人仓的代码克隆到本地进行代码开发

   ```bash
   git clone --recurse-submodules https://gitcode.com/<your-username>/faiss.git
   cd faiss
   git submodule update --init --recursive
   ```

3. **创建开发分支**：

   ```bash
   git checkout -b {new_branch_name} origin/main
   ```

4. **代码开发**：

   质量符合[开发规范](#dev-rule)和[安全编程指导](#sec-guide)。

5. **开发构建验证**：

   1. 请参考[安装指南](./02_installation_guide.md)部署 Faiss NPU 开发环境，并进行源码编译。

   2. 在提交代码前，请补充测试用例并确保所有测试通过，本地执行UT：

      ```bash
      # 编译时 -DBUILD_TESTING=ON
      cd faiss/build/faiss/npu/test
      ctest -R Npu
      ```

6. **执行pre-commit检查**

   本地提交代码前请先执行pre-commit检查，检查指导参见[pre-commit本地运行指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/pre-commit-guide.md)。

7. **提交Pull Request**

   - 保持PR小规模，一次PR只解决一个问题，单个PR不超过1000行（含测试）代码变更。
   - 及时更新，定期同步上游主分支，及时响应评审意见。
   - 描述清晰，详细描述变更原因和方式，提供测试方法，添加截图或示例。

8. **社区评审**

   如果涉及patch、头文件宏、API接口等更新，需提交社区在SIG例会进行评审，社区定期例会与活动参见[会议日历](https://meeting.ascend.osinfra.cn/?sig=sig-MindSeriesSDK)。

## 分支/Tag命名规则

本仓库基于开源 Faiss 进行昇腾 NPU 适配，分支命名请以社区统一规则和仓库实际分支为准。

| 分支类型 | 分支名规则 | 示例 | 说明 | Tag名规则 | Tag示例 |
| --- | --- | --- | --- | --- | --- |
| 主干&开发 | main | - | 主干开发分支 | - | - |
| release | release_v1.13.2-<MindSDK版本号> | release_v1.13.2-26.3.0 | 基于 Faiss v1.13.2 的 MindSDK 版本分支 | 待补充 | 待补充 |
| poc | poc_<基线分支>_<描述> | poc_v1.13.2-26.3.0_feature-name | 后续合入对应基线分支 | poc_<基线分支>_<描述>-v<序号> | poc_v1.13.2-26.3.0_feature-name-v1 |

## 参考

- 开发规范<a id="dev-rule"></a>
  - 《[Ascend C++ 编码风格指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-cpp-coding-style-guide.md)》
  - 《[Ascend Python 编码风格指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-python-coding-style-guide.md)》
- 安全编程指导<a id="sec-guide"></a>
  - 《[Ascend C++ 安全编程指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-cpp-secure-coding-guide.md)》
  - 《[Ascend Python 安全编程指南](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-python-secure-coding-guide.md)》
- 《[Ascend安全编译选项指南(C&C++)](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-secure-compile-guide.md)》
- 《[Ascend开源项目行为守则](https://gitcode.com/Ascend/community/blob/master/docs/contributor/code-of-conduct.md)》
- [《Ascend社区开发者测试贡献指南》](https://gitcode.com/Ascend/community/blob/master/docs/contributor/developer-testing-guide.md)
- 更多社区相关规范，请访问[Ascend社区community](https://gitcode.com/Ascend/community)
