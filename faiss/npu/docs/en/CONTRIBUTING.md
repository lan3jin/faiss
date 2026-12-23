# Contributing to Faiss NPU

Thank you for considering contributing to Faiss NPU. We welcome any form of contribution, including bug fixes, feature enhancements, documentation improvements, and even feedback alone. Whether you are an experienced developer or participating in an open-source project for the first time, your help is highly valuable.

You can support this project in the following ways:

- Take on tasks in the [Faiss NPU newbie task pool](https://gitcode.com/Ascend/faiss/issues/7) to contribute.
- Complete community tasks to earn rewards: [Ascend open-source software community tasks](https://www.hiascend.com/developer/activities/details/5dbf59b2dce14f91afb157f5a52f332d#tab0).
- Review pull requests and help other contributors.
- Spread the word about the project: share Faiss NPU in blog posts or on social media, or give the repository a star.

Before you start contributing, sign the Open Project Contributor License Agreement ([CLA](https://clasign.osinfra.cn/sign/gitee_ascend-1611222220829317930)) and review the [Community Code of Conduct](https://gitcode.com/Ascend/community/blob/master/docs/contributor/code-of-conduct.md) in advance.

## Ways to Contribute

### Pull Request

Before submitting a PR, review the [Pull Request (PR) Submission Process Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/pr-guide.md) and [PR best practices](#pr-best-practices) to understand the complete PR process, from forking to submission and from code review to merge, including CI checks, label requirements, and merge specifications.

### Issue

Before submitting an issue, review the [Issue Creation and Handling Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/issue-guide.md) to learn how to create, categorize, and manage issues effectively, including the standard formats for bug reports and feature requests.

### SIG Meetings

If a contribution involves important updates such as patches, header file macros, or API interfaces, submit it to the community for review at a SIG regular meeting. For the community's regular meetings and activities, see the [meeting calendar](https://meeting.ascend.osinfra.cn/?sig=sig-MindSeriesSDK).

## PR Best Practices

1. **Forking the repository**: On the GitCode platform, click the Fork button in the upper-right corner of the repository page to fork a copy of the source code into your personal repository.

2. **Cloning the repository locally**

   Clone the code that was forked into your personal repository to the local machine for code development.

   ```bash
   git clone --recurse-submodules https://gitcode.com/<your-username>/faiss.git
   cd faiss
   git submodule update --init --recursive
   ```

3. **Creating a development branch**:

   ```bash
   git checkout -b {new_branch_name} origin/main
   ```

4. **Developing the code**

   Ensure that the code quality complies with the [development specifications](#dev-rule) and the [secure programming guidelines](#sec-guide).

5. **Developing, building, and verifying**:

   1. Deploy the Faiss NPU development environment by referring to the [installation guide](./02_installation_guide.md), and compile the source code.

   2. Before submitting the code, add test cases and ensure that all tests pass. Run the UT locally:

      ```bash
      # Use -DBUILD_TESTING=ON when compiling
      cd faiss/build/faiss/npu/test
      ctest -R Npu
      ```

6. **Running the pre-commit check**

   Before committing code locally, run the pre-commit check first. For check guidance, see the [pre-commit local run guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/pre-commit-guide.md).

7. **Submitting a Pull Request**:

   - Keep the PR small. One PR solves only one problem, and the code changes in a single PR must not exceed 1000 lines (including tests).
   - Update the PR in a timely manner: regularly synchronize the upstream main branch and respond to review comments promptly.
   - Describe the PR clearly: describe the reasons for and the methods of the changes in detail, provide test methods, and add screenshots or examples.

8. **Community review**

   If the contribution involves updates such as patches, header file macros, or API interfaces, submit it to the community for review at a SIG regular meeting. For the community's regular meetings and activities, see the [meeting calendar](https://meeting.ascend.osinfra.cn/?sig=sig-MindSeriesSDK).

## Branch/Tag Naming Rules

This repository adapts the open-source Faiss for Ascend NPUs. Name branches according to the unified community rules and the actual branches in the repository.

| Branch Type | Branch Name Rule | Example | Description | Tag Name Rule | Tag Example |
| --- | --- | --- | --- | --- | --- |
| Trunk & development | main | - | Main development branch | - | - |
| release | release_v1.13.2-<MindSDK version> | release_v1.13.2-26.3.0 | MindSDK version branch based on Faiss v1.13.2 | TBD | TBD |
| poc | poc_<baseline branch>_<description> | poc_v1.13.2-26.3.0_feature-name | Merged into the corresponding baseline branch later | poc_<baseline branch>_<description>-v<sequence number> | poc_v1.13.2-26.3.0_feature-name-v1 |

## References

- Development specifications<a id="dev-rule"></a>
  - [Ascend C++ Coding Style Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-cpp-coding-style-guide.md)
  - [Ascend Python Coding Style Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-python-coding-style-guide.md)
- Secure programming guidelines<a id="sec-guide"></a>
  - [Ascend C++ Secure Coding Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-cpp-secure-coding-guide.md)
  - [Ascend Python Secure Coding Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-python-secure-coding-guide.md)
- [Ascend Secure Compilation Options Guide (C&C++)](https://gitcode.com/Ascend/community/blob/master/docs/contributor/Ascend-secure-compile-guide.md)
- [Ascend Open-Source Project Code of Conduct](https://gitcode.com/Ascend/community/blob/master/docs/contributor/code-of-conduct.md)
- [Ascend Community Developer Testing Contribution Guide](https://gitcode.com/Ascend/community/blob/master/docs/contributor/developer-testing-guide.md)
- For more community-related specifications, visit the [Ascend community](https://gitcode.com/Ascend/community).
