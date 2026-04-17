# Triton-distributed-ascend

## 🎯 项目介绍

Triton-distributed-ascend 是基于 Triton 语言扩展的分布式计算框架，专门为昇腾（Ascend）AI处理器优化。该项目提供了在昇腾NPU上进行高效分布式计算的能力，支持多种通信原语和计算-通信重叠优化，旨在提升大规模分布式训练和推理的性能。

该项目利用 MLIR（Multi-Level Intermediate Representation）的多级抽象能力，为昇腾硬件提供完备的表达能力。通过编译优化，将 Triton 语言编写的分布式算子高效映射到昇腾AI处理器，同时提供细粒度的性能控制接口，支持对片上内存、流水同步等进行精准控制。

### 主要特性

- **分布式通信原语支持**：提供 AllReduce、AllGather、ReduceScatter、All2All 等常用分布式通信操作
- **计算-通信重叠优化**：支持计算与通信的重叠执行，提升整体性能
- **基于 AscendNPU IR 的编译优化**：利用昇腾硬件特性进行深度优化
- **Python 友好接口**：提供简洁的 Python API，易于集成到现有深度学习框架

## 🔍 仓库结构

Triton-distributed-ascend 仓库关键目录如下所示：

```
├── 3rdparty              // 第三方依赖
│   └── triton-ascend     // Triton Ascend
├── asset                 // 资源文件
├── docs                  // 文档
├── include               // 头文件
├── lib                   // 库文件
│   ├── Conversion        // 转换层实现
│   │   └── TritonDistributedToFunc
│   │       └── ASCEND   // 昇腾后端转换
├── python                // Python 绑定和接口
│   └── triton_dist       // 主要 Python 模块
│       ├── language      // 语言扩展
│       │   ├── distributed_ops.py
│       │   └── extra
│       │       └── ascend
│       └── test          // 测试用例
├── scripts               // 脚本工具
├── tutorials             // 教程和示例
├── CMakeLists.txt
├── LICENSE
└── README.md
```

## 📝 版本配套说明

### 硬件要求

- 昇腾 AI 处理器（如 Ascend 910B、910C 等）

### 软件要求

- **CANN 版本**：CANN 8.2 或更高版本
  - 请参考 [CANN 社区版文档](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/softwareinst/instg/instg_quick.html?Mode=PmIns&OS=openEuler&Software=cannToolKit)
- **PyTorch**：支持 PyTorch 2.0 或更高版本
- **torch_npu**：根据 PyTorch 版本选择对应的 torch_npu 插件
  - 请参考 [Ascend Extension for PyTorch](https://www.hiascend.com/document/detail/zh/Pytorch/720/configandinstg/instg/insg_0004.html) 文档
- **工具链**：
  - cmake ≥ 3.19
  - GLIBC ≥ 2.28
- **Python**：Python 3.8 或更高版本

## ⚡️ 快速上手

### 1. CANN 包安装

参考 [快速安装 CANN](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/softwareinst/instg/instg_quick.html?Mode=PmIns&OS=openEuler&Software=cannToolKit)

配置 CANN 环境变量（默认安装路径）：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
```

### 2. 其他软件依赖

安装 PyTorch 框架和 torch_npu 插件，根据实际环境选择对应的版本进行安装。

安装必需的 Python 包：

```bash
pip install -r requirements.txt
```

### 3. 源码编译

```bash
# 克隆代码仓
git clone https://gitcode.com/Ascend/Triton-distributed-ascend.git
cd Triton-distributed-ascend

# submodule 初始化
git submodule update --init --depth=1
cd 3rdparty/triton-ascend
git submodule update --init --depth=1

# triton-ascend 兼容修改 patch 应用
git apply ../../triton-ascend.patch

# 构建命令
cd ../../
TRITON_BUILD_WITH_CLANG_LLD=ON TRITON_BUILD_PROTON=OFF TRITON_BUILD_LITTLE_KERNEL=OFF TRITON_PLUGIN_DIRS=${REPO_PATH}/3rdparty/triton-ascend/third_party/ascend pip install ./python --verbose --no-build-isolation
```

**构建参数说明：**

- `TRITON_BUILD_WITH_CLANG_LLD=ON`：使用 Clang 和 LLD 进行链接
- `TRITON_BUILD_PROTON=OFF`：关闭Proton构建
- `TRITON_BUILD_LITTLE_KERNEL=OFF`：关闭mega-kernel相关构建
- `TRITON_PLUGIN_DIRS`：指定 Triton 插件目录路径

## 🤝 贡献指南

我们欢迎社区贡献！详细的贡献指南请参考 [CONTRIBUTING.md](CONTRIBUTING.md)。

### 贡献流程

1. Fork 本仓库并从 `master` 分支创建您的分支
2. 如果添加了代码，请添加相应的测试
3. 如果修改了 API，请更新文档
4. 确保测试套件通过
5. 确保代码符合 lint 规范
6. 提交 Pull Request

### 代码规范

- **C++ 代码**：遵循 [Google Style Guide](http://google.github.io/styleguide/)，使用 clang-format 和 clang-tidy
- **Python 代码**：遵循 Google Python Style Guide，使用 yapf 和 ruff 进行格式化和检查
- **编译器部分**：遵循 [MLIR Style Guide](https://mlir.llvm.org/getting_started/DeveloperGuide/#style-guide)

## 📄 许可证书

[Apache License v2.0](LICENSE)

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 提交 [Issue](https://github.com/Ascend/Triton-distributed-ascend/issues)
- 提交 [Pull Request](https://github.com/Ascend/Triton-distributed-ascend/pulls)

## 🙏 致谢

感谢以下项目的支持：

- [Triton-distributed](https://github.com/ByteDance-Seed/Triton-distributed.git) - ByteDance Triton-distributed社区
- [Triton](https://github.com/openai/triton) - OpenAI 的 Triton 语言
- [AscendNPU-IR](https://gitcode.com/Ascend/AscendNPU-IR) - 昇腾 NPU 中间表示
- [MLIR](https://mlir.llvm.org/) - Multi-Level Intermediate Representation
