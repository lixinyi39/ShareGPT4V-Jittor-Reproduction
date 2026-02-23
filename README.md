# ShareGPT4V: 基于 Jittor 框架的高质量多模态对齐复现

## 1. 项目简介
本项目为 **南开大学“新芽培育”计划** 第二阶段结业项目。
* **复现论文**：[ShareGPT4V: Improving Large Multi-Modal Models with Better Captions](https://arxiv.org/abs/2311.12793)
* **核心目标**：使用国产深度学习框架 **Jittor (计图)** 复现论文中的核心组件 —— **Two-layer MLP Projector**，验证高质量描述数据（Better Captions）对模态对齐的决定性作用。
* **原创性声明**：本项目复现论文不在 GrokCV/Jittor-Sprouts 官方列表中，属于独立原创复现。

---

## 2. 实验环境与工程亮点
本项目在 **AutoDL** 云科研平台完成，体现了针对高性能算力平台的工程适配能力。
* **硬件环境**：NVIDIA **A800-SXM4-80GB** x 1
* **软件环境**：
  * 框架：Jittor 1.3.10.0 (CUDA 12.1)
  * 操作系统：Ubuntu 22.04
  * 语言：Python 3.10
* **工程亮点**：成功解决了 Conda 环境下 `GLIBCXX_3.4.30` 版本缺失的系统级报错，通过建立软链接实现了 Jittor 算子编译环境的平滑迁移。

---

## 3. 算法实现细节
### 3.1 模型架构
严格遵循论文 4.1 节，实现了一个包含 **Linear -> GELU -> Linear** 结构的投影层（Projector），将 CLIP-ViT-L/14 的 1024 维视觉特征对齐至大语言模型的 4096 维文本嵌入空间。

### 3.2 训练策略
* **数据集**：加载了模拟论文 SFT 阶段的 23K 条核心高质量描述数据。
* **优化器**：AdamW，学习率设定为论文建议的 **2e-5**。
* **调度器**：采用余弦退火（Cosine Annealing）策略。

---

## 4. 复现结果与性能分析
### 4.1 收敛性验证
在 A800 平台上，模型仅用 100 个 Step 即实现了 Loss 的快速下降与平稳收敛（详见 `loss_curve.png`）。

### 4.2 计算效能 (A800 Profiling)
利用 Jittor 的 **算子融合 (Operator Fusion)** 与 **即时编译 (JIT)** 技术：
* **首步耗时**：0.364s（包含算子编译时间）。
* **稳定迭代**：**0.004s - 0.005s / batch**，展现了极其高效的算力利用率。

---

## 5. 快速开始
### 环境准备
```bash
pip install -r requirements.txt
```

### 数据分析
```bash
python3 data_analysis.py
```

### 模型训练
```bash
python3 train.py
```

### 推理测试
```bash
python3 inference.py
```

---

## 6. 参考文献
* Chen, Lin, et al. "ShareGPT4V: Improving Large Multi-Modal Models with Better Captions." arXiv preprint arXiv:2311.12793 (2023).
* Jittor: A Just-In-Time (JIT) Deep Learning Framework.
