# Neural-MNIST-Journey: 从零开始的深度学习之旅

![Kernels Visualization](assets/kernels.png)

这是一个记录我从底层原理（NumPy）逐步进阶到现代深度学习框架（PyTorch + GPU）的完整实验项目。

## 项目亮点
* **底层实现**: 使用 NumPy 纯手写单隐层神经网络，包含前向传播、反向传播（链式法则推导）及 Mini-batch SGD。
* **框架进阶**: 利用 PyTorch 构建深层 CNN，引入 BatchNorm、Dropout 和数据增强（旋转、平移）提升泛化能力。
* **硬件加速**: 适配 RTX 4060 GPU，大幅缩短训练时间。
* **可视化**: 提取并展示了卷积核（Kernels）与特征图（Feature Maps），揭示 CNN 的特征提取过程。

## 目录结构
* `src/numpy_impl/`: 纯 NumPy 实现的神经网络逻辑。
* `src/model.py`: PyTorch 版卷积神经网络（WideAndDeepNet）定义。
* `src/pytorch_impl/`: 训练、推理及 GPU 适配逻辑。
* `src/visualize/`: 权重与特征图可视化工具。

## 快速开始
1. 安装依赖: `pip install -r requirements.txt`
2. 训练模型: `python -m src.pytorch_impl.train`

## 实验心得
在实验中，我亲手验证了 Sigmoid 带来的梯度消失现象，并通过更换 ReLU 和引入 BatchNorm 成功解决了深度网络的收敛问题。
