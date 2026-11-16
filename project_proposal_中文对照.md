# 使用小型 CNN–Transformer 的鲁棒智能手机活动识别

作者：Zifan Dai  
课程：APS360 Project Proposal  
修订日期：2026-10-14

这是[英文 proposal](project_proposal.tex)的完整中文文字对照，供理解和修改，不作为英文提交件。章节、论证、配置与数值对应英文版；中文无需复刻英文排版。原始课程文件要求使用课程 LaTeX 模板，目前模板尚未提供，正式模板与参考文献样式仍待核对。

## 1. 引言与目标

智能手机活动识别可以支持经用户同意的健身反馈，但不完整的传感器输入可能影响分类。我将使用公开的加速度计和陀螺仪时间窗口，识别步行、上楼、下楼、坐姿、站姿和卧姿。

我将检验：带有可用性掩码、使用传感器缺失样本训练的小型 CNN–Transformer，能否在未见过的受试者上优于 MLP、CNN 和 CNN–GRU？卷积学习局部运动特征，循环网络建模时间顺序，注意力机制关联一个窗口中的不同部分。这四种比较模型分别应用 ANN、CNN、RNN 和 Transformer 的课程概念。我的贡献是可复现的数据重新利用和使用 PyTorch 从头训练的实现；Transformer 是否更好仍是待检验的假设。

**图 1 的文字说明：** 最终模型将六个传感器通道和两位沿时间轴广播的可用性信息送入 CNN，生成 32 个、每个 64 维的时间 token。加入位置编码后，由两层 Transformer 处理，再通过平均池化和 MLP 识别六类活动。掩码为 `[1,1]`、`[1,0]` 或 `[0,1]`；缺失传感器的信号置零。训练包含完整输入和单传感器输入。两个传感器均不可用时，系统不输出预测。

## 2. 背景与相关工作

Anguita 等人 [2] 提出了 UCI HAR 和人工构造特征的 SVM，确立了该任务。DeepConvLSTM [3] 将卷积与循环网络结合，用于可穿戴活动识别，启发本项目的 CNN–GRU 对照模型。

ModDrop [4] 通过训练时丢弃模态来容忍信号缺失；本项目将这一原则应用到惯性传感器。EmbraceNet [5] 通过随机融合处理模态缺失，启发显式提供传感器可用性信息。

Vaswani 等人 [6] 提出了多头注意力和位置编码，为本项目的时间编码器提供基础。Ek 等人 [7] 提出了面向异构活动识别环境的紧凑传感器专用 HART 模型，支持采用小型注意力模型。本项目将采用更简单的共享 CNN tokenizer，并按照固定的、受试者互不重叠的协议评估，不复刻 HART，也不声称提出新的注意力算法。

## 3. 数据来源与处理

UCI HAR [1,2] 公开提供来自 30 名、年龄 19–48 岁的志愿者的 10,299 个带标签窗口。每个窗口有 128 个采样点；采样率为 50 Hz，相邻窗口重叠 50%。我将使用 `total_acc_{x,y,z}` 和 `body_gyro_{x,y,z}` 六个信号文件，不使用冗余的身体加速度通道，也不使用提供的 561 维特征向量。无需重新录制手机数据、招募参与者或手工标注。

1. 从官方地址下载压缩包，记录 SHA-256。按行对齐信号、标签和受试者编号，检查形状、数值是否有限、标签范围和重复窗口哈希。初步检查未发现非有限值或完全相同窗口；尚未训练模型。
2. 保留官方的九名测试受试者，共 2,947 个窗口。从官方训练受试者中留出编号 `{5,15,21,29}` 的四人作为验证集，共 1,382 个窗口；剩余 17 人提供 5,970 个训练窗口。同一人的重叠窗口不会跨越不同分区。保存逐行数据清单，不依据测试结果调参。
3. 仅使用训练窗口估计每个通道的均值和标准差，再用这些统计量标准化所有分区；标准差的分母下限为 `1e-8`。沿用数据集已提供的滤波与窗口边界。避免对每个窗口单独减去均值，以保留与姿态有关的信息。
4. 创建三种权重相等的训练版本：双传感器均可用、仅加速度计可用、仅陀螺仪可用。标准化后将缺失信号置零，并附加二进制掩码；所有派生版本保留在源窗口所属分区。评估上述状态，以及在两个传感器均可用时添加标准化单位下标准差 `σ∈{0.1,0.2}` 的高斯噪声，随机种子为 2026。

## 4. 网络结构与训练

最终模型将六个标准化信号通道与两个未经标准化、沿时间轴广播的可用性位拼接。共享 tokenizer 使用两个 Conv1D–ReLU 层，通道数 `8→32→64`，卷积核大小 5、步长 2、padding 2，将 128 个采样点压缩成 32 个时间 token。固定的正弦位置编码保留 token 顺序。

Transformer encoder 有两层：模型维度 64、四个注意力头、前馈维度 128、pre-layer normalization、dropout 0.1。每个注意力头使用缩放点积注意力，`d_k=16`：

\[
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}\right)V,\qquad
z=\frac{1}{32}\sum_{t=1}^{32}H_t.
\]

平均池化后接 `64→32→6` 的 MLP，使用 ReLU 和 dropout 0.3。交叉熵接收 logits，预测时使用 softmax。这里的掩码描述缺失的传感器通道，不是缺失的时间 token：每个 token 仍包含至少一个可用传感器。两个传感器均缺失时拒绝预测。GRU 是单独的对照模型，不继续堆叠进最终模型。

全部模型在 Google Colab 上从头训练，使用 Adam，学习率 `1e-3`、weight decay `1e-4`、batch size 64，最多 60 个 epoch，early-stopping patience 为 8。按照三种传感器状态的验证集 macro-F1 平均值选 checkpoint。若有需要，学习率 `3e-4` 是唯一计划比较的替代配置。最终比较使用种子 42、43、44，共 12 次主要训练。保存配置、环境版本、checkpoint、曲线和耗时。

## 5. 基线、评估与成功标准

简单基线为 MLP（ANN）：将六通道窗口展平为 768 个数值，附加两位可用性信息，使用全连接层 `770→128→64→6`，每个隐藏层后使用 ReLU 和 dropout 0.3。该基线不含卷积、循环网络或注意力，并与其他模型使用相同的窗口、掩码和训练版本。

四个主要模型为 MLP、CNN、CNN–GRU 和 CNN–Transformer。后三个共享 tokenizer 和 `64→32→6` 的分类器。CNN 使用时间平均池化；CNN–GRU 使用单层、64 个隐藏单元的 GRU 的最后隐藏状态；最终模型使用 Transformer 和平均池化。所有模型使用相同受试者分区和增强数据清单。通过记录参数量和耗时，明确不同模型的容量差异。

如果时间允许，额外用 seed 42 训练一个只接受完整输入的 Transformer，检验缺失传感器增强的作用。这属于探索性分析，不包含在 12 次核心训练内。

主要指标为 clean macro-F1，以及两种单传感器状态的平均 macro-F1。同时报告 accuracy、每类 recall、混淆矩阵、噪声曲线、按受试者的错误、参数量，以及明确设备上的 batch-one 推理延迟。报告三个随机种子的均值和标准差。

设计目标为最终模型 clean macro-F1 ≥0.90、单传感器平均 macro-F1 ≥0.75；这些均是未经验证的目标。与 CNN、CNN–GRU 的差异用于检验注意力是否有价值，也包括没有改善的结果。最终测试前固定模型选择。

## 6. 伦理考虑与局限

活动轨迹可能暴露个人日常习惯，并被用于侵入性的雇员监控或保险评估。我将使用现有研究数据集，保留来源注明，将项目限定为学术用途，并在重新分发数据前确认许可：当前 UCI 网页和压缩包 README 对商业用途的规定存在差异。不收集可识别身份的新参与者数据，也不发布个人行为档案。

样本规模较小、年龄范围有限、手机固定在腰部且仅涉及一种手机型号，因此不能直接推广到老年人、残障人群、其他设备或携带位置。模拟的传感器缺失与噪声不能证明真实部署可靠性。仅有陀螺仪时，一些静态姿态可能无法区分，因此将按类别报告性能。

原型面向用户主动选择参与的教学用途，不提出医疗或安全关键用途的效果声明。两个传感器均缺失时，系统拒绝预测。

## 7. 个人工作计划与代码访问

我将独立完成全部工作。

- 阶段 1：完成数据清单，训练 MLP 基线，作为 progress report 的结果。
- 阶段 2：实现 CNN 和 CNN–GRU 对照模型。
- 阶段 3：实现小型 Transformer，在验证集选择配置，再完成固定的三个种子比较、测试条件评估和失败案例分析。

实际日期依据课程截止时间安排；尚未讲授的主题可能需要提前准备。可选的、只用训练数据拟合的 PCA/聚类用于无监督探索；GAN 和图模型不在核心范围内。交付内容包括代码、数据清单、模型、图表和结论。

代码与训练笔记本：[Colab notebook](https://colab.research.google.com/drive/18ovu8A84_mvgpCIa70q3txR5KSpV8SJf?usp=sharing)。

## 参考文献

文献编号与英文 proposal 一致；专有文献标题保留英文，避免产生不同文献的误解。

1. J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra. *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository, 2013. [DOI](https://doi.org/10.24432/C54S4K)。
2. D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones*. ESANN, pp. 437–442, 2013. [原论文](https://www.esann.org/sites/default/files/proceedings/legacy/es2013-84.pdf)。
3. F. J. Ordóñez and D. Roggen. *Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition*. Sensors, 16(1):115, 2016. [DOI](https://doi.org/10.3390/s16010115)。
4. N. Neverova, C. Wolf, G. W. Taylor, and F. Nebout. *ModDrop: Adaptive Multi-Modal Gesture Recognition*. IEEE TPAMI, 38(8):1692–1706, 2016. [DOI](https://doi.org/10.1109/TPAMI.2015.2461544)。
5. J.-H. Choi and J.-S. Lee. *EmbraceNet: A Robust Deep Learning Architecture for Multimodal Classification*. Information Fusion, 51:259–270, 2019. [DOI](https://doi.org/10.1016/j.inffus.2019.02.010)。
6. A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. *Attention Is All You Need*. Advances in Neural Information Processing Systems, vol. 30, 2017. [论文](https://arxiv.org/abs/1706.03762)。
7. S. Ek, F. Portet, and P. Lalanda. *Transformer-Based Models to Deal with Heterogeneous Environments in Human Activity Recognition*. Personal and Ubiquitous Computing, 27(6):2267–2280, 2023. [DOI](https://doi.org/10.1007/s00779-023-01776-3)。
