# APS360：手机传感器活动识别

项目研究传感器缺失时的六类活动识别。主实验用同一个 96 维 CNN–Transformer 比较两种训练方式：只用完整信号，或加入单传感器缺失样本。两组使用相同受试者划分、初始化和训练步数；MLP、CNN 和 CNN–GRU 是架构对照。

- [最新执行方案和待办](project_选题与跟进.md)：数据划分、15 次核心训练、指标、MotionSense 扩充计划与已核验事实。
- [原英文 proposal](proposal.pdf) · [LaTeX 源码](project_proposal.tex) · [中文对照](project_proposal_中文对照.md)：保留为原方案，模型配置以最新执行方案为准。
- [课程指南](project%20guidelines.pdf) · [Proposal rubric](project%20proposal%20rubric.pdf)：课程原始材料。

## 在 Windows 本地开始

克隆仓库后，在它的根目录打开 PowerShell：

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

按照 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 选择适用于 Windows 和 NVIDIA 显卡的 CUDA 版本。安装后验证本地环境能看到独显：

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
```

训练代码还未编写。开始时先实现受试者划分、训练集标准化和三种传感器状态，再跑通 MLP 基线，最后实现配对 Transformer 实验。数据可从 [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) 和 [MotionSense](https://github.com/mmalekzadeh/motion-sense) 下载。将原始数据放在 `data/`，运行产物放在 `runs/`；它们和本地虚拟环境都已设置为 Git 忽略项。
