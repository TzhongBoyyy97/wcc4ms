# WCC4MS 官方 PyTorch 代码

[English](README.md)

本仓库是论文 **Wavelet-Driven Cross-Domain Consistency for Mixed-Supervised
3D Tumor Segmentation** 的官方 PyTorch 实现，包含 WCC4MS 模型、KernelWave、
混合监督训练流程、评估协议和推理工具。

## 已实现内容

- 可微分、无额外小波依赖的 3D Haar 两级分解与重建；
- 将所有高频子带分别乘以 `1/delta` 和 `delta`，生成平滑/锐化双视图；
- 双视图共享权重的 3D U-Net；
- mask 样本的 Dice 分割监督、mask/box 样本的辅助 3D 检测监督；
- 分割输出及检测输出的跨视图 KL 一致性；
- 非对抗式域分类正则项；
- 期望比例为 1:2 的 mask/box 混合采样、AMP、余弦退火、断点续训和双卡训练；
- 论文所述的候选病灶中心裁剪、DSC 与考虑物理间距的 HD95。

## 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

论文使用 PyTorch 2.1.1 和两张 24 GB RTX 4090。默认 `96^3` patch 和 batch size 8
显存开销较大，小显存 GPU 可减小 `batch_size` 或 `base_channels`。

## 数据清单

每个病灶候选对应 CSV 中的一行：

```csv
case_id,image,label_type,annotation,domain,spacing_z,spacing_y,spacing_x
lidc_0001,/data/lidc/image.npy,mask,/data/lidc/mask.npy,0,1.0,0.7,0.7
pn9_0001,/data/pn9/image.npy,box,"40,42,38,58,61,60",3,1.0,0.7,0.7
```

- `mask` 行的 `annotation` 是与 CT 同尺寸的二值掩膜；
- `box` 行使用体素坐标 `z1,y1,x1,z2,y2,x2`，右下角为开区间；
- `domain` 是从 0 开始的数据集编号，必须小于 `model.num_domains`；
- 间距用于计算毫米单位 HD95，省略时默认为 1；
- `.npy/.npz` 默认轴顺序为 `(Z,Y,X)`；NIfTI 会自动从 `(X,Y,Z)` 转为 `(Z,Y,X)`；
- 训练/测试应先按患者划分，再生成病灶行，避免数据泄漏；PN9 只放入训练清单。

程序会根据 mask 或 box 自动确定病灶中心，裁剪并填充成 `96 x 96 x 96`。

## 训练、评估与推理

修改 `configs/wcc4ms_unet.yaml` 后执行：

```bash
wcc4ms-train --config configs/wcc4ms_unet.yaml
```

双卡训练：

```bash
torchrun --standalone --nproc_per_node=2 \
  -m wcc4ms.train --config configs/wcc4ms_unet.yaml
```

评估：

```bash
wcc4ms-evaluate \
  --config configs/wcc4ms_unet.yaml \
  --checkpoint runs/wcc4ms_unet/best.pt \
  --manifest /data/lidc/test.csv
```

对已定位候选进行推理：

```bash
wcc4ms-predict \
  --config configs/wcc4ms_unet.yaml \
  --checkpoint runs/wcc4ms_unet/best.pt \
  --input /data/case.npy \
  --center 120 256 256 \
  --output prediction.npy \
  --restore-full-volume
```

## 与论文一致的默认超参数

- Haar 层级 2，增益 `delta=4`；
- mask:box 采样比例期望值 1:2；
- patch `96^3`，batch size 8，训练 80 epoch；
- SGD：学习率 0.01、momentum 0.9、weight decay `1e-4`，余弦退火；
- 损失权重 `(Dice, detection, KL, domain)=(1,1,0.5,0.1)`。

官方实现采用 base width 16 的五尺度 InstanceNorm 3D U-Net、FCOS 风格中心网格
检测头，以及 `[-1000,400]` HU 强度窗。平滑和锐化视图共享网络权重，默认使用论文
公式中的方向性 KL。上述设置均集中在配置和对应源码中，便于训练、消融与扩展。

获得论文表格结果时，请配合官方患者级划分、标注转换、预处理设置和随机种子使用默认配置。

## 测试

```bash
pytest
```

测试覆盖 Haar 完美重建、奇数尺寸裁剪、梯度传播、mask/box 路由、完整前向及反向传播。

代码采用 MIT 许可证，仅供研究使用，不构成医疗器械或临床建议。
