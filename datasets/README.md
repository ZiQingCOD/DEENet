# `code/datasets` 数据管线说明

纯 **numpy + Pillow** 实现，不依赖 `cv2` / `scipy` / `torchvision`。
`import` 阶段不强依赖 `torch`：未安装 torch 时数据集仍可枚举、可返回 numpy 数组
（仅自检/调试用），安装 torch 后自动返回 `FloatTensor`。

## 1. 官方目录结构

| 数据集 | 目录结构 | 图像/掩码配对 | 数量 |
| --- | --- | --- | --- |
| CAMO | `CAMO/{Imgs,GT}/{Train,Test}` | `Imgs/Train/*.jpg ↔ GT/Train/*.png`，`Imgs/Test/*.jpg ↔ GT/Test/*.png` | 1000 / 250 |
| COD10K | `COD10K/{Imgs,GT}/{Train,Test}` | 同上 | 3040 / 2026 |
| NC4K | `NC4K/{Imgs,GT}` | `Imgs/*.jpg ↔ GT/*.png`（无 Train/Test 子目录） | 0 / 4121 |

原始数据**没有边缘标注**，`Edge` 目录若不存在则由掩码现算（见 §4）。

`DATASET_LAYOUTS`（`datasets/__init__.py` 导出）以字典形式记录了上述结构，可直接
用于生成文档或做布局校验。

## 2. 支持的全部布局模式

| 模式 | 图像目录 | 掩码目录 |
| --- | --- | --- |
| A（CAMO / COD10K） | `root/Imgs/<split>` | `root/GT/<split>` |
| B（NC4K） | `root/Imgs` | `root/GT` |
| C | `root/<split>/Imgs` | `root/<split>/GT` |
| D | `root/<split>` | `root/<split>/GT` |
| E | `root` | `root/GT` |

* `split` 支持 `train` / `test` / `val` 及等价写法（`Train`、`Tr`、`TR`、`test`、`Te` …）。
* 目录名大小写不敏感：`Imgs` / `imgs` / `Images` / `JPEGImages`，`GT` / `gt` / `Masks` / `Annotations`。
* 预计算边缘按优先级查找：`root/Edge/<split>` → `root/Edge` → `root/<split>/Edge` →
  与图像目录同级的 `Edge`。

## 3. 用法

```python
from datasets import (
    build_train_loader,
    build_train_validation_loaders,
    build_test_loaders,
)

# 训练：COD10K-Train + CAMO-Train 联合训练（ConcatDataset）
loader = build_train_loader(
    "/data/COD/COD10K",
    size=352, batch_size=12, num_workers=8, augment=True,
    extra_roots=["/data/COD/CAMO"],       # 合并后 len(loader.dataset) = 3040 + 1000
)
for batch in loader:
    image, mask, edge, name = batch["image"], batch["mask"], batch["edge"], batch["name"]
    # image: [B,3,352,352] 已归一化；mask/edge: [B,1,352,352] ∈{0,1}

# 仅从训练源划出无泄漏验证集（图像不参与训练）
train_loader, val_loader = build_train_validation_loaders(
    "/data/COD/COD10K",
    size=352,
    batch_size=12,
    num_workers=8,
    extra_roots=["/data/COD/CAMO"],
    validation_fraction=0.1,
    validation_seed=42,
)

# 测试：键名小写，返回键名为大写；目录不存在时跳过并 warning
loaders = build_test_loaders(
    {"cam": {"root": "/data/COD/CAMO", "split": "Test"},
     "cod10k": {"root": "/data/COD/COD10K", "split": "Test"},
     "nc4k": {"root": "/data/COD/NC4K", "split": "Test"}},
    num_workers=4, size=352,
)   # -> {'CAMO': DataLoader, 'COD10K': DataLoader, 'NC4K': DataLoader}
```

`CODDataset(root, split='train', size=352, augment=False, edge_dir=None, mean=..., std=..., max_items=None)`
返回 `{'image': FloatTensor[3,H,W], 'mask': FloatTensor[1,H,W]∈{0,1},
'edge': FloatTensor[1,H,W]∈{0,1}, 'name': str}`；`size=None` 保持原分辨率。

`build_train_validation_loaders` 用图像名的稳定哈希划分训练/验证索引。两组索引不相交，
验证集不做数据增强，也不会读取任何 `test` 目录。正式训练默认启用这一划分。

## 4. 边缘真值生成

```python
from datasets import build_edge_from_mask
edge = build_edge_from_mask(mask, kernel_size=3, refine=False)
```

* 默认 `dilate(mask) − erode(mask)`（方形结构元，`kernel_size=3` → 约 2px 宽的闭合边缘），
  与 EGM 一类 COD 方法中 `cv2.dilate - cv2.erode` 的口径一致；
* `refine=True` 追加 Zhang-Suen 细化，输出 1px 轮廓（对边缘响应做非极大抑制）；
* 输入 `H×W` 的 0/255 掩码，输出同尺寸 `uint8` {0,255}；全 0 掩码返回全 0。

训练时 image / mask / edge 三者**同步**做水平翻转、垂直翻转、±10° 旋转与随机缩放裁剪
（`scale ∈ [0.7,1.0]`、`ratio ∈ [0.9,1.1]`，裁剪后 resize 到 `size`）；颜色抖动
（亮度/对比度/饱和度 ∈ [0.7,1.3]）只作用于图像。测试阶段直接 resize 到 `size`。

## 5. 自检

```bash
cd code
# 生成合成数据并自检（打印 shape / dtype / 取值范围，无 torch 也可跑）
python -m datasets.cod_dataset --root /tmp/fake_cod --make-fake --self-test

# 对真实数据集自检
python -m datasets.cod_dataset --root /data/COD/CAMO --self-test --split test
```

自检会打印每个 split 解析到的配对数量、前 3 组 `(image, mask, edge)` 路径，以及
`image/mask/edge` 的 `shape`、`dtype`、`min/max/mean` 和形状/取值域断言结果。
