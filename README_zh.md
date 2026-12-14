# DEENet

本仓库是论文 **Gradient-guided edge-semantic fusion network for camouflaged
object detection** 的 PyTorch 参考实现。

作者顺序为李闯、师东菊、韩春雨，韩春雨为通讯作者。三人单位均为牡丹江医科大学卫生管理学院。

## 快速检查

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/smoke_test.sh
```

快速检查会运行结构、门控、指标和数据管线测试，并用合成数据完成一次训练和评估，不需要下载 COD 数据集。

## 正式训练

```bash
python train.py \
  --config configs/deenet_r50_eb4_352.json \
  --data-root /path/to/COD \
  --save-dir runs/deenet \
  --device auto
```

配置默认从训练集中确定性划出 10% 作为验证集。测试集不参与训练和模型选择。若没有验证加载器，代码只保存 `last.pth`，不会用测试分数生成 `best.pth`。

## 机制对照

```bash
python train.py ... --gate-mode constant --gate-value 0.5
python train.py ... --gate-mode permute
python train.py ... --gate-mode add --no-gradient-channel
```

三项对照分别检验常数门控、空间置换门控和去掉梯度输入通道后的效果，参数量保持不变。

## 复现边界

仓库不包含论文表格所对应的原始训练权重、100 轮日志和逐图预测。自动测试证明代码路径可运行，不等同于精确复现论文中的汇总指标。

代码采用 MIT 许可证。CAMO、COD10K、NC4K 及预训练主干权重继续遵循各自原始许可。

项目地址：<https://github.com/ZiQingCOD/DEENet>
