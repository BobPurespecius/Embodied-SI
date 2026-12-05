# 从零训练一个小 GPT

这是《具身智能基础》第三次作业。我用 TinyStories 训练了一个 6 层 GPT，让它接着写英文故事，再拿同一个模型做垃圾短信分类。模型有约 1703 万个参数，最多读 256 个 token，训练从随机权重开始。

## 怎么跑

实验环境是 Python 3.11、PyTorch 2.11 和 CUDA 12.8。安装与机器匹配的 PyTorch 后，在仓库根目录执行：

```sh
python -m pip install -r requirements.txt
python smoke.py
python prepare.py
python pretrain.py --steps 916
python sms.py --init random --epochs 5
python sms.py --init pretrained --epochs 5
```

`smoke.py` 检查模型能否前向、反向计算，以及后面的 token 会不会影响前面的输出。`prepare.py` 下载并处理 [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) 和 [UCI 短信数据](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)。

916 步对应累计处理约 3000 万 token。先跑完短信对照，再做 1 亿 token 的续训：`sms.py --init pretrained` 读取的是当前的 `checkpoints/best.pt`。

要继续训练，先备份 3000 万 token 阶段的 `checkpoints/best.pt` 和 `checkpoints/last.pt`。运行 `python expand.py`，用生成的 `data/train_expanded.bin` 替换 `data/train.bin`（先备份原文件），再运行 `python pretrain.py --resume --steps 3052`。

训完可用 `python infer.py story "Once upon a time"` 试试续写，或用 `python infer.py sms "Free prize call now"` 试试分类。

## 跑出来什么

- 故事续写：同一独立测试集上，预训练从约 3000 万 token 续到约 1 亿 token，PPL 从 10.43 降到 6.68。
- 短信分类：随机初始化的 Macro-F1 是 97.03%，用 3000 万 token 的预训练权重初始化后是 97.95%。这组对照用的是 3000 万 token 的检查点。
