# Colab 版本检查

目的：确认 Colab 上预装的 Python 和库的版本。我们的 `requirements.txt` 会按这个结果来定，这样 Colab（训练）、两台 Mac（本地调试）和 GCP（部署）用的是同一套版本。

## 步骤

1. 打开 https://colab.research.google.com ，用 Gmail 登录
2. 点 **New notebook**（新建笔记本）
3. 菜单 **Runtime → Change runtime type**，硬件选 **T4 GPU**，保存
4. 在第一个格子里粘贴下面的内容，按 Shift + Enter 运行

```python
!python --version
!pip list | grep -E "^(torch|transformers|tokenizers|numpy) "
!nvidia-smi --query-gpu=name,memory.total --format=csv
```

5. 把输出的文字全部复制，发回来

## 输出大概长这样（数字会不同）

```
Python 3.12.x
numpy          2.x.x
tokenizers     0.2x.x
torch          2.x.x+cu12x
transformers   4.5x.x
name, memory.total [MiB]
Tesla T4, 15360 MiB
```

## 说明

- 前两行命令查 Python 和四个库的版本
- 第三行查分到的显卡型号和显存，用来估算训练时 batch size 能开多大
- 如果第三行报错说找不到 `nvidia-smi`，说明第 3 步没选上 GPU，重新选一次再运行
