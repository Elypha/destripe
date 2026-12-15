# Destripe

[English](README.md) | 简体中文 | [日本語](README.ja.md)

减轻 ImageGen 插画中的交叉斜纹。

## 安装

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.12 或更高版本。

```sh
uv tool install git+https://github.com/Elypha/destripe
```

## 用法

建议先用原始 PNG 去纹，再裁剪或缩放。

```sh
destripe a.png images/
destripe a.png -o result.png
destripe --strong images/ -o results/
```

默认保护高光和阴影。斜纹仍明显时，可对原图使用 `--strong`。

| 输入 | 默认 | `--strong` |
|---|---|---|
| `a.png` | `a.clean.png` | `a.strong.png` |
| `images/` | `images.clean/` | `images.strong/` |

- `-o` 仅限单个输入。文件对应文件，目录对应目录。指定的路径不加后缀。
- 按输入顺序处理，不去重。目录只读当前一层。
- 支持 8 位 PNG、JPEG 和 WebP。统一输出 PNG，不覆盖已有文件。

在项目目录中，用 `uv tool install .` 本地安装，或用 `uv run clean.py a.png` 直接运行。

## 原理

先在频域中分离两组斜纹，再分别估计它们在各处的强度。合并两组估计后，从 RGB 三个通道等量扣除。

斜纹与色彩边界或细微阴影重合时，默认模式会减弱校正。
