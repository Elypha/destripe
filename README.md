# Destripe

English | [简体中文](README.zh-CN.md) | [日本語](README.ja.md)

Reduce diagonal crosshatching in ImageGen illustrations.

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.

```sh
uv tool install git+https://github.com/Elypha/destripe
```

## Usage

For best results, start with the full-size, uncropped PNG.

```sh
destripe a.png images/
destripe a.png -o result.png
destripe --strong images/ -o results/
```

The default mode protects highlights and shading. If stripes remain, try `--strong` on the original.

| Input | Default | `--strong` |
|---|---|---|
| `a.png` | `a.clean.png` | `a.strong.png` |
| `images/` | `images.clean/` | `images.strong/` |

- Use `-o` with one input only. Specify the exact output file or folder.
- Destripe processes inputs in order, including repeats. It skips subfolders.
- Input can be 8-bit PNG, JPEG or WebP. Output is always PNG. Existing files are never overwritten.

From a local checkout, install with `uv tool install .` or run directly with `uv run clean.py a.png`.

## How it works

A frequency filter separates the two diagonal patterns. Destripe estimates the local strength of each pattern. It subtracts the same correction from all three RGB channels.

The default mode reduces the correction where stripes follow colour edges or subtle shading.
