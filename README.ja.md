# Destripe

[English](README.md) | [简体中文](README.zh-CN.md) | 日本語

ImageGen のイラストで斜めに交差する縞を抑えます。

## インストール

[uv](https://docs.astral.sh/uv/) と Python 3.12 以上が必要です。

```sh
uv tool install git+https://github.com/Elypha/destripe
```

## 使い方

トリミングや拡大縮小をしていない元の PNG がおすすめです。

```sh
destripe a.png images/
destripe a.png -o result.png
destripe --strong images/ -o results/
```

通常モードではハイライトや陰影を保ちます。縞が残る場合は元画像に `--strong` をお試しください。

| 入力 | 通常 | `--strong` |
|---|---|---|
| `a.png` | `a.clean.png` | `a.strong.png` |
| `images/` | `images.clean/` | `images.strong/` |

- `-o` は入力が 1 つの場合だけ使えます。指定したファイル名やフォルダー名にモード名は付きません。
- 重複も含めて指定順に処理します。サブフォルダーは対象外です。
- 8 ビットの PNG、JPEG、WebP に対応します。出力は PNG です。既存のファイルは上書きしません。

プロジェクトのルートでは `uv tool install .` でインストールできます。直接実行するには `uv run clean.py a.png` を使います。

## 仕組み

周波数領域で右上がりと右下がりの縞を分けます。それぞれの強さを場所ごとに推定します。両方の推定値を足し、RGB の各チャンネルから同じ値を引きます。

通常モードでは、縞が色の境界や細かな陰影と重なる部分の補正を弱めます。
