# kiminagi

AMD Radeon RX 7800 XT（16 GiB）2台で Unsloth Qwen4-35B-A3B UD-IQ4_XS を実行する Docker 用の推論エンジンです。

## 利用方法

### 準備

Linux 環境に amdgpu ドライバ、Docker Engine、Docker Compose、Hugging Face CLI（`hf`）を用意してください。Docker から `/dev/kfd`、`/dev/dri/renderD128`、`/dev/dri/renderD129` にアクセスできる必要があります。

リポジトリ直下で[モデル](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)の分割ファイル2つを取得し、イメージをビルドします。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --include 'UD-IQ4_XS/*.gguf'
docker compose build
```

取得済みのモデルが別の場所にある場合は、ダウンロードを省略し、両方の GGUF ファイルが入ったディレクトリを絶対パスで指定してください。

```sh
export MODEL_DIR=/path/to/UD-IQ4_XS
```

### 推論

```sh
docker compose run --rm kiminagi '日本の首都を一語で答えてください。' 32
```

第1引数にプロンプト、第2引数に最大生成トークン数を指定します。第2引数の既定値は128です。チャット形式に変換した入力と最大生成数の合計は4,096トークン以内に収めてください。回答は標準出力、GPUの配置と処理速度は標準エラーに出ます。

### ベンチマーク

```sh
./benchmark/run quick  # 数列生成を1回測定
./benchmark/run suite  # 5条件を各3回測定
```

どちらも自動でビルドし、実行1回につき1つの CSV を `benchmark/log/` に保存します。総合試験では通常の推論より長い入力も測定できます。

## 性能

RX 7800 XT 2台、ROCm 10.2.0 での単一リクエストの実測値です。[軽量試験](benchmark/log/20261215T143834Z-quick-8b8de15-8NRM9h.csv) は入力403トークン、生成640トークンで **88.99 tok/s** でした。

[総合試験](benchmark/log/20261215T143847Z-suite-8b8de15-QZPDSQ.csv) の時間と速度は各3回の中央値です。全15件で指定した上限まで生成しました。

| 条件 | 入力トークン数 | 生成トークン数 | 初回トークンまで（ms） | 生成速度（tok/s） |
|---|---:|---:|---:|---:|
| 数列（short） | 403 | 640 | 210.41 | 89.24 |
| 日本語（japanese） | 392 | 1,280 | 209.20 | 88.82 |
| Python（code） | 332 | 2,560 | 186.55 | 86.87 |
| 中程度の入力（medium） | 5,939 | 1,280 | 2,154.90 | 80.01 |
| 長文入力（long） | 23,739 | 1,280 | 9,179.86 | 73.99 |

初回トークンまでの時間（Prefill）は入力処理の開始から最初のトークンを選ぶまで、生成速度（Decode）は2トークン目以降の毎秒の処理数です。モデルのロード、ウォームアップ、トークン化、回答の表示は計測に含めていません。
