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

RX 7800 XT 2台、ROCm 10.2.0 での単一リクエストの実測値です。軽量試験は入力403トークン、生成640トークンで中央値 **109.76 tok/s** でした（[1回目](benchmark/log/20261216T164100Z-quick-a9f2625-ttqxJh.csv)、[2回目](benchmark/log/20261216T164111Z-quick-a9f2625-u2TitY.csv)、[3回目](benchmark/log/20261216T164121Z-quick-a9f2625-Etkk5N.csv)）。

[総合試験](benchmark/log/20261216T163702Z-suite-a9f2625-29fpV8.csv) の時間と速度は各3回の中央値です。全15件で指定した上限まで生成しました。[変更前](benchmark/log/20261216T150215Z-suite-d41cec8-VGkKuj.csv)と比べ、生成速度は5条件で9.02〜12.91%向上し、入力処理時間は8.68〜12.19%短縮しました。

| 条件 | 入力トークン数 | 生成トークン数 | 入力処理（ms） | 生成速度（tok/s） |
|---|---:|---:|---:|---:|
| 数列（short） | 403 | 640 | 186.36 | 109.89 |
| 日本語（japanese） | 392 | 1,280 | 186.72 | 109.55 |
| Python（code） | 332 | 2,560 | 166.47 | 107.18 |
| 中程度の入力（medium） | 5,939 | 1,280 | 1,873.78 | 102.71 |
| 長文入力（long） | 23,739 | 1,280 | 8,118.57 | 99.43 |

入力処理時間（Prefill）は入力処理の開始から最初のトークンを選ぶまで、生成速度（Decode）は2トークン目以降の毎秒の処理数です。モデルのロード、ウォームアップ、トークン化、回答の表示は計測に含めていません。

[CLI の起動試験](benchmark/log/20261216T163058Z-startup-a9f2625.csv)では、Docker Compose の起動から最初の出力までの中央値が3.855秒から3.686秒に短縮しました。日本語入力39トークン、最大生成256トークンで、ファイルキャッシュを保持し、各版を新規プロセスで5回ずつ実行しました。

[開発メモ](docs/memo.md#正確性の回帰試験)に数値検証の結果、[最適化手順](docs/INFERENCE_OPTIMIZATION.md#5-変更ごとに正確性と速度を検証する)に回帰試験と起動試験の実行方法を記載しています。
