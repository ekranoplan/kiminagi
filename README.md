# kiminagi

リモート origin は <https://github.com/ekranoplan/kiminagi.git>。

RX 7800 XT 16 GiB × 2 で Unsloth Qwen4-35B-A3B UD-IQ4_XS の単一リクエスト生成速度を優先する。C++17 と llama.cpp の HIP バックエンドを使用。Dockerfile で ROCm 10.2.0 と llama.cpp のコミットを固定し、gfx1101 向けにビルドする。

## 準備

Linux の amdgpu ドライバ、Docker Engine と Compose、/dev/kfd、/dev/dri/renderD128 と renderD129 が必要。モデルは [Unsloth の配布先](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) の GGUF 2ファイルを使う。Compose は Hugging Face のキャッシュから個別に読み取り専用でマウントする。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --include 'UD-IQ4_XS/*.gguf'
docker compose build
```

別の保存先を使う場合は、2ファイルを直接含むディレクトリを MODEL_DIR に絶対パスで指定する。

## 実行と計測

```sh
docker compose run --rm kiminagi '日本の首都を一語で答えてください。' 32
docker compose run --rm kiminagi '1から100までの整数を順番にカンマ区切りで書いてください。' 128
```

第2引数は最大生成トークン数（既定128）。入力は1件で、チャット形式に変換した入力と生成の合計は4096トークン以内。モデル付属テンプレートの reasoning effort off に合わせ、greedy で生成する。標準出力に本文、標準エラーに配置と速度を出す。prefill は最初のトークン選択まで、decode はその後の生成ステップ数を経過秒数で割った値。ロード時間を除き、初回のグラフ構築と出力処理を含む。比較時は同じ入力、上限、GPU使用状況で測る。

## 実装方針

- 約10.7 GiB の per_layer_token_embd はホストから必要な行だけ参照する。推論用の40層は連続した2区間に分け、GPU間での隠れ状態の受け渡しを1境界に抑える。
- 1層を約456 MiB と見積もり、起動時の空きVRAM差から分割位置を決める。llama.cpp の配置計算には MTP 用の1層と出力も含める。MTP生成は使用しない。
- Flash Attention とGPU側の greedy サンプリングを指定。モデルやバックエンドの更新時は、層数、テンプレート、GPU配置ログ、生成内容と速度を再確認する。
- 変更は作業単位で Git にコミットし、実行条件や実測結果の変更はこの README に反映する。

### GPU最適化の参考資料

[RX 7800 XT の計算特性と測定手順](docs/rdna3.md) を参照する。単一系列の Decode では量子化重みの読み出し量と復号処理、長文の Prefill では行列積の WMMA 利用と入力の再利用を優先して調べる。gfx1101 の生成命令、VGPR 使用量、LDS 使用量を確認し、カーネル単体の速度と2台での推論速度を分けて評価する。演算の変更時は出力精度も比較する。

## ベンチマーク

リポジトリ直下で次のどちらかを実行する。変更後のビルドは自動で行う。

```sh
./benchmark/run quick
./benchmark/run suite
```

- quick は数列の生成を最大640トークン測る。変更ごとの速度確認に使う。
- suite は数列、日本語の説明、Pythonコード、中程度の入力、長い入力の5条件を順番に3周する。条件ごとに3回の中央値を比較する。
- どちらもモデルを1回ロードし、最初の8トークンのウォームアップを除外する。毎回推論状態をクリアし、トークン化、本文の表示、モデルのロードは計測に含めない。最初のトークンは prefill_ms に含む。decode_steps はその後の実行回数で、終了トークンに達すると早く終了する。
- benchmark/log/ に1起動につき1つの CSV を保存する。ファイル名はUTC開始日時、種別、Gitリビジョン、重複防止用の文字列を含む。未コミットのビルド対象変更は dirty、実行失敗は末尾の .failed で区別する。標準エラーのビルド・GPU診断は画面に出す。

日常の計測ログはローカルに蓄積し、Git には README から参照する基準値の CSV だけを `git add -f benchmark/log/対象ファイル名` で追加する。新しい生成物を導入するときは .gitignore も見直す。

### 拡大後の条件（2cffcd5 以降）

入力と最大生成数を従来の約10倍にした。入力には規則的な英語のレコードを加えた。quick と short は同一のプロンプトを使う。ウォームアップは従来通り最大8トークン。suite のみコンテキストを28,672に拡大し、通常の CLI と quick は4,096を維持する。

| 条件 | 入力トークン | 最大生成トークン |
|---|---:|---:|
| quick / short | 403 | 640 |
| japanese | 392 | 1,280 |
| code | 332 | 2,560 |
| medium | 5,939 | 1,280 |
| long | 23,739 | 1,280 |

[拡大後の quick](benchmark/log/20261215T131947Z-quick-2cffcd5-pMyGFK.csv) は 72.66 tok/s。

[拡大後の suite](benchmark/log/20261215T132005Z-suite-2cffcd5-6ykSXn.csv) は全15件が生成上限に到達した。以下は各3回の中央値。

| 条件 | prefill ms | decode tok/s |
|---|---:|---:|
| short | 214.13 | 74.07 |
| japanese | 213.09 | 73.76 |
| code | 192.20 | 73.44 |
| medium | 2507.30 | 70.60 |
| long | 10921.50 | 65.92 |

### 2026-12-15 初回実測（旧条件）

RX 7800 XT 2台、起動時空き 15704 / 8076 MiB、29層 / 11層。実装は 7b79202 に収録。[初回 suite](benchmark/log/20261215T131324Z-suite-81ccfe8-dirty-first.csv) の中央値を示す。

| 条件 | 入力トークン | prefill ms | decode tok/s |
|---|---:|---:|---:|
| short | 41 | 58.47 | 73.83 |
| japanese | 41 | 58.42 | 74.22 |
| code | 35 | 57.17 | 74.15 |
| medium | 591 | 286.74 | 73.38 |
| long | 2331 | 985.67 | 72.34 |
