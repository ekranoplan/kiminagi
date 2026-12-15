# 開発メモ

## 対象と依存関係

RX 7800 XT 16 GiB × 2 で Unsloth Qwen4-35B-A3B UD-IQ4_XS の単一リクエストの生成速度を優先する。

- [Dockerfile](../Dockerfile) で ROCm 10.2.0 と llama.cpp のコミットを固定し、推論エンジン、CLI、両ベンチマークは C++20 でビルドする。llama.cpp と ggml は各プロジェクトの標準設定を使い、HIP の対象を gfx1101 に指定する。
- [compose.yaml](../compose.yaml) は Hugging Face のキャッシュから GGUF 2ファイルを個別に読み取り専用でマウントする。モデル更新時はリビジョンとファイル名を [README](../README.md) の取得手順と揃える。
- [推論処理](../src/engine.cpp) はモデル付属のチャットテンプレートに合わせて reasoning effort を off に設定する。

## 実装方針

- 約10.7 GiB の per_layer_token_embd はホストから必要な行だけ参照する。推論用の40層は連続した2区間に分け、GPU間での隠れ状態の受け渡しを1境界に抑える。
- 1層を約456 MiB と見積もり、起動時の空きVRAM差から分割位置を決める。llama.cpp の配置計算には MTP 用の1層と出力も含める。MTP生成は使用しない。
- Flash Attention とGPU側の greedy サンプリングを指定。モデルやバックエンドの更新時は、層数、テンプレート、GPU配置ログ、生成内容と速度を再確認する。

### GPU 間の転送と入力処理（25c8795）

Docker イメージで `GGML_CUDA_P2P=1` を設定した。固定版の [ggml 初期化処理](https://github.com/ggml-org/llama.cpp/blob/17cc84664dc95481dbd1dd3bf207a67a81261269/ggml/src/ggml-cuda/ggml-cuda.cu#L525-L541) は環境変数が存在すると、アクセス可能な GPU ペアについて明示的にピアアクセスを有効にする。HIP でも同じ変数を使う。比較のため明示設定を外す場合は `0` を設定しても有効になるため、次のように変数を削除する。

```sh
docker compose run --rm -T --entrypoint env kiminagi -u GGML_CUDA_P2P /opt/kiminagi/kiminagi '日本の首都は？' 32
```

RX 7800 XT 2台で双方向の hipDeviceCanAccessPeer と hipDeviceEnablePeerAccess の成功を確認した。8トークン生成のトレースでは、明示設定の有無にかかわらず Decode で GPU 0 から GPU 1 に毎ステップ32 KiB の hipMemcpyPeerAsync 呼び出しがあった。API 呼び出しだけでは物理的な転送経路を確定できない。

同じ29層 / 11層の配置で quick を設定ごとに3回実行した中央値を示す。先に256の2設定を比較し、続いて512を計測した。

| ピアアクセスの明示設定 | n_ubatch | Prefill ms | Decode tok/s |
|---|---:|---:|---:|
| なし | 256 | 208.45 | 73.27 |
| あり | 256 | 208.29 | 73.40 |
| あり | 512 | 202.35 | 74.01 |

明示設定だけの速度差は測定のばらつきの範囲内。マイクロバッチを512にすると403トークンの入力を一括処理できる。quick で GPU 1 の計算用バッファは541.39 MiB から1,092.06 MiB に増えた。quick と同じ入力で変更前後の冒頭160トークンの出力がバイト単位で一致した。

[変更前の軽量試験](../benchmark/log/20261215T131947Z-quick-2cffcd5-pMyGFK.csv) と [変更前の総合試験](../benchmark/log/20261215T132005Z-suite-2cffcd5-6ykSXn.csv) は 2cffcd5 の記録。[変更後の総合試験](../benchmark/log/20261215T133628Z-suite-25c8795-CgCMML.csv) では、入力5,939トークンの Prefill 中央値が2,507.30 ms から2,071.14 ms、23,739トークンでは10,921.50 ms から9,062.92 ms に短縮した。旧記録とは C++ 標準も異なるため、比較は構成全体の参考値とする。

### GPU最適化の参考資料

[RX 7800 XT の計算特性と測定手順](rdna3.md) を参照する。単一系列の Decode では量子化重みの読み出し量と復号処理、長文の Prefill では行列積の WMMA 利用と入力の再利用を優先して調べる。gfx1101 の生成命令、VGPR 使用量、LDS 使用量を確認し、カーネル単体の速度と2台での推論速度を分けて評価する。演算の変更時は出力精度も比較する。

## 計測と比較

[quick](../benchmark/quick.cpp) は変更ごとの確認、[suite](../benchmark/suite.cpp) は5条件を各3回測る比較試験に使う。[共通プロンプト](../benchmark/prompts.h) には規則的な英語のレコードを加えている。2cffcd5 から入力と最大生成数を約10倍にした。quick と short は同じプロンプトを使う。コンテキストは CLI と quick が4,096、suite が28,672。

ベンチマークではモデルを1回ロードし、最大8トークンのウォームアップ後、各試験の前に推論状態を初期化する。最初のトークンは prefill_ms に含む。decode_steps はその後の実行回数で、終了トークンに達すると早く終了する。CLI の計測には初回のグラフ構築や本文の出力処理も含む。比較時は入力、生成上限、GPUの使用状況を揃える。

## 変更とログの管理

- origin は <https://github.com/ekranoplan/kiminagi.git>。変更は作業単位でコミットする。利用方法と性能の変更は README、実装上の判断はこのメモに反映する。
- [実行スクリプト](../benchmark/run) は CSV の名前に UTC 開始日時、種別、Git リビジョン、重複防止用の文字列を含める。未コミットのビルド対象変更は dirty、実行失敗は末尾の .failed で区別する。ビルドとGPU診断は標準エラーに出す。
- 日常の計測ログはローカルに蓄積する。README やこのメモから参照する基準値だけを `git add -f benchmark/log/対象ファイル名` で追加する。新しい生成物を導入するときは [.gitignore](../.gitignore) も見直す。

### 2026-12-15 初回実測（旧条件）

RX 7800 XT 2台、起動時空き 15704 / 8076 MiB、29層 / 11層。実装は 7b79202 に収録。[初回 suite](../benchmark/log/20261215T131324Z-suite-81ccfe8-dirty-first.csv) の中央値を示す。

| 条件 | 入力トークン | prefill ms | decode tok/s |
|---|---:|---:|---:|
| short | 41 | 58.47 | 73.83 |
| japanese | 41 | 58.42 | 74.22 |
| code | 35 | 57.17 | 74.15 |
| medium | 591 | 286.74 | 73.38 |
| long | 2331 | 985.67 | 72.34 |

## 2026-12-15　gfx1101 の単一系列 Decode

比較元は `8c539cd`。モデル、llama.cpp、ROCm、greedy、層分割（29＋11）は固定。開始時の空きは GPU 0 が15,704 MiB、GPU 1 が8,076 MiB。以下は候補選別時の quick 単発値で、最終比較には別途 suite を使用した。

- `07d7993` では K=512 の Q8_0 と K=256 の Q6_K の行列ベクトル積で、空の wave を減らして75.32 tok/s。大きい K の個別テンプレート化は75.36で見送った。
- `05d2384` では HC のスケーリング、SiLU、Q8_1 変換を統合（78.57）。全プールが選択対象のときに QSA の順位計算を省略（82.24）。後続の疎な Attention に必要なキーの更新は継続する。共有 expert のゲート演算と RMS 正規化後の変換領域の再利用まで含めて84.89。
- `d4859e0` では HC_PRE 出力と同時に Q8_1 を生成し、複数の射影で再利用（87.65）。HC の Q6_K 射影を16レーンで処理（88.95）。共有ゲートと射影の試作で積和の縮約により logits に差が出た。射影の試作では greedy の選択も変わったため、中間結果をレジスタに確定させて元の丸め順を保った。
- QSA の省略は単一系列の因果 Attention かつ1トークンの処理に限定した。グラフ変更後、長い入力を処理すると KV 長に応じた再確保で23,739トークンの Prefill が約13秒に延びた。コンテキスト再利用時に複数バッチが必要なら、計測開始後に512出力分の作業領域をまとめて予約し約9.1秒に戻した。1出力分の予約では約12.6秒かかった。
- 疎なキーの読み出しをベクトル化するとカーネルは約27.5から26.3 µs になったが、長文 Decode は変更前73.54・73.68、変更後73.77・73.72 tok/s で差が小さく見送った。SDMA 無効化、HIP のカーネル引数設定、グラフ分割幅の変更も改善しなかった。

### 回帰試験の再現

変更前のイメージを保存してから候補をビルドする。両方とも上記の固定版 llama.cpp と同じ ABI が必要。比較用ドライバは候補側の engine.o とリンクし、両イメージの共有ライブラリに対して同じ処理を実行する。CLI 自体は別途 [最適化手順](INFERENCE_OPTIMIZATION.md) の cmp で確認する。

```sh
docker tag kiminagi kiminagi:before
# 変更後
docker compose build
./benchmark/verify kiminagi:before kiminagi
```

`8b8de15` の検証で日本語 CLI の標準出力は一致。検証用ドライバでは次の両方がバイト単位で一致した。変更前の engine.o 相当の処理で事前に保存したデータとも SHA-256 が一致した。

- 全語彙の float32 logits は GPU サンプラーを外して取得。suite 1周の各ケース、ウォームアップ、早期終了、入力511〜513・2,047〜2,049の13件で各最大8回、計98回（97,341,440バイト）。最大絶対誤差は0。
- 通常の GPU greedy のトークン ID は suite 1周、ウォームアップ、早期終了、入力511〜513の計7,194個。生成上限と早期終了の両方を含む。速度用の実行ファイルには検証用のフックを含めていない。

### 最終比較と残る制約

[変更前](../benchmark/log/20261215T141521Z-suite-baseline-8c539cd-G5mVTH.csv) と [採用版](../benchmark/log/20261215T143847Z-suite-8b8de15-QZPDSQ.csv) の各3回の中央値。どちらも全15件が上限に到達。各行の Prefill と Decode ステップ数÷速度を合計すると331.30秒から288.84秒に短縮した。ビルドやロードは含まない。

| 条件 | Decode 前 → 後（tok/s） | Prefill 前 → 後（ms） |
|---|---:|---:|
| short | 73.83 → 89.24 | 208.98 → 210.41 |
| japanese | 73.41 → 88.82 | 207.87 → 209.20 |
| code | 73.23 → 86.87 | 185.47 → 186.55 |
| medium | 70.14 → 80.01 | 2075.43 → 2154.90 |
| long | 65.93 → 73.99 | 9075.93 → 9179.86 |

Prefill は全条件で増えた。生成が短い場合はこの負担が勝つ可能性がある。グラフ切り替え時の再確保も残る。マイクロバッチ768の追加実験では、medium の最初の選択は同じ ID 16 でも logits の最大絶対差が3.134、ゼロ以外の基準値に対する最大相対差が約4.59×10⁵になったため512を維持した。

suite の起動時の計算バッファは GPU 0／1 の順に220.20／1101.47 MiB（変更前220.20／1107.00）。試験中225回、約1秒間隔で sysfs から観測した VRAM 使用量の最大は15,032／15,390 MiB。デバイス全体の値で、瞬間ピークは未確認。

短文 CLI 64トークンを rocprofv3 の kernel trace で再計測。起動数は133,090から98,261に減少。後半のカーネル実行時間のうち Q5_K の射影が11.8%、主要な Q8_0 行列ベクトル積が9.7%、IQ4_XS の expert が9.5%、Q6_K の出力射影が8.6%。出力射影は約417 MBを中央値699 µsで処理し、重み換算で約597 GB/s。単体では [公称帯域](rdna3.md) 624 GB/s に近い。キャッシュを含むため実 DRAM 帯域の測定値とは異なる。

GGUF の重みを expert は8/256、埋め込みと追加予測層を除外して集計すると約2.66 GB/トークン。単一系列の層分割では両 GPU が順番に計算するため、1枚分の帯域で割った約235 tok/s が重み読み出しだけの参考値になる。KV、活性値、依存待ち、キャッシュを含まない。次に調べるなら IQ4_XS の読み出しと復号の重なり、長文での Attention とグラフ再確保の時間を個別に測る。演算順を変える候補は同じ回帰試験で再検証する。

## 第三者ライセンス

[licenses/](../licenses/) は kiminagi が利用・改変している第三者コードの表示を収録する。kiminagi 独自部分へのライセンス指定は含まない。パッチを配布するときも表示を添える。

| 表示 | 対象と出典 |
|---|---|
| [llama.cpp.txt](../licenses/llama.cpp.txt) | llama.cpp と ggml、パッチ内の上流由来コード。[固定版の MIT 原文](https://github.com/ggml-org/llama.cpp/blob/17cc84664dc95481dbd1dd3bf207a67a81261269/LICENSE) |
| [YaRN.txt](../licenses/YaRN.txt) | ggml の CPU と HIP の YaRN 実装。固定版の ggml/src/ggml-cpu/ops.cpp と ggml/src/ggml-cuda/rope.cu にある帰属表示と MIT 条文 |
| [llamafile-sgemm.txt](../licenses/llamafile-sgemm.txt) | CPU バックエンドの ggml/src/ggml-cpu/llamafile/sgemm.cpp 冒頭の Mozilla Foundation の許諾文 |

Dockerfile はビルドした llama.cpp の LICENSE と収録した本文を cmp で照合する。固定コミット更新時は個別の帰属表示や追加依存も点検する。実行用イメージでの確認方法は以下の通り。

```sh
docker run --rm --entrypoint sh kiminagi -c 'cat /usr/share/doc/kiminagi/licenses/*.txt'
```

ROCm のベースイメージが含む表示（/opt/rocm/core-10.2/share/doc/ 等）は保持する。GGUF は実行時に読み取り専用でマウントし、イメージには含めない。ベースイメージやモデルを再配布する場合はそれぞれの配布条件を別途確認する。
