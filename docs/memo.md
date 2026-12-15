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
