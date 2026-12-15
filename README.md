# kiminagi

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
