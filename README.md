# kiminagi

RX 7800 XT 16 GiB × 2 で Unsloth Qwen4-35B-A3B UD-IQ4_XS の単一リクエスト生成速度を優先する。C++17 と llama.cpp の HIP バックエンドを使用。Dockerfile で ROCm 10.2.0 と llama.cpp のコミットを固定し、gfx1101 向けにビルドする。

## 準備

Linux の amdgpu ドライバ、Docker Engine と Compose、/dev/kfd、/dev/dri/renderD128 と renderD129 が必要。モデルは [Unsloth の配布先](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) の GGUF 2ファイルを使う。Compose は Hugging Face のキャッシュから個別に読み取り専用でマウントする。

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF --revision 3260a77d6f04ad2a5b227b1915b6a1d148140fad --include 'UD-IQ4_XS/*.gguf'
docker compose build
```

別の保存先を使う場合は、2ファイルを直接含むディレクトリを MODEL_DIR に絶対パスで指定する。
