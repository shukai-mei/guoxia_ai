#!/usr/bin/env bash
# 下载 bge-small-zh-v1.5 ONNX 模型与分词器到本地 models 目录（模型文件不入库）。
# 来源为 Xenova 对 BAAI 原权重导出的 fp32 ONNX；hf-mirror.com 优先，官方站回退。
# 可用 EMBEDDING_MODEL_DIR 覆盖目标目录（须与运行时 EMBEDDING_MODEL_DIR 一致），
# 可用 HF_ENDPOINT 覆盖镜像地址（例如内网代理）。
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL_DIR="${EMBEDDING_MODEL_DIR:-$REPO_ROOT/models/bge-small-zh-v1.5}"
REPO="Xenova/bge-small-zh-v1.5"

MODEL_ONNX_SHA256="69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a"
TOKENIZER_SHA256="48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26"

mkdir -p "$MODEL_DIR"

fetch() { # $1=远端相对路径 $2=本地文件名 $3=期望 sha256
  local remote="$1"
  local local_name="$2"
  local sha="$3"
  local target="$MODEL_DIR/$local_name"
  local base=""
  local ok=0
  if [ -f "$target" ] && [ "$(shasum -a 256 "$target" | cut -d' ' -f1)" = "$sha" ]; then
    echo "已存在且校验通过: $target"
    return 0
  fi
  for base in "${HF_ENDPOINT:-https://hf-mirror.com}" "https://huggingface.co"; do
    echo "下载 ${base}/${REPO}/resolve/main/${remote}"
    if curl -fL --retry 3 -o "$target" "${base}/${REPO}/resolve/main/${remote}"; then
      ok=1
      break
    fi
  done
  [ "$ok" = 1 ] || { echo "下载失败: $remote" >&2; return 1; }
  actual="$(shasum -a 256 "$target" | cut -d' ' -f1)"
  [ "$actual" = "$sha" ] || { echo "sha256 校验失败: $target (期望 $sha，实际 $actual)" >&2; return 1; }
  echo "校验通过: $target"
}

fetch "onnx/model.onnx" "model.onnx" "$MODEL_ONNX_SHA256"
fetch "tokenizer.json" "tokenizer.json" "$TOKENIZER_SHA256"
echo "完成: 嵌入模型就绪于 $MODEL_DIR"
