#!/usr/bin/env bash
# Measurement commands for macbook-llm-bench (Apple Silicon, llama.cpp from Homebrew).
set -e
cd "$(dirname "$0")"
mkdir -p models results

# 1. Download the six models (llama.cpp keeps them in the Hugging Face cache)
for size in 0.5B 1.5B 3B; do
  for quant in Q4_K_M Q8_0; do
    llama-bench -hf "Qwen/Qwen2.5-${size}-Instruct-GGUF:${quant}" -r 1 > /dev/null
  done
done

# 2. Short links to the downloaded files
ln -sf ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-*-Instruct-GGUF/snapshots/*/*.gguf models/

# 3. Speed: pp512 and tg128, 5 runs each, all six models in one CSV
llama-bench -m "$(ls models/*.gguf | paste -s -d, -)" -o csv --progress > results/bench.csv

# 4. Memory: max RSS and peak memory footprint, one run per model
for f in models/*.gguf; do
  echo "$f"
  /usr/bin/time -l llama-bench -m "$f" -r 1 2>&1 | grep -E "maximum resident|peak memory"
done | tee results/memory.txt
