# macbook-llm-bench

How fast does a small LLM run on a MacBook, and what limits it?
I measured prompt-processing speed, generation speed and memory use of Qwen2.5 (0.5B, 1.5B, 3B) at two quantization levels on an Apple M4 Pro with llama.cpp.

![Generation speed vs. model file size](results/tg_vs_size.png)

## Key findings

1. **Token generation is limited by memory bandwidth.** To generate each token the model reads roughly all of its weights once, so speed ≈ bandwidth ÷ model size (dashed line). Bigger files get closer to that line: the effective bandwidth rises from 144 GB/s for the smallest file to 242 GB/s for the largest, 89% of the M4 Pro's 273 GB/s. Q4_K_M sits a little further below the line than Q8_0, likely because unpacking 4-bit weights costs extra compute.
2. **4-bit quantization helps generation more as models grow.** Q4_K_M generates 6% faster than Q8_0 at 0.5B, 40% faster at 1.5B and 48% faster at 3B. Prompt processing behaves differently: it is compute-bound, and there Q8_0 is 4-7% *faster*.
3. **Memory use ≈ model file size + about 0.2 GB** for these short runs, so the file size alone tells you whether a model fits. On this 24 GB machine, Metal reports about 19 GB usable by the GPU.

## Setup

| | |
|---|---|
| Machine | MacBook Pro, Apple M4 Pro, 24 GB unified memory (memory bandwidth 273 GB/s, Apple spec) |
| Runtime | llama.cpp 1.1.0 from Homebrew (build 171527522, #12774), Metal + BLAS backends, default `llama-bench` settings |
| Models | Qwen2.5-Instruct 0.5B / 1.5B / 3B, official GGUF files (`Qwen/Qwen2.5-*-Instruct-GGUF` on Hugging Face), each in Q4_K_M and Q8_0 |
| Speed | `llama-bench`: **pp512** = read a 512-token prompt, **tg128** = generate 128 tokens; 5 runs each, mean ± std |
| Memory | `/usr/bin/time -l` around one `llama-bench` run per model |

## Results

### Speed (tokens per second)

| Model | Quant | File size | Prompt (pp512) | Generation (tg128) | Effective bandwidth* |
|---|---|---:|---:|---:|---:|
| 0.5B | Q4_K_M | 0.49 GB | 7,348 ± 44 | 296.0 ± 4.0 | 144 GB/s (53%) |
| 0.5B | Q8_0 | 0.67 GB | 7,894 ± 11 | 279.6 ± 2.8 | 187 GB/s (69%) |
| 1.5B | Q4_K_M | 1.11 GB | 2,287 ± 2 | 171.5 ± 1.2 | 191 GB/s (70%) |
| 1.5B | Q8_0 | 1.89 GB | 2,389 ± 2 | 122.8 ± 0.4 | 232 GB/s (85%) |
| 3B | Q4_K_M | 2.10 GB | 1,107 ± 1 | 99.3 ± 0.2 | 208 GB/s (76%) |
| 3B | Q8_0 | 3.61 GB | 1,156 ± 1 | 67.1 ± 0.04 | 242 GB/s (89%) |

\* File size × generation speed, and its share of 273 GB/s. This is an estimate: it assumes every weight is read once per generated token and ignores KV-cache reads.

### Memory (GB)

| Model | Quant | File size | Max RSS | Peak memory footprint |
|---|---|---:|---:|---:|
| 0.5B | Q4_K_M | 0.49 | 0.64 | 0.20 |
| 0.5B | Q8_0 | 0.67 | 0.83 | 0.20 |
| 1.5B | Q4_K_M | 1.11 | 1.27 | 0.21 |
| 1.5B | Q8_0 | 1.89 | 2.04 | 0.21 |
| 3B | Q4_K_M | 2.10 | 2.23 | 0.22 |
| 3B | Q8_0 | 3.61 | 3.67 | 0.22 |

Max RSS counts everything held in RAM, including the model file, which llama.cpp maps into memory. The peak memory footprint counts only memory the process allocated itself (compute buffers, KV cache). It stays near 0.2 GB for every model, which suggests the weights are used straight from the mapped file instead of being copied.

## Limitations

- One machine, one llama.cpp build, one measurement session.
- Short context only (512 + 128 tokens). Longer contexts grow the KV cache, which adds memory and slows generation.
- "Effective bandwidth" is a back-of-the-envelope estimate, not a hardware counter.
- Output quality was not measured, so this does not show how much accuracy 4-bit quantization costs.
- **Power and energy (tokens per joule) are in progress**, using `sudo powermetrics`.

## Reproduce

```bash
brew install llama.cpp
bash bench.sh         # downloads the 6 models, writes results/bench.csv and results/memory.txt

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python plot.py        # writes results/tg_vs_size.png
```

## Files

- `bench.sh`: the measurement commands (download, speed, memory)
- `plot.py`: draws the figure from `results/bench.csv`
- `results/bench.csv`: raw `llama-bench` output, one row per model and test
- `results/memory.txt`: raw `/usr/bin/time -l` output
