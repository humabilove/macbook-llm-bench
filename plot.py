import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Read the results and keep only the generation (tg) rows
df = pd.read_csv("results/bench.csv")
tg = df[df["n_gen"] == 128].copy()

# 2. Make easy-to-use columns
tg["size_gb"] = tg["model_size"] / 1e9
tg["name"] = tg["model_filename"].str.replace("models/qwen2.5-", "").str.replace(".gguf", "")
tg["params"] = tg["name"].str.split("-").str[0].str.upper()  # "0.5B", "1.5B", "3B"
tg["quant"] = tg["name"].str.split("-").str[2]  # "q4_k_m" or "q8_0"
q4 = tg[tg["quant"] == "q4_k_m"]
q8 = tg[tg["quant"] == "q8_0"]

# 3. Draw one dot per model
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.scatter(q4["size_gb"], q4["avg_ts"], s=70, marker="o", color="#257de0",
           edgecolor="white", linewidth=2, zorder=3, label="Q4_K_M (4-bit)")
ax.scatter(q8["size_gb"], q8["avg_ts"], s=70, marker="s", color="#f47230",
           edgecolor="white", linewidth=2, zorder=3, label="Q8_0 (8-bit)")

# 4. Write the model size under each dot
for x, y, p in zip(tg["size_gb"], tg["avg_ts"], tg["params"]):
    ax.annotate(p, (x, y), xytext=(0, -10), textcoords="offset points",
                ha="center", va="top", fontsize=9)

# 5. Draw the memory-bandwidth limit: 273 GB/s divided by file size
x = np.linspace(0.4, 3.9, 100)
ax.plot(x, 273 / x, linestyle="--", color="#666666", linewidth=1.5,
        label="Memory-bandwidth limit (273 GB/s)")

# 6. Labels, then save the picture
ax.set_xlabel("Model file size (GB)")
ax.set_ylabel("Generation speed (tokens/s)")
ax.set_title("Generation speed vs. model size (Qwen2.5, Apple M4 Pro)")
ax.set_ylim(0, 700)
ax.grid(color="#e7e7e7", linewidth=1)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("results/tg_vs_size.png", dpi=200)
print("saved: results/tg_vs_size.png")