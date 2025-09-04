# Model Performance Analysis

This repository contains performance analysis and benchmarking results for four language models: Gemma 3n, Llama 3.2, Phi3, and Qwen3. I used the Instruct model for each at a quantization level of Q4_K_M. Each model was run on a prompt bank of 1000 prompts sampled randomly from LMSys-Chat. Swift code available in https://github.com/singhh5050/llama.swiftui. Runs as a submodule in /examples of https://github.com/ggml-org/llama.cpp

## Summary Results

### Key Performance Metrics

| Model | TTFT (ms) | Prefill TPS | Decode TPS | Total Lat (ms) | Total Tokens |
|-------|-----------|-------------|------------|----------------|--------------|
| Gemma | 612.5±620 | 84.5±35 | 9.9±0.8 | 37386±19453 | 435.6±194.0 |
| Llama | 731.8±463 | 181.3±25 | 16.6±1.2 | 12260±8554 | 328.0±148.5 |
| Phi3 | 507.1±563 | 108.9±48 | 12.9±0.9 | 28901±19867 | 435.8±290.4 |
| Qwen | 591.9±619 | 86.9±37 | 11.6±0.6 | 40571±11354 | 524.2±151.0 |

## Visualizations

### Performance Comparisons

#### Time to First Token (TTFT)
![TTFT Comparison](figures/ttft_comparison.png)
*Comparison of time to first token across models with error bars showing standard deviation.*

#### Prefill Throughput
![Prefill TPS Comparison](figures/prefill_tps_comparison.png)
*Prefill speed performance in tokens per second with error bars.*

#### Decode Throughput
![Decode TPS Comparison](figures/decode_tps_comparison.png)
*Decode speed performance in tokens per second with error bars.*

#### Total Latency
![Total Latency Comparison](figures/total_latency_comparison.png)
*Overall latency comparison across models with error bars.*

#### Total Tokens
![Total Tokens Comparison](figures/total_tokens_comparison.png)
*Total token counts by model (capped at 512) with error bars.*

### Additional Analysis

#### Prefill vs Decode Speed Relationship
![Prefill vs Decode Scatter](figures/prefill_vs_decode_scatter.png)
*Scatter plot showing the relationship between prefill and decode speeds, colored by model.*

#### Stability Analysis
![Coefficient of Variation Heatmap](figures/coefficient_variation_heatmap.png)
*Coefficient of variation heatmap showing performance stability (lower values indicate more stable performance).*

#### Consistency Over Time
![TTFT Consistency Over Time](figures/ttft_consistency_over_time.png)
*Time to first token consistency over sample order using rolling average.*

## Repository Structure

```
├── README.md                           # This file
├── data/                              # Raw data files
│   ├── gemma_combined.csv
│   ├── llama_combined.csv
│   ├── phi3_combined.csv
│   └── qwen_combined.csv
├── figures/                           # Generated visualizations
│   ├── ttft_comparison.png
│   ├── prefill_tps_comparison.png
│   ├── decode_tps_comparison.png
│   ├── total_latency_comparison.png
│   ├── total_tokens_comparison.png
│   ├── prefill_vs_decode_scatter.png
│   ├── coefficient_variation_heatmap.png
│   └── ttft_consistency_over_time.png
├── results/                           # Analysis results
│   └── model_performance_summary_table.csv
├── scripts/                           # Analysis scripts
│   └── model_analysis_final.py
└── requirements.txt                   # Python dependencies
```

## Usage

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the analysis:
   ```bash
   python scripts/model_analysis_final.py
   ```

This will generate all visualizations and the summary table from the raw data files.
