# Pagent-Qwen3 Fine-Tuned Multilingual On-Device NLU Models (GGUF)

Cloud-fine-tuned **Pagent-Qwen3** (`0.6B` & `1.7B`) on-device GGUF intent & slot extraction models for **Pagent / Memva** (iOS & watchOS), trained across **117,425 examples × 12 languages × 82 fine-grained memory subcategories** (`en`, `en-GB`, `de`, `fr`, `zh-Hans`, `zh-Hant`, `ja`, `ko`, `es`, `pt-BR`, `ar`, `ru`) with **0% benchmark leakage**.

## Empirical Blind Benchmark (`4,692` Colloquial Utterances × 12 Languages)

- **Overall Blind Accuracy (`Pagent-Qwen3-0.6B-Q4_K_M`, 484 MB)**: **`90.09%` (`4,227 / 4,692`)** — up **`+24.04%`** vs. generic `Qwen3-0.6B` (`66.05%`), and **`+17.39%`** higher than generic `Qwen3.5-2B` (`72.70%`) at 38% of the footprint.
- **Queries-Never-Write Safety**: **`0 / 2,220` write breaches (`100.00%` write safety)**.
- **Unit Test Suite (`Tools/NLUTests`)**: **`395 / 395 (100.0%)`**.

## Direct HTTPS GGUF Download Links (`Release v1.0.0`)

| Hardware Tier | Model File | Quant | Exact Size | SHA-256 | Direct Download (Global) | Mainland China Mirror (`gh-proxy`) |
|---|---|---|---:|---|---|---|
| **3 GB RAM / Low-Disk** | `Pagent-Qwen3-0.6B-IQ4_XS.gguf` | `IQ4_XS` | `451,931,552` B (452 MB) | `63e99b796a3f676892fa1ccebba2972360f7fdc04686579737bab1c51fc7e85e` | [Download](https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-0.6B-IQ4_XS.gguf) | [Mirror](https://gh-proxy.com/https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-0.6B-IQ4_XS.gguf) |
| **4 GB RAM Optimal** | `Pagent-Qwen3-0.6B-Q4_K_M.gguf` | `Q4_K_M` | `484,220,320` B (484 MB) | `aecd59b6275bca715a28ba57755c5d49e5a34df47fddd765f112bc26b8bf0703` | [Download](https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-0.6B-Q4_K_M.gguf) | [Mirror](https://gh-proxy.com/https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-0.6B-Q4_K_M.gguf) |
| **6 GB RAM Optimal** | `Pagent-Qwen3-1.7B-IQ4_XS.gguf` | `IQ4_XS` | `1,181,587,872` B (1.18 GB) | `5a9a970fbed88bedf55db1d0afdfccab40497dddd4544d50a2e661ffe6c3d1bd` | [Download](https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-1.7B-IQ4_XS.gguf) | [Mirror](https://gh-proxy.com/https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-1.7B-IQ4_XS.gguf) |
| **8 GB+ RAM Flagship** | `Pagent-Qwen3-1.7B-Q4_K_M.gguf` | `Q4_K_M` | `1,282,439,584` B (1.28 GB) | `5451c374d6fa387dbeac57910c6ce0596f19dea7c2096ee84c840374491b2775` | [Download](https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-1.7B-Q4_K_M.gguf) | [Mirror](https://gh-proxy.com/https://github.com/pandasroom/Pagent-Models/releases/download/v1.0.0/Pagent-Qwen3-1.7B-Q4_K_M.gguf) |

## Dataset (`Release dataset-v1`)

- `pagent_nlu_train_12lang.jsonl.gz`: `112,505` stratified train examples
- `pagent_nlu_val_12lang.jsonl.gz`: `4,920` stratified validation examples
- `taxonomy_coverage_report.json`: `12/12` locales × `82/82` subcategories, `0` benchmark overlap
