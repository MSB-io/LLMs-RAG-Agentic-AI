# LLMs, RAG & Agentic AI Case Study No. 56: Rangoli Greetings Studio

**Student:** Manthan Bhosale  
**PRN:** 150096724125  
**Course:** LLMs, RAG & Agentic AI

## Overview

This project analyzes **Inside the Sampler: Softmax, Temperature, Top-k, and Top-p by Hand** for Rangoli Greetings Studio, combining the theoretical hand calculations with a minimal local LLM experiment using `lfm3:1.7b` in Ollama. It demonstrates how sampling parameters (`temperature`, `top_k`, `top_p`, and `repeat_penalty`) control repetitive openings, off-theme phrasing, and deterministic JSON extraction.

## Tasks Covered

- **Task 76.1 — Softmax & Temperature:** Hand calculation of softmax probabilities (see `SOLUTION.md`), plus live LFM temperature sweeps from `0.0` to `1.0`.
- **Task 76.2 — Top-k & Top-p Truncation:** Renormalized distributions for `top-k = 3` and `top-p = 0.9` at $T = 1.0$, plus live LFM comparison showing how `top_p = 0.8` cuts tail noise.
- **Task 76.3 — Settings Comparison:** Evaluation of five `(T, top-p)` configurations using $\text{Score} = \text{fresh}\% - 3 \times \text{odd}\%$, selecting **$T = 1.0$, `top-p = 0.8`** (Score: **67.5**).
- **Task 76.4 — Repetition Penalty & Determinism:** Effect of `repeat_penalty` (`1.1` vs `1.3`) and deterministic extraction settings ($T = 0.0$–$0.2$) for Order ID and recipient name parsing.

## Files

- `config.json`: Model name, prompt, run count, and sampling parameters (`temperature`, `top_k`, `top_p`, `repeat_penalty`, `num_predict`).
- `generate.py`: Minimal Python script (standard library only) that calls Ollama's local `/api/generate` API using `config.json`.
- `REPORT.md`: Detailed experiment report with observed `lfm3:1.7b` outputs, parameter analysis, and Product Manager summary.
- `SOLUTION.md`: Hand-calculation sheets (Tasks 76.1, 76.2, 76.4) and settings comparison table (Task 76.3).
- `case-study-56-page-1.png`, `case-study-56-page-2.png`: Case study problem statement.

## How to Run

Make sure Ollama is running with `lfm3:1.7b` installed, edit parameters in `config.json` if desired, and run:

```bash
python3 generate.py
```
