# LLMs, RAG & Agentic AI Case Study No. 56: Rangoli Greetings Studio

**Student:** Manthan Bhosale  
**PRN:** 150096724125  
**Course:** LLMs, RAG & Agentic AI

## Overview

This project analyzes **Inside the Sampler: Softmax, Temperature, Top-k, and Top-p by Hand** for Rangoli Greetings Studio, a digital greeting card generator experiencing both repetitive openings and off-topic tail words. Using raw next-token logits and evaluation metrics across 200 generated messages per configuration, it demonstrates how sampling parameters shape output distributions and identifies optimal settings for creative generation versus deterministic extraction.

## Tasks Covered

- **Task 76.1 — Softmax & Temperature:** Hand calculation of softmax probabilities at $T = 1.0$, $T = 0.5$, and $T = 1.5$, illustrating distribution sharpening vs. flattening.
- **Task 76.2 — Top-k & Top-p Truncation:** Renormalized distributions for `top-k = 3` and `top-p = 0.9` at $T = 1.0$, showing how truncation eliminates low-probability tail tokens (e.g., `"spreadsheets"`).
- **Task 76.3 — Settings Comparison:** Evaluation and ranking of five `(T, top-p)` configurations using $\text{Score} = \text{fresh}\% - 3 \times \text{odd}\%$, selecting **$T = 1.0$, `top-p = 0.8`** (Score: **67.5**).
- **Task 76.4 — Repetition Penalty & Determinism:** Effect of a `1.3` repetition penalty on `"joy"` at $T = 1.0$, plus recommended deterministic settings ($T = 0.0$–$0.2$, `top-p = 1.0`) for order ID and recipient name extraction.

## Files

- `SOLUTION.md`: Hand-calculation sheets (Tasks 76.1, 76.2, 76.4), settings comparison table (Task 76.3), and parameter recommendations.
- `case-study-56-page-1.png`, `case-study-56-page-2.png`: Case study problem statement.
