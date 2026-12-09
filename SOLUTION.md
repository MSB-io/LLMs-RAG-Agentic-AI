# Case Study 56: Rangoli Greetings Studio

**Student:** Manthan Bhosale  
**PRN / Roll No.:** 150096724125  
**Course:** LLMs, RAG & Agentic AI  
**Topic:** Inside the Sampler: Softmax, Temperature, Top-k, and Top-p by Hand

---

## 1. Hand-Calculation Sheet

### Task 76.1 - Softmax and Temperature

Formula:
$$P(x_i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

#### (a) Probabilities at $T = 1.0$ ($\sum e^{z_j} = 122.7560$)

| Token | Logit ($z_i$) | $e^{z_i / 1.0}$ | Probability | % |
| :--- | :---: | :---: | :---: | :---: |
| `joy` | 4.0 | 54.5982 | 0.4448 | 44.48% |
| `light` | 3.5 | 33.1155 | 0.2698 | 26.98% |
| `happiness` | 3.0 | 20.0855 | 0.1636 | 16.36% |
| `sweets` | 2.0 | 7.3891 | 0.0602 | 6.02% |
| `laughter` | 1.5 | 4.4817 | 0.0365 | 3.65% |
| `crackers` | 1.0 | 2.7183 | 0.0221 | 2.21% |
| `spreadsheets` | -1.0 | 0.3679 | 0.0030 | 0.30% |

#### (b) Probabilities at $T = 0.5$ ($\sum = 4563.2280$) and $T = 1.5$ ($\sum = 41.0663$)

| Token | $P(T = 0.5)$ | $P(T = 1.5)$ |
| :--- | :---: | :---: |
| `joy` | 65.33% | 35.05% |
| `light` | 24.03% | 25.11% |
| `happiness` | 8.84% | 17.99% |
| `sweets` | 1.20% | 9.24% |
| `laughter` | 0.44% | 6.62% |
| `crackers` | 0.16% | 4.74% |
| `spreadsheets` | ~0.00% | 1.25% |

#### (c) Effect of Rising Temperature
As temperature $T$ rises from $0.5 \rightarrow 1.0 \rightarrow 1.5$, the distribution **flattens**:
- **`joy`** drops from **65.33% $\rightarrow$ 44.48% $\rightarrow$ 35.05%** (less repetitive).
- **`spreadsheets`** rises from **~0.00% $\rightarrow$ 0.30% $\rightarrow$ 1.25%** (more odd/off-topic tokens).

---

### Task 76.2 - Top-k and Top-p (at $T = 1.0$)

#### (a) Top-k = 3
Allowed tokens: `joy`, `light`, `happiness` (sum of original probabilities = $0.4448 + 0.2698 + 0.1636 = 0.8782$).

| Token | Renormalised Probability |
| :--- | :---: |
| `joy` | $0.4448 / 0.8782 = \mathbf{50.65\%}$ |
| `light` | $0.2698 / 0.8782 = \mathbf{30.72\%}$ |
| `happiness` | $0.1636 / 0.8782 = \mathbf{18.63\%}$ |

#### (b) Top-p = 0.9 (Nucleus Sampling)
Cumulative probabilities:
1. `joy`: $44.48\%$
2. `light`: $44.48\% + 26.98\% = 71.45\%$
3. `happiness`: $71.45\% + 16.36\% = 87.82\%$ ($< 90\%$)
4. `sweets`: $87.82\% + 6.02\% = \mathbf{93.84\%}$ ($\ge 90\%$)

**Nucleus:** `{joy, light, happiness, sweets}`.

#### (c) When can `"spreadsheets"` be produced?
`"spreadsheets"` can **only** be produced when **no truncation** is applied (i.e., `top-p = 1.0` and no `top-k` cutoff), especially at higher temperatures ($T = 1.0$ or $T = 1.5$) where its tail probability grows to $0.30\%$–$1.25\%$. Both `top-k = 3` and `top-p = 0.9` completely eliminate it.

---

### Task 76.4 - Repetition Penalty and Determinism

#### (a) Repetition Penalty ($1.3$ on `"joy"` at $T = 1.0$)
- New logit for `joy`: $4.0 / 1.3 = \mathbf{3.0769}$
- New $e^{3.0769} = 21.6917$; new $\sum e^{z_j} = 89.8495$
- New probability of `joy`: $21.6917 / 89.8495 = \mathbf{24.14\%}$ (down from $44.48\%$).

#### (b) Extracting Order ID & Recipient Name vs. Writing Messages
- **Extraction (Order ID / Recipient Name):** Use **$T = 0.0$–$0.2$, `top-p = 1.0`** (deterministic / greedy). There is only one correct answer, so creativity causes hallucinations.
- **Message Writing:** Use **$T = 1.0$, `top-p = 0.8`** (or $T = 0.7$, `top-p = 0.9`). Greeting cards need variety and freshness while `top-p` blocks off-topic tail words.

---

## 2. Settings Comparison Table (Task 76.3)

Score formula: $\text{Score} = \text{fresh}\% - 3 \times \text{odd}\%$ (out of 200 messages each).

| Rank | Setting | Distinct Openings | Fresh % | Odd % | Score |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **$T = 1.0$, `top-p = 0.8`** | 92 | 78.0% | 3.5% | **67.5** |
| **2** | $T = 0.7$, `top-p = 0.9` | 71 | 71.0% | 2.0% | **65.0** |
| **3** | $T = 1.0$, `top-p = 1.0` | 120 | 75.0% | 11.0% | **42.0** |
| **4** | $T = 0.2$, `top-p = 1.0` | 6 | 9.0% | 0.0% | **9.0** |
| **5** | $T = 1.3$, `top-p = 1.0` | 158 | 59.0% | 30.5% | **-32.5** |

**Best Configuration:** **`T = 1.0, top-p = 0.8`** (highest score: **67.5**).

**Why reducing `top-p` reduced odd messages more than freshness:**
Odd words sit in the low-probability tail of the distribution. Lowering `top-p` (for example, $1.0 \rightarrow 0.8$) removes that tail. This blocks nonsense words like `"spreadsheets"` while keeping the top 80% of valid words.
