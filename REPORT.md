# Case Study No. 56: Rangoli Greetings Studio — Local LLM Sampling Experiment

**Student:** Manthan Bhosale  
**PRN / Roll No.:** 150096724125  
**Course:** LLMs, RAG & Agentic AI  
**Model & Runtime:** `lfm3:1.7b` (1.7B parameters, `nvfp4`) via Ollama (`0.40.16`)

---

## 1. Objective & Connection to Case Study 56

Case Study 56 analyzes why a greeting card generator (**Rangoli Greetings Studio**) suffers from two opposite failure modes—**repetitive phrasing** and **unpredictable/off-theme outputs**—without changing the underlying model weights. In [SOLUTION.md](SOLUTION.md), this behavior is proven by hand using next-token logits, Softmax with Temperature ($T$), `top_k`, `top_p`, and `repeat_penalty`.

This mini-project tests those exact principles on a real local LLM (`lfm3:1.7b` running in Ollama) across the standard **`0.0` to `1.0`** temperature range using a minimal two-file setup:
- `config.json` — defines the model, prompt, number of runs, and sampling parameters.
- `generate.py` — calls Ollama's local `/api/generate` endpoint and measures output uniqueness.

---

## 2. Experimental Setup

- **Endpoint:** `http://localhost:11434/api/generate` (`stream: false`, `think: false`)
- **Why `think: false`:** Inspecting `ollama show lfm3:1.7b` showed that `lfm3:1.7b` enables thinking mode by default (`thinking: default true`), which consumes `num_predict` tokens before producing the final greeting. Disabling thinking isolates the sampling behavior on the output message directly.
- **Model Defaults (`ollama show lfm3:1.7b`):** `temperature = 0.1`, `top_k = 50`, `top_p = 1`, `repeat_penalty = 1.1`, `repeat_last_n = -1`.
- **Greeting Prompt (`num_predict = 60`):**
  > *"Write one short, warm Diwali greeting message (1 sentence) for a customer. Start with 'Wishing you'. Return only the greeting."*
- **Extraction Prompt (`num_predict = 60`):**
  > *"Extract the Order ID and Recipient Name as JSON from this customer request: 'Hi, my order is RGS-4821 and please address the Diwali card to Priya Sharma.' Return only valid JSON."*

---

## 3. Experiment Results & Observations

### 3.1 Temperature Sweep (`0.0` to `1.0`, `top_k = 0`, `top_p = 1.0`, `repeat_penalty = 1.1`)

Setting `top_k = 0` and `top_p = 1.0` disables truncation so Ollama samples directly from the Softmax distribution:

$$P(x_i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

| Setting | Unique Runs | Observed Behavior | Sample Output |
| :--- | :---: | :--- | :--- |
| **`T = 0.0`** *(greedy)* | **1 / 5** | 100% identical every single run—complete repetition. | `"Wishing you a joyful and bright Diwali filled with blessings and happiness!"` |
| **`T = 0.1`** *(LFM default)* | **4 / 5** | Highly repetitive; all 5 start `"Wishing you a joyful and..."`, `[1]` and `[5]` are byte-for-byte identical. | `"Wishing you a joyful and bright Diwali filled with blessings and happiness!"` |
| **`T = 0.5`** | **5 / 5** | Coherent and slightly more varied adjectives (`enlightened`, `illuminated`), but tightly clustered phrasing. | `"Wishing you a joyful and enlightened Diwali filled with blessings and happiness!"` |
| **`T = 0.7`** | **5 / 5** | Varied phrasing begins to appear (`"as lights of Diwali illuminate your day!"`), though 4/5 still open identically. | `"Wishing you blessings and happiness as lights of Diwali illuminate your day!"` |
| **`T = 1.0`** *(10 runs)* | **10 / 10** | High variety (`"sparkling"`, `"wondrous season"`), but unclipped tail allows awkward/off-idiom wording (`"under your own bright lamp!"`). | `"Wishing you many joyful moments and blessings under your own bright lamp!"` |

**Takeaway:** At `T = 0.0` and `T = 0.1` (LFM's built-in default), the Softmax peak dominates and reproduces Rangoli Greetings Studio's **repetition problem**. Moving up to `T = 1.0` restores full phrasing variety (`10/10` unique), while leaving the tail completely unclipped (`top_p = 1.0`) lets occasional awkward phrasing slip through.

---

### 3.2 Tail Truncation: `top_k` vs. `top_p` at `T = 1.0` (`repeat_penalty = 1.1`)

| Setting | Unique Runs | Observed Behavior | Sample Output |
| :--- | :---: | :--- | :--- |
| **`T = 1.0, top_k = 3, top_p = 1.0`** | **5 / 5** | Locks vocabulary into a narrow loop (`joyous/joyful`, `bright`, `blessings`). | `"Wishing you a joyous and bright Diwali filled with blessings and happiness."` |
| **`T = 1.0, top_k = 0, top_p = 0.9`** | **5 / 5** | Good diversity while staying festive and natural (`"new beginnings"`, `"good wishes"`). | `"Wishing you a joyful Diwali filled with light, laughter, and wonderful new beginnings!"` |
| **`T = 1.0, top_k = 0, top_p = 0.8`** *(10 runs)* | **10 / 10** | Consistently warm, natural variety across all 10 runs (`"luminous"`, `"prosperous"`, `"sweet memories"`) with zero awkward phrasing. | `"Wishing you a joyful and illuminated Diwali filled with warmth, blessings, and sweet memories!"` |
| **`T = 1.0, top_k = 40, top_p = 0.8`** | **5 / 5** | Recommended practical config: diverse openings (`"illuminated"`, `"prosperous"`, `"warmth"`) and clean grammar. | `"Wishing you a bright and joyous Diwali filled with blessings, light, and wonderful moments!"` |

**Takeaway:** Keeping **`T = 1.0`** preserves creative variety (`10/10` unique), while narrowing **`top_p` to `0.8`** cuts off the low-probability tail so outputs stay warm and on-brand without needing to crush `temperature` down to `0.1`.

---

### 3.3 Effect of `repeat_penalty` (`T = 1.0, top_k = 40, top_p = 0.8`)

| `repeat_penalty` | Unique / 5 | Observed Behavior |
| :---: | :---: | :--- |
| **`1.1`** | **5 / 5** | Prevents awkward word loops while naturally including `"Diwali"` in every card. |
| **`1.3`** | **5 / 5** | Because Ollama's default `repeat_last_n = -1` scans the input prompt too, penalizing at `1.3` suppressed the word `"Diwali"` itself across all 5 outputs, replacing it with generic phrases (`"special day"`, `"wonderful festival"`, `"festive evening"`). |

**Takeaway:** An overly aggressive `repeat_penalty` (`1.3`) penalizes key domain words that appeared in the prompt, hurting relevance. Keeping `repeat_penalty = 1.1` avoids repetition without erasing `"Diwali"`.

---

### 3.4 Creative Generation vs. Deterministic Extraction (`T = 0.0` vs. `T = 1.0`)

Testing the JSON extraction prompt over 5 runs each:

- **Deterministic (`T = 0.0, top_k = 1, top_p = 1.0, repeat_penalty = 1.0`) — 1/5 unique (100% consistent):**
  ```json
  { "order_id": "RGS-4821", "recipient_name": "Priya Sharma" }
  ```
  All 5 runs returned the exact same keys and values.

- **Unconstrained Sampling (`T = 1.0, top_k = 0, top_p = 1.0, repeat_penalty = 1.0`) — 2/5 unique (Schema drift!):**
  - Runs 1, 2, 4: `{ "order_id": "RGS-4821", "recipient_name": "Priya Sharma" }`
  - Runs 3, 5: `{ "Order ID": "RGS-4821", "Recipient Name": "Priya Sharma" }`

**Takeaway:** Even at `T = 1.0`, sampling caused **JSON key drift** (`"Order ID"` vs. `"order_id"` in 2 out of 5 runs), which would break downstream backend parsers. Structured extraction must use **`T = 0.0`** (`top_k = 1`).

---

## 4. Recommendations & Product Manager Note

### Recommended Settings by Task

| Use Case | `temperature` | `top_k` | `top_p` | `repeat_penalty` | Why |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Diwali Greeting Generation** | `1.0` | `40` | `0.8` | `1.1` | Preserves fresh phrasing while cutting the low-probability tail. |
| **Order ID & Name Extraction** | `0.0` | `1` | `1.0` | `1.0` | Greedy decoding guarantees exact, repeatable JSON output. |

### Note for the Product Manager

Both customer complaints—cards sounding identical and cards containing awkward or off-theme phrasing—come from the sampling rules rather than a flaw in the AI model itself. Think of **Temperature** (`0.0` to `1.0`) as how adventurous the writer is allowed to be, and **Top-p** as an editorial safety filter. Running at low temperature (`0.0–0.1`, including the local model's default) makes almost every card say the same thing, while turning temperature up to `1.0` without a filter lets rare, awkward phrases leak in from the model's vocabulary tail. By keeping **Temperature at `1.0`** and tightening **Top-p to `0.8`** (with a mild `1.1` repetition penalty), we keep messages varied and natural while blocking off-brand phrasing. Separately, for reading Order IDs and recipient names, we set **Temperature to `0.0`** so the system behaves deterministically and never alters JSON field names or invents data.

---

## 5. How to Run

1. Make sure Ollama is running with `lfm3:1.7b` pulled (`ollama list`).
2. Adjust any parameters in `config.json`.
3. Run:
   ```bash
   python3 generate.py
   ```
