# Diskette v1

**English** | [Русский](README.ru.md)

Diskette v1 is a bilingual (RU + EN) byte-level language model with **720,000 active FP16 parameters** (`1,440,000` bytes).  
It fits on a classic 3.5-inch `1.44 MB` floppy disk and runs on a single CPU core.  
This was the first AI model I ever trained from scratch (HorexLabs), built on my own custom experimental architecture.  
Before starting it, I had only theoretical knowledge and zero hands-on training experience.

Honest verdict upfront: for its parameter count, the experiment failed functionally.  
Diskette v1 cannot hold a coherent conversation, answer factual questions, or solve logic puzzles.  
It scores `2.40 / 10` in the 3-way evaluation below and sits at chance level (`10/20`) on paired dialogue checks.  
Still, watching a custom design fail in the real world taught me far more than reading papers ever could.  
Every failure mode we isolated directly drives the architectural redesign I am working on for the next version.

## Architecture

The model reads and writes raw UTF-8 bytes (`256`-byte vocabulary, hidden width `96`, inner width `192`, state size `64`, shared input and output embeddings).  
The full stack is `ConceptVQ -> Prelude -> Core x4 -> Coda -> ReLIT x2 -> RLM -> HRMSlow -> output head`:

- **ConceptVQ**: a two-scale discrete bottleneck (`96 -> 8+16 -> 96`, codebooks `256x8` and `512x16`) with a straight-through estimator and a `tanh` gate.
- **Prelude**: `1x Mamba-2` (`12` heads, head size `16`) plus `1x GQA` (`4` query heads / `2` key-value heads, head size `24`, RoPE).
- **Core** (weight-tied recurrent loop, `4` passes): `4x Mamba-2` + `3x GQA` + a causal monoid cumulative-sum block + associative memory (`32` static slots plus causal working memory) + `4` NEoT refinement stages with a shared `96x96` linear operator + an online RTRL adapter (during original training).
- **Coda**: `1x Mamba-2` plus `1x GQA`.
- **ReLIT**: `2` extra weight-shared refinement iterations through Core and associative memory.
- **RLM**: `32` learned axioms, `4` parallel modulation paths, a planner, a recurrent semantic echo, and an immunity gate.
- **HRMSlow**: double causal prefix mean with learned gating, followed by normalization and the shared output projection.
- **SpikeGate**: a binary straight-through gate on every block.

Originally I built the model with `735,678` parameters.  
For the final release, dead or collapsed modules, along with duplicate memory slots, were pruned losslessly down to `720,000` active FP16 parameters (`1,440,000` bytes) without changing the model's actual output.

## Training budget (tokens & epochs)

- **Continued / pre-training** (context length `128` UTF-8 bytes, raw UTF-8 bytes): about `1.034B` byte-tokens in total across two passes, which is around `1` epoch each over the `353 MB` and `668..700 MB` EN/RU/Code corpora.
- **Supervised fine-tuning (SFT)**: an initial `2,000`-step bilingual RU/EN/Code SFT pass (around `128M` tokens sample), followed by an anti-repetition bilingual fine-tuning pass (around `1.45` epochs over `17,605` clean RU/EN pairs up to `192` bytes, then about `0.21` epochs over `34,648` pairs up to `224` bytes with n-gram Unlikelihood loss per Welleck et al., ICLR 2020), and final weight-space balancing.

## Key bugs & failures found

- **RTRL collapse and future leakage.**  
  The online learning controller kept the RTRL block frozen behind three strict consecutive stability checks, so during fine-tuning it stayed locked and never updated.  
  Worse, the RTRL adapter averaged hidden states across the entire sequence, leaking future tokens backward and shifting early logits by up to `3.74`.  
  I disabled it and removed it from the final weights.
- **Memory and ConceptVQ collapse.**  
  All `32` associative memory slots collapsed to rank 1 as identical rows, while the concept gate shrank near zero to `-0.000655`.
- **CausalMonoid scale blowup past 128 bytes.**  
  The unnormalized cumulative sum pushed hidden-state RMS from `2.60` at 128 bytes all the way up to `68.85` at 512 bytes.
- **Runtime bugs fixed.**  
  A quadratic Mamba-2 scan triggered CPU out-of-memory errors, and an early inference bug during `top-p` sampling returned sorted positions instead of sampled byte IDs.  
  Both bugs are fixed in `run_diskette.py`.
- **Byte-level capacity bottleneck.**  
  Raw UTF-8 spends 2 bytes per Cyrillic character, and splitting the `96`-dimensional hidden state across too many cognitive add-ons starved core language modeling.

## 3-way benchmark

Full report: [benchmark_report.html](benchmark_report.html), which you can download and open locally in any browser to see all 300 outputs.  
The benchmark covers 20 questions (10 EN + 10 RU) across 5 sampling profiles, for 300 outputs in total, and everything is scored on a 0..10 scale.

Models tested:

- **Diskette v1** (`720K` active FP16, `1.44 MB`, byte-level UTF-8): the experimental model evaluated in this project.
- **Benchformer v1** (`760,656` FP16, `1.52 MB`): a control baseline trained on the same data using the most classic decoder-only Transformer possible (6 layers, hidden width `96`, 4 heads, feed-forward width `440`, GELU, pre-normalization, sinusoidal positional encoding, shared embeddings, no cognitive modules).
- **Supra2-Nano** (`SupraLabs/Supra2-Nano`, `799,776` FP32) is a real HuggingFace model of similar parameter count (compact Qwen3, `4,096` BPE vocab, `1B` tokens FineWeb-Edu + Cosmopedia-v2).  
  Fair note: it is an English-only base model with no Russian training and no chat SFT, so the EN and RU tabs must be read separately.

Scores:

| Split | Diskette v1 | Benchformer v1 | Supra2-Nano |
|---|---|---|---|
| All (20) | `2.40` | `2.40` | `1.80` |
| EN (10) | `2.30` | `2.50` | `2.80` |
| RU (10) | `2.50` | `2.30` | `0.80` |

Categories (All 20):

- Greetings & Dialogue: `2.25 / 2.75 / 1.75`
- Thoughtful & Open: `2.25 / 2.50 / 2.00`
- Facts & Science: `1.75 / 2.50 / 2.00`
- Math & Logic: `1.00 / 2.00 / 1.50`
- Recall & Continuation: `4.75 / 2.25 / 1.75`, with Diskette v1 reaching `6.00` on Russian recall.

Format stability: EOS rate is `100%` (picked) / `92%` (all 100) for Diskette v1, `100% / 99%` for Benchformer v1, and `0% / 0%` for Supra2-Nano.  
UTF-8 errors: `0` for Diskette v1 and Benchformer v1, and `6` for Supra2-Nano on Russian.

Charts:

![Benchmark overview (all 20)](assets/screenshots/benchmark_overview_all.png)
![Benchmark EN](assets/screenshots/benchmark_en.png)
![Benchmark RU](assets/screenshots/benchmark_ru.png)

The 20 prompts, by category:

- **Greetings & Dialogue (4):** `"Good morning! How are you doing today?"`, `"Thanks for talking with me today!"`, `"Доброе утро! Как у тебя дела?"`, `"Спасибо, что выслушал меня!"`
- **Thoughtful & Open (4):** `"Why do people sometimes feel lonely even in a crowd?"`, `"What makes a simple day feel like a good day?"`, `"Почему людям бывает одиноко даже в толпе?"`, `"Что делает обычный день хорошим?"`
- **Facts & Science (4):** `"What is the capital of France?"`, `"Why is the ocean salty?"`, `"Какая столица у Франции?"`, `"Почему океан солёный?"`
- **Math & Logic (4):** `"If I have 2 apples and get 3 more, how many do I have?"`, `"Which is heavier: 1 kg of feathers or 1 kg of iron?"`, `"У меня 2 яблока, я купил ещё 3. Сколько стало?"`, `"Что тяжелее: килограмм перьев или килограмм железа?"`
- **Recall & Continuation (4):** `"Ticket 7. The room was quiet and the lamp was warm. Seat: "`, `"Билет 7. В комнате было тихо, горела тёплая лампа. Место: "`, `"The history of artificial intelligence begins"`, `"История искусственного интеллекта начинается"`

## Behavioral patterns

- **The "store" attractor.**  
  When Diskette v1 loses certainty, especially under greedy decoding on English prompts, it falls back to `"The stars of the store of the store is a start of the store."`, `"He had a start of the store of the store."`, `"I am the store of the store..."`, or continues `"The history of artificial intelligence begins"` with `" of the store."`  
  This looks like a fallback phrase basin: the model has no confident path forward, so it drifts toward a familiar low-risk fragment.  
  It appeared `18..22` times across 24 held-out prompts.  
  The classic baseline Benchformer v1, trained on the same byte corpus, shows the same habit in milder form, which supports the shared-basin explanation.
- **Russian formal "Да," templates.**  
  In Russian greedy outputs the model almost always starts capitalized with polite formal `"Да,"` (`"Да, это построение составляет 2."`, `"Да, вы можете построе 22 апреля 22 марти."`).  
  The meaning breaks, yet punctuation stays clean and the sequence still closes with EOS.
- **Digit behavior contrast.**  
  On arithmetic (`"2 apples + 3 more"`) it stalls and repeats the first digit (`"2 is 2.2. 2..."` or `"2"`).  
  On short-context recall (`"Билет 7. ... Место: "`) it extracts `"7."` cleanly (`8/10`).  
  Copying a visible answer works, while computing one does not.
- **Sampling helps the surface, not the meaning.**  
  At temperature `0.65..0.75` with `top-p` `0.90` it breaks the "store" loop into cleaner grammatical fragments (`"The task of the sky."`, `"One of decision and beautiful symphone with sun..."`, `" 1 ноября 1950 год."`).  
  Temperature sampling escapes the loop and improves the surface syntax, but it does not solve understanding.

## Quick start

```bash
pip install -r requirements.txt
python3 run_diskette.py weights/diskette-v1.safetensors "Good morning!" --bytes 128 --temp 0.7 --top-p 0.9
python3 run_diskette.py weights/diskette-v1.pt "Доброе утро!" --bytes 128
python3 run_diskette.py weights/diskette-v1.onnx "Good morning!" --bytes 128
python3 run_diskette.py weights/diskette-v1.pt
```

Repository files:

| File | What it is |
|---|---|
| `weights/diskette-v1.safetensors` | Model weights in safetensors format |
| `weights/diskette-v1.pt` | Model weights in PyTorch format |
| `weights/diskette-v1.onnx` | Model weights in ONNX format |
| `weights/diskette-v1-fp16.gguf` | Model weights in GGUF FP16 format |
| `weights/diskette-v1-fp16.npz` | Model weights in NumPy FP16 format |
| `run_diskette.py` | Standalone CPU inference script |
| `requirements.txt` | Python dependencies list |
| [manifest.json](manifest.json) | Release manifest |
| [benchmark_report.html](benchmark_report.html) | Full 300-output interactive benchmark report |
| [LICENSE](LICENSE) | Project license |

If you are curious to try it yourself, feel free to download the weights and run them on a single CPU core.  
It is not a practical assistant, yet someone might still find a fun benchmark, edge case, or digital-art experiment in a `1.44 MB` model.

## License

**CC BY-NC 4.0** (Attribution-NonCommercial 4.0 International, [LICENSE](LICENSE)): completely free to use, study, share, and fine-tune, with commercial use prohibited.
