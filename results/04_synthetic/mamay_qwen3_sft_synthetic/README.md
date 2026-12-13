---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language: [uk]
tags: [lora, math, ukrainian]
---
# MamayLM-4B-uk-math-tool-lora-synthetic

LoRA adapter for [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) that solves Ukrainian grade-5 math word
problems by writing a short plan and a Python block that computes `answer` (the code is executed to get the result).
Homework 4 of the UCU Artificial Intelligence 2026 course.

## Training data
- Real problems: the train part of the course's `train.csv` (1128 problems); a fixed 25% validation split stratified by skill (382 problems) was held out. Solutions by Qwen3-8B (non-thinking, GGUF Q8_0), verified by executing their code against the reference answer; solutions whose code only writes down the answer (e.g. `answer = Decimal("9400")`) were dropped: 2124 examples.
- Synthetic problems: 504 new problems for 8 weak skills (N-ROUND, F-REDUCE, F-MIXED, N-DIVREM, U-MASS, P-PCT, D-MUL10, EQ-MUL), made by our own Python generators (templates and number ranges as in the train split, exact answers computed by the generator; statements present in train.csv/test.csv excluded). Solutions by the same Qwen3-8B teacher, kept only if the executed code reproduced the generator's answer and computed it: 941 examples.
- Input format: `Розв'яжи задачу з математики для 5 класу за допомогою Python.\n\nЗадача: <problem>`

## Training setup
LoRA r=16, alpha=32, dropout=0.05 on all attention and MLP projections of the language
model; 2 epochs, AdamW lr=0.0001 with warmup + cosine decay, effective batch 16,
bf16, loss on the solution tokens only.

## Validation accuracy (382 held-out problems of `train.csv`)
| model | accuracy |
|---|---|
| real data, hard-coded solutions kept (notebook 03) | 100.0% |
| real + synthetic, hard-coded solutions dropped (this adapter) | 98.7% |

All rows: llama.cpp, GGUF Q8_0 base model (fine-tuned rows: + this adapter in f16, applied at runtime), greedy decoding.
