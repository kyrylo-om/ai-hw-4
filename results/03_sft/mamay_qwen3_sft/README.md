---
base_model: INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0
library_name: peft
language: [uk]
tags: [lora, math, ukrainian]
---
# MamayLM-4B-uk-math-tool-lora

LoRA adapter for [INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0) that solves Ukrainian grade-5 math word
problems by writing a short plan and a Python block that computes `answer` (the code is executed to get the result).
Homework 4 of the UCU Artificial Intelligence 2026 course.

## Training data
- Problems: the train part of the course's `train.csv` (1142 problems, 29 skills); a fixed 25% validation split stratified by skill (382 problems) was held out.
- Solutions: written by Qwen3-8B (GGUF Q8_0, non-thinking mode, llama.cpp), 4 samples per problem at temperature 0.7. A solution was kept only if its code, when executed, produced the reference answer; text after the code block was removed, duplicates dropped, at most 2 solutions per problem. Total: 2160 examples.
- Input format: `Розв'яжи задачу з математики для 5 класу за допомогою Python.\n\nЗадача: <problem>`

## Training setup
LoRA r=16, alpha=32, dropout=0.05 on all attention and MLP projections of the language
model; 2 epochs, AdamW lr=0.0001 with warmup + cosine decay, effective batch 16,
bf16, loss on the solution tokens only.

## Validation accuracy (382 held-out problems of `train.csv`)
| model | accuracy |
|---|---|
| gemma/zero_shot | 60.2% |
| mamay/zero_shot | 64.4% |
| mamay/tool | 80.6% |
| gemma/cot | 83.8% |
| mamay/cot | 88.2% |
| gemma/tool | 92.1% |
| qwen3-8b/tool (teacher) | 98.4% |
| mamay+SFT/tool_short | 100.0% |

All rows: llama.cpp, GGUF Q8_0 base model (fine-tuned rows: + this adapter in f16, applied at runtime), greedy decoding.
