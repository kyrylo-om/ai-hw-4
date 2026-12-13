---
title: Homework 4 -- Grade 5 Problems in Ukrainian
author: Kyrylo Omelianchuk
course: Artificial Intelligence · UCU
date: 2026-12-10
---

## Introduction

In this homework I was tasked with solving grade 5 math problems using a small LLM.

## AI usage

**Absolutely no AI was used in the making of this report!!!**

If you don't believe me - I ran it through the model from my last homework and it agrees that it was written by a human!

![alt text](<images/image copy.png>)

## Prompting

To start, the easiest way was to simply prompt the LLM. Since I had two models I could use - Gemma and Mamay (which is Gemma further trained on Ukrainian), I could simply run inference on the frozen models telling them to solve a task. Right away I needed a way to robustly evaluate the LM's answers, so any response had to end with "Відповідь: ", as was instructed in my prompts. For the prompts, you can see the full list in `src/prompts.py`, but, in short, I used three strategies: 
- zero-shot (just the answer)
- chain of thoughts (a step-by-step solution followed by the answer)
- tool use (the model writes code and it's later executed during evaluation)

Naturally, I was betting the most on the code approach, since it completely avoided the biggest problem with LLMs in math being that they guess answers instead of actually computing them. Validation confirmed this:

![alt text](images/image.png)

Except Mamay initially had very high code error rates, reaching 300/382 answers being wrong. Later I found out the problem was actually on the evaluation side - it didn't use UTF-8 when parsing the output code, so any comments in Cyrillic (which Mamay was obviously making more of than Gemma) broke it.

Also, after investigating the responses I got for different problems, I found out that Gemma and Mamay took the example numbers from the prompt and put them in their answers when they were unsure, which especially hurt zero-shot. Removing specific numbers helped.

## Fine-tuning

So up until now I was only doing infering, so it's time for some training. In this homework we're using pre-trained models with billions of parameters, so traditional training is not an option (or at least highly impractical) since:

1) re-learning 4 billion parameters would take a lot of GPU memory which I do not have
2) re-learning all weights could trigger catastrophic forgetting
3) there's just a better way

Which is LoRA. The idea is that we freeze the original model weights and train a low-rank matrix product. When multiplied, the two learned matrices still give us a matrix the same size as the original model weights, and we can add it to the original weights instead of rewriting them directly.

But what do we train on? Since I use SFT, I need a train dataset with correct answers to each problem, so the student model can train on them. For this, Qwen3 is selected to be the teacher. I have ran it through each problem in the train dataset 4 times (on high temperature) with the tool use prompt and stored its answers (excluding those where the result was wrong). Qwen concluded with 1142 out of 1144 problems having at least one correct solution, which is a very good result. On validation, Qwen3 scored 0.984.

But what I was surprised the most about was that the student actually outperformed the teacher. When I fine-tuned both Gemma and Mamay on Qwen's answers, Gemma scored 99.7% accuracy, and Mamay 100% on validation! That resulted in 0.99250 and 0.99344 public leaderboard scores, respectively.

## Bonus

Since during SFT I already basically distilled Qwen into Gemma/Mamay, it could count for the bonus, but I decided to be extra safe and also did a synthetic data experiment. It used a simple Python generator, so its answers are always correct. Since my validation was already 100%, it was hard to measure the effect on it, so when generating new problems I focused on the ones that the baseline models had the most trouble with. 

![alt text](images/01_per_skill_accuracy.png)

The worst model results were universally on the rounding problems, and, moreover, the answers that the teacher Qwen was generating for those problems seemed to almost always hard code them like this: `answer = Decimal("466000")` without using any Python rounding tools. This was a problem, because the model resorted to guessing again instead of letting the code do the work. So to combat this, in addition to the new synthetic data, I started detecting hard-coded answers in Qwen outputs and stripping them, so the student never trained on them. This was supposed to teach it to round properly, but the effect on validation was visibly negative: 

![alt text](images/output.png)

So, this was an unsuccessful experiment.
