# LLM fine-tuning and evaluation

One task taken from TF-IDF to a LoRA-tuned LLM, with every approach scored on the same test set. Then the same small LLM is evaluated on four public benchmarks.

The task is intent classification on [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) (`plus` config): short requests to a voice assistant, 150 intents plus an out-of-scope class. The main metric is macro-F1.

## Findings

- **LoRA on a 0.5B LLM gives the best result.** Qwen2.5-0.5B-Instruct with LoRA reaches 0.942 macro-F1 while training 8.8M parameters, ahead of fully fine-tuned RoBERTa (0.928, 125M parameters).
- **Ten examples per intent are enough to beat the baseline.** With 10 examples per intent, LoRA beats TF-IDF trained on all 100 (0.886 vs 0.861).
- **Prompting the same model does much worse, and the instruct version is worse than the base model** (0.39 vs 0.50 macro-F1 with five examples in the prompt).
- **Out-of-scope requests are the weak point for every approach.** At best, 72% of them are recognised.
- **On multiple-choice benchmarks, the model answers "A" in 80–90% of its responses**, so its scores are close to what always answering "A" would get. Rotating the options and averaging the letter probabilities corrects this: MMLU goes from 21% to 42%, and Belebele (English) from 25% to 45%.

## Results on the CLINC150 test split (5,500 requests)

| Approach | Model | Trainable parameters | Macro-F1 | Accuracy | Out-of-scope recall |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | — | — | 0.861 | 0.825 | 0.469 |
| Frozen encoder, trained head | RoBERTa-base | 0.7M | 0.874 | 0.841 | 0.486 |
| Full fine-tuning | BERT-base | 110M | 0.918 | 0.887 | 0.565 |
| Full fine-tuning | RoBERTa-base | 125M | 0.928 | 0.905 | 0.643 |
| Prompting, 5 examples | Qwen2.5-0.5B (base) | 0 | 0.498 | 0.454 | 0.099 |
| Prompting, 5 examples | Qwen2.5-0.5B-Instruct | 0 | 0.390 | 0.321 | 0.000 |
| LoRA, 1 example per intent | Qwen2.5-0.5B-Instruct | 8.8M | 0.665 | 0.606 | 0.052 |
| LoRA, 10 examples per intent | Qwen2.5-0.5B-Instruct | 8.8M | 0.886 | 0.855 | 0.525 |
| LoRA, full training set (100 per intent) | Qwen2.5-0.5B-Instruct | 8.8M | **0.942** | **0.924** | **0.722** |

Every result, including the other training-set sizes, is in [`artifacts/clinc150_metrics_summary_lab4.csv`](artifacts/clinc150_metrics_summary_lab4.csv).

## Notebooks

| Notebook | Content |
|---|---|
| [`Lab_1_TFIDF_baseline`](Lab_1_TFIDF_baseline.ipynb) | Data, splits and metric shared by Labs 1–4; TF-IDF + logistic regression |
| [`Lab_2_Transformers`](Lab_2_Transformers.ipynb) | BERT and RoBERTa, full fine-tuning vs a frozen encoder, with the training loop written in PyTorch; attention maps |
| [`Lab_3_LLMs`](Lab_3_LLMs.ipynb) | Qwen2.5-0.5B base vs instruct, zero- and few-shot, classifying by scoring every label |
| [`Lab_4_LoRA`](Lab_4_LoRA.ipynb) | LoRA written from scratch (no `peft`) on every attention and MLP projection; one adapter per training-set size (1 to 100 examples per intent); constrained decoding |
| [`Lab_5_LLM_evaluation`](Lab_5/Lab_5_LLM_evaluation.ipynb) | MMLU, Belebele (English vs French), BBQ (gender identity) and CulturalBench-Easy; prompt variants, sample size, and a correction for the position bias |

## Running

The environment is managed with [uv](https://docs.astral.sh/uv/), with the library versions that produced the saved outputs:

```bash
uv sync
uv run jupyter lab
```

Run Labs 1 to 4 in order: each reads the splits and predictions of the earlier labs from `artifacts/`. Lab 5 runs on its own. Times on an M3 Max (MPS): Lab 1 about 2 minutes, Lab 2 about 45 minutes, Lab 3 about an hour, Lab 4 about 1 h 45 min, Lab 5 about 20 minutes plus the first data download.

The CLINC150 splits, per-example predictions, LoRA adapters and benchmark data are not committed: the notebooks regenerate or download them. The results are in the saved notebook outputs and in the summary files in `artifacts/` and `Lab_5/evaluation_outputs/`.

## Related

[SciFact claim verification](https://github.com/MartaTeo/Advanced_LLMs_Project-FineTuning_Qwen) (group project, in progress): LoRA fine-tuning of Qwen2.5-0.5B to check scientific claims against evidence from research abstracts.

---

These labs were done for the Advanced LLMs course of the Master in AI & Society at PSL (2026–27). The course's lab briefs and starter notebooks are not included.
