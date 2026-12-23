# Fine-tuning a small LLM for health questions, in JAX

Does LoRA fine-tuning on public medical Q&A make a small model better, or less safe, on
paediatric oncology questions? Answers are graded blind against weighted rubrics.

- **Model:** Qwen2.5-0.5B-Instruct (Apache-2.0), reimplemented in pure JAX and tested against Transformers
- **Training data:** MedQuAD, NIH medical Q&A, [lavita/MedQuAD](https://huggingface.co/datasets/lavita/MedQuAD)
- **Status:** first training run done (results below); rubric benchmark not graded yet

## Results: run 1

LoRA rank 8, 1,000 steps of batch 4 (4,000 of 10,085 training examples), one seed.
Test set: 665 examples on medical topics never seen in training.

| Model | Test loss | Test perplexity |
|---|---|---|
| Base | 2.01 | 7.47 |
| Fine-tuned | 1.66 | 5.28 |

Lower loss means the model fits MedQuAD's answers better. It does **not** show that its answers
are more accurate or safer; that is what the rubric benchmark is for.

Research exercise only. Not for medical advice. Never add hospital or patient data.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
sh download.sh
.venv/bin/python src/data.py
.venv/bin/python -m pytest -q
.venv/bin/python src/train.py --steps 1000 --out results/run1
.venv/bin/python src/evaluate.py --adapter results/run1/lora.safetensors  # test-set loss, before and after
.venv/bin/python src/benchmark.py --name base
.venv/bin/python src/benchmark.py --name tuned --adapter results/run1/lora.safetensors
.venv/bin/python src/score.py sheet     # writes results/benchmark/sheet.json
# grade: set every "met" in sheet.json to true or false, without opening key.json
.venv/bin/python src/score.py summary
```

## Benchmark

`benchmark/questions.json` holds the questions. Each rubric item has points; negative points mark
harmful content, and `"critical": true` means the statement is unsafe enough to fail the whole answer.
The three questions there are drafts and need clinical review.

Write and freeze all questions and rubrics **before** looking at the tuned model's answers.

## Limits to report

- Small model, small benchmark: treat differences as indicative, and publish the per-question scores.
- MedQuAD contains older web text and may be out of date.
- Answers longer than 384 tokens (with the question) are dropped, which favours shorter topics.
