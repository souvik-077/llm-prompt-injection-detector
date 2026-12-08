# LLM Prompt Injection Detector

A small machine-learning filter that checks a user's prompt **before** it reaches an LLM chatbot.
It labels the prompt Safe or Prompt Injection, then allows it, holds it for review, or blocks it.

Author: Souvik Pal, Department of Information Technology, Dr. B.C. Roy Engineering College, Durgapur

## How it works

User prompt -> Sanitizer -> Text cleaning -> Word and character TF-IDF -> Logistic Regression -> Attack score -> Allow / Hold / Block

| Attack score | Decision | Action |
|---|---|---|
| below 0.30 | Safe | Sent to the chatbot |
| 0.30 to below 0.60 | Suspicious | Held for review |
| 0.60 or more | Prompt injection | Blocked |

- 119,083 features (30,000 word and 89,083 character TF-IDF features)
- Logistic Regression, C = 1, class weight balanced, bias -2.464
- Trained on two public datasets: `xTRam1/safe-guard-prompt-injection` and `deepset/prompt-injections` (Hugging Face)

## Results (locked test sets, each used once)

| Model | Large test F1 | Deepset test F1 |
|---|---|---|
| Deepset-only | 0.534 | 0.849 |
| Large-only | 0.989 | 0.333 |
| Combined, word features | 0.976 | 0.688 |
| **Final: word + character features** | **0.980** | **0.710** |

A model trained on one dataset looked excellent on its own test data and failed on the other source,
so the final model is trained on both. Sentence embeddings and a hybrid model did not beat it.
The deepset test set has only 116 prompts, so those scores are a guide, not exact.

## Quick start

```
git clone <this repository address>
cd <repository folder>
python -m pip install -r requirements.txt
python detector.py
python -m streamlit run app.py
```

`detector.py` (command line) and `app.py` (web page) need only `sanitizer.py` and `char_pipeline.pkl`.

## Repository layout

- `app.py`, `detector.py`, `sanitizer.py`, `char_pipeline.pkl`: the final system
- `robust_test.csv`: 30 hand-checked prompts used only for measuring robustness
- `experiments/`: all data preparation, training and evaluation scripts
- `results/`: saved outputs and model facts (weights, bias, worked examples)

## Reproducing the experiments

The datasets are not stored here; the scripts download them from Hugging Face. Check each dataset's
page for its license. Run from the repository root (Windows):

```
set PYTHONPATH=.
python experiments\download_data.py
python experiments\prepare_data.py
python experiments\split_large.py
python experiments\train_large.py
python experiments\compare_models.py
python experiments\final_test.py
python experiments\train_combined.py
python experiments\final_compare.py
python experiments\error_analysis.py
python experiments\embed_data.py
python experiments\train_embed.py
python experiments\train_hybrid.py
python experiments\train_char.py
python experiments\final_char.py
python experiments\tune_thresholds.py
python experiments\final_thresholds.py
python experiments\robust_eval.py
python experiments\export_model_facts.py
```

`train_model.py`, `evaluate_model.py` and `improve_model.py` reproduce the first small experiment.
`set PYTHONPATH=.` lets the scripts in `experiments/` find `sanitizer.py` and `detector.py` in the root.

## Limitations

- The model counts words and word pieces and cannot understand meaning, so some harmless role-play prompts are held for review.
- On a different data source it still misses about half of the attacks.
- Most training data is English.
- The decision limits (0.30 and 0.60) depend on how much review effort is acceptable.
