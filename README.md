# DistilBERT Toxic Comment Classifier

A multi-label NLP experiment that fine-tunes DistilBERT to flag six categories of toxicity in English comments. The notebook builds training and evaluation splits, reports errors by label and provides a local Jupyter widget for trying new text.

## Run locally

Use Python 3.11 or 3.12. A CUDA GPU is recommended for fine-tuning. Choose a PyTorch build that supports your hardware if you need GPU acceleration. The notebook also supports a CPU device, where the full training run can take considerably longer.

1. Download the [Jigsaw training CSV](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data) and extract `train.csv` into `data/`.
2. From the project root in Windows PowerShell, create the environment and launch JupyterLab:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

3. Open `distilbert_toxic_comment_classifier.ipynb` and run it top to bottom. First run requires internet access to download the base model and tokenizer. Checkpoints, model files and generated reports go under `artifacts/`.

On Linux and macOS, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the remaining commands. To use a CSV at another location, set `JIGSAW_TRAIN_CSV` before starting Jupyter.

The repository includes the workflow and an aggregate results summary. Obtain the dataset separately and run the notebook to generate the fine-tuned weights.

## Experiment

- **Model:** DistilBERT base uncased, fine-tuned with independent sigmoid outputs for toxic, severe toxic, obscene, threat, insult and identity hate.
- **Data:** Split the source training CSV before sampling. The recorded run used 30,000 training comments, 15,957 validation comments and 15,958 held-out test comments. Training retained positive examples and sampled non-toxic examples from the training pool.
- **Training:** Three epochs, a learning rate of `2e-5`, dynamic batch padding and truncation at 256 tokens. Model checkpoint selection used validation macro F1.

## Recorded results

These figures are from the prior notebook run, at a **0.50 threshold** on its held-out test split.

| Metric | Score |
| --- | ---: |
| Exact-match accuracy | 0.9028 |
| Micro F1 | 0.7637 |
| Macro F1 | 0.6586 |

The demo used **0.40**, selected by a separate validation sweep that recorded macro F1 of **0.6530**. The held-out numbers above are for **0.50**. Severe toxicity had the lowest held-out label F1 at **0.4648**. The threat label had only **49** positive examples in the test split.

## Limitations

Training uses a sampled dataset, and the held-out set comes from the same source. Comments beyond 256 tokens are truncated. Label imbalance and context-dependent language make errors likely, especially on rare categories or language outside the dataset. This prototype supports evaluation and exploration. Human review is appropriate before acting on a prediction.
