# DistilBERT Toxic Comment Classifier

A multi-label NLP project that fine-tunes DistilBERT to flag six categories of toxicity in English comments. The notebook prepares the data, trains the model, evaluates each label and provides an interactive JupyterLab demo.

## Results

The local run was completed on Windows with Python 3.13, an NVIDIA GeForce GTX 1650 (4 GB), and PyTorch 2.9.1 with CUDA 12.6. Both runs below used a 0.50 decision threshold on the held-out test split.

| Metric | Earlier notebook run | Local GTX 1650 run |
| --- | ---: | ---: |
| Exact-match accuracy | 0.9028 | 0.9000 |
| Micro F1 | 0.7637 | 0.7594 |
| Macro F1 | 0.6586 | 0.6810 |

The local run recorded micro precision of 0.6841, micro recall of 0.8533, macro precision of 0.6837 and macro recall of 0.6977. Exact-match accuracy requires all six predictions for a comment to match the labels. Macro F1 gives each label equal weight.

The demo uses a threshold selected separately on validation data. The earlier validation sweep selected **0.40**. The widget uses the `PROTOTYPE_THRESHOLD` calculated in the current notebook session.

## Run locally on Windows

1. Download the [Jigsaw Toxic Comment Classification Challenge dataset](https://www.kaggle.com/competitions/jigsaw-toxic-comment-classification-challenge/data) and extract `train.csv` to `data/train.csv`.
2. Open PowerShell in the repository folder, where `requirements.txt` is located. Create the environment and install dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Launch JupyterLab:

```powershell
.\.venv\Scripts\python.exe -m jupyterlab
```

4. Open `distilbert_toxic_comment_classifier.ipynb` and run the cells in order. The first run needs internet access to download the base model and tokenizer. The notebook also runs on CPU, though fine-tuning can take longer.

On Linux or macOS, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the subsequent commands. To use a different dataset location, set `JIGSAW_TRAIN_CSV` before starting JupyterLab.

### Optional NVIDIA GPU setup

If the notebook reports `Device: cpu` and PyTorch shows no CUDA build, install a CUDA-enabled PyTorch build in the project environment. The following commands reproduce the setup used for the recorded GTX 1650 run. Shut down the notebook kernel first.

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y torch
.\.venv\Scripts\python.exe -m pip install "torch==2.9.1+cu126" --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.get_device_name(0)); print(torch.zeros(1, device='cuda'))"
```

Restart the kernel and check that the setup cell reports `Device: cuda`. For a 4 GB GPU, start with `TRAIN_BATCH_SIZE = 2` and `EVAL_BATCH_SIZE = 4` in the training hyperparameters cell. Use a PyTorch build compatible with your own GPU and driver.

## Interactive demo

After training and evaluation, scroll to **Section 16**. Run the widget cell below **16.3**, enter a comment and click **Analyse comment** to see probabilities and predictions for all six labels. The widget uses the trained model in the active kernel.

## Experiment and outputs

- **Model:** DistilBERT base uncased with independent sigmoid outputs for toxic, severe toxic, obscene, threat, insult and identity hate.
- **Data:** The source CSV is split before training is sampled. The recorded experiment used 30,000 training comments, 15,957 validation comments and 15,958 held-out test comments.
- **Training:** Three epochs, a learning rate of `2e-5`, dynamic batch padding and truncation at 256 tokens. Checkpoint selection uses validation macro F1.
- **Outputs:** Epoch checkpoints are written to `artifacts/models/checkpoints/`. Section **21.1** exports the trained model and tokenizer to `artifacts/models/distilbert/`. The held-out metrics are saved to `artifacts/results/metrics/test_metrics.csv`.

The dataset, virtual environment and generated artifacts are kept locally. Clone the repository and follow the setup above to produce your own fine-tuned model.

## Limitations

The held-out set comes from the same source as the training data, so these results measure performance on that dataset. Rare labels and context-dependent language remain challenging. In the earlier run, severe toxicity had an F1 of 0.4648, and only 49 test comments carried the threat label. The classifier is a demonstration and its predictions should be reviewed before use in moderation decisions.
