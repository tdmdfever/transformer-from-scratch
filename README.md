# Transformer from scratch: A GPT-style transformer in PyTorch

Timing run: 12.9 s covered 200 steps and 2 evals (each about 130 steps' worth), plus loading and sample, giving ~0.025 to 0.028 s per step. For 10 to 12 minute training I use max_steps = 20000 and eval_interval=1000

Prediction (written before real run): Final validation loss of roughly 2.0. In 200 steps, the validation loss (~2.476) already fell slightly below the bigram's final validation loss (~2.4805) after 3000 steps. I expect the GPT valdation loss to continue to drop significantly over 20000 steps due to having 64 characters of context vs 1 as well as the new context and position embedding, but not to decrease much further due to still-limited parameter count and the possibility of overfitting with 20000 steps.

## Project Structure
```text
transformer-from-scratch/
├── README.md
├── requirements.txt
├── .gitignore
├── data/                  # gitignored: input.txt
├── papers/                # gitignored: the PDF
├── notes/
│   └── derivations.md     # the √d_k and masked-softmax derivations
├── src/
│   ├── data.py            # load text, char vocab, encode/decode, train/val split, get_batch
│   ├── model.py           # attention head, multi-head, feed-forward, block, positional encoding, full model + generate()
│   ├── train.py           # config, seeding, training loop, periodic val loss, saves the run
│   ├── sample.py          # load a checkpoint, print generated text
│   ├── run_experiment.py  # later: loops train.py over the experiment's configs and seeds
│   └── plot.py            # later: figures from saved results only
├── tests/
│   ├── test_data.py
│   └── test_model.py
└── results/
    └── <run_name>/        # config.json (with commit hash), history.json, sample.txt; *.pt stays gitignored
```
