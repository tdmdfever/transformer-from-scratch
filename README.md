# Transformer from scratch: A GPT-style transformer in PyTorch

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
