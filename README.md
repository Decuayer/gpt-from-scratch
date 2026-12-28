# GPT from Scratch

> **Archived learning project.** This repository is kept as a record and is not developed further. The later study project is [llm-from-scratch](https://github.com/Decuayer/llm-from-scratch).

A small character-level GPT in PyTorch, written while following Andrej Karpathy's lecture [*Let's build GPT: from scratch, in code, spelled out*](https://www.youtube.com/watch?v=kCc8FmEb1nY). The model code follows the lecture code closely; it is not an original architecture.

## Contents

| File | Purpose |
| --- | --- |
| `gpt_dev.ipynb` | Study notebook with notes in Turkish: tokenization, batching, self-attention, transformer blocks |
| `gpt.py` | Defines the model, trains it on a text file and saves the weights |
| `gpt_model.py` | The model classes only, imported by `infinite_gpt.py` |
| `infinite_gpt.py` | Loads saved weights and prints generated characters until you press Ctrl+C |
| `forsa.txt` | Short Turkish story used as training data by the scripts and the notebook |

## Model

| Setting | Value |
| --- | --- |
| Tokens | Single characters |
| Context length | 256 |
| Embedding size | 256 |
| Attention heads | 6 |
| Transformer blocks | 6 |
| Dropout | 0.2 |
| Parameters | 4.81 million with `forsa.txt` |

Differences from the lecture: Turkish training texts, a separate module for the model, and the script for continuous generation.

## Getting started

```bash
git clone https://github.com/Decuayer/gpt-from-scratch.git
cd gpt-from-scratch
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python gpt.py            # trains and writes model_forsa.pth
python infinite_gpt.py   # generates text, stop with Ctrl+C
```

`gpt.py` trains for 500 steps by default (`max_iters`). To use another text, change `input_file` in all three scripts and the file name in the notebook.

The installation, the full training run of 500 steps (about two minutes) and the generation script were checked on 28 December 2026 with Python 3.12 on an Apple silicon Mac.

## Known limitations

- The scripts choose `cuda`, or otherwise `mps`. They need a change to run on a computer with neither.
- No trained weights are included.
- `forsa.txt` has only about 8,000 characters. That is enough to try the code, but the model memorizes it: after 500 steps the training loss was 0.09 and the validation loss 4.53. For better results, use a much longer text that you are allowed to use.
- The model classes at the end of the notebook contain typing errors and are not used there. The working versions are in `gpt.py` and `gpt_model.py`.
- There are no automated tests.

## Sources and license

The author's own work in this repository is under the [MIT License](LICENSE). The license does **not** cover the following third-party material, which belongs to its authors and publishers:

- **Model code:** based on [karpathy/ng-video-lecture](https://github.com/karpathy/ng-video-lecture) by Andrej Karpathy.
- **Paper:** A. Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), 2017. A copy is in `NIPS-2017-attention-is-all-you-need-Paper.pdf`.
- **`forsa.txt`:** Ömer Seyfettin (1884–1920), *Forsa*, first published in *Büyük Mecmua* on 6 March 1919. The text comes from [Turkish Wikisource](https://tr.wikisource.org/w/index.php?title=Forsa&oldid=167612). The author died in 1920, so the story is in the public domain in Türkiye.
