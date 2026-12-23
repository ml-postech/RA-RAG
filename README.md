# RA-RAG: Retrieval-Augmented Generation with Estimation of Source Reliability (EMNLP 2025, main)

![RA-RAG](figs/ra-rag.jpg)

To address inherent limitations of standard RAG systems, which can inadvertently retrieve misinformation, we propose a multi-source framework, RA-RAG, that estimates source reliability and incorporates it into both the retrieval and answer generation processes. This framework addresses a critical gap in RAG systems, where the importance of source reliability in mitigating misinformation has largely been overlooked.

## Installation

Set up the environment and install dependencies:

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### AlignScore checkpoint

Reliability estimation filters answers with [AlignScore](https://github.com/yuh-zha/AlignScore),
which needs the pretrained **AlignScore-base** checkpoint (RoBERTa-base, ~2 GB).
The code loads it from `Alignscore/ckpt_dir/AlignScore-base.ckpt`, so download the
checkpoint to that exact path:

```bash
mkdir -p Alignscore/ckpt_dir
curl -L -o Alignscore/ckpt_dir/AlignScore-base.ckpt \
  https://huggingface.co/yzha/AlignScore/resolve/main/AlignScore-base.ckpt
```

The checkpoint is loaded automatically at run time, and the `roberta-base`
backbone is fetched from the Hugging Face Hub on first use.

## Dataset

The evaluation datasets are hosted on the Hugging Face Hub:
[**oppurity/RA-RAG**](https://huggingface.co/datasets/oppurity/RA-RAG).

Three datasets are provided: `NQ.json` (Natural Questions), `TQA.json` (TriviaQA),
and `HotpotQA.json` (HotpotQA), each with 1,600 questions. Each question carries
both reliable and unreliable evidence:

- `paraphrase`: passages supporting the **correct** answer (used by reliable sources)
- `counterfactual`: passages asserting a **wrong** answer (used by unreliable sources)

Download the files and place them under `dataset/`:

```python
from huggingface_hub import hf_hub_download
import shutil, os

os.makedirs("dataset", exist_ok=True)
for fn in ["NQ.json", "TQA.json", "HotpotQA.json"]:
    path = hf_hub_download(repo_id="oppurity/RA-RAG", filename=fn, repo_type="dataset")
    shutil.copy(path, f"dataset/{fn}")
```

You do not need to download retrieval results: the multi-source outputs under
`contriever_results/` are generated automatically on the first run.

## Usage

### Running RA-RAG

Once the dataset is in place (see [Dataset](#dataset)), run the provided shell scripts.
Each script builds the multi-source retrieval corpus and then runs the full RA-RAG
pipeline (reliability estimation, retrieval, and answer generation):

- **`main_beta_prior.sh`**: source reliabilities sampled from a beta prior
- **`main_adv_hammer_prior.sh`**: source reliabilities sampled from an adversary hammer prior

```bash
bash main_beta_prior.sh
# or
bash main_adv_hammer_prior.sh
```

The dataset used is set inside each script via `eval_dataset` (default: `./dataset/NQ.json`).

## Citation

If you find RA-RAG useful or use RA-RAG in your research, please cite it in your publications.

```bibtex
@inproceedings{hwang2025retrieval,
  title={Retrieval-augmented generation with estimation of source reliability},
  author={Hwang, Jeongyeon and Park, Junyoung and Park, Hyejin and Kim, Dongwoo and Park, Sangdon and Ok, Jungseul},
  booktitle={Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing},
  pages={34267--34291},
  year={2025}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
The code in `Alignscore/` is adapted from [AlignScore](https://github.com/yuh-zha/AlignScore), which is also released under the MIT License.
