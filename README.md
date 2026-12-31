# Academic Paper Keyword Extractor

A system that automatically extracts keywords and key phrases from research paper
abstracts. Six unsupervised methods and one fine-tuned transformer model are
implemented, evaluated on the Inspec dataset and available from the command line
for any new abstract.

## Methods

| Name in the CLI | Method | Type |
|---|---|---|
| `tfidf` | TF-IDF on noun-chunk candidates (IDF learned on the training split) | statistical, corpus-based |
| `rake` | RAKE (Rapid Automatic Keyword Extraction) | statistical, single document |
| `yake` | YAKE (Yet Another Keyword Extractor) | statistical, single document |
| `textrank` | TextRank (graph of words + PageRank) | graph-based |
| `keybert` | KeyBERT (sentence embeddings, `all-MiniLM-L6-v2`) | embedding-based |
| `keybert_mmr` | KeyBERT with Maximal Marginal Relevance (more diverse keyphrases) | embedding-based |
| `bert` | DistilBERT fine-tuned on Inspec for token classification (B / I / O labels) | supervised |

## Pipeline

Data loading (Inspec) → preprocessing (cleaning, spaCy tokenization, POS tags,
noun-chunk candidates of 1-3 words) → keyphrase extraction (7 methods) →
evaluation (Precision / Recall / F1 @5 and @10, exact match after Porter stemming).

## Results (Inspec test split, 500 abstracts)

| Method | P@5 | R@5 | F1@5 | P@10 | R@10 | F1@10 | Time / abstract (CPU) |
|---|---|---|---|---|---|---|---|
| TF-IDF | 0.191 | 0.124 | 0.141 | 0.191 | 0.239 | 0.200 | ~0.04 s |
| RAKE | 0.226 | 0.140 | 0.163 | 0.219 | 0.256 | 0.222 | ~0.001 s |
| YAKE | 0.228 | 0.148 | 0.168 | 0.182 | 0.227 | 0.190 | ~0.01 s |
| TextRank | 0.357 | 0.220 | 0.256 | 0.306 | 0.330 | 0.300 | ~0.03 s |
| KeyBERT | 0.343 | 0.220 | 0.252 | 0.286 | 0.333 | 0.290 | ~0.15 s |
| KeyBERT + MMR | 0.392 | 0.241 | 0.281 | 0.305 | 0.351 | 0.307 | ~0.15 s |
| **DistilBERT (fine-tuned)** | **0.512** | **0.283** | **0.345** | **0.447** | **0.361** | **0.382** | ~0.14 s |

- 21.3% of the gold keyphrases do not appear in the text, so no extractive method can
  reach a recall above 78.7% (recall ceiling).
- Figures, a qualitative comparison and an error analysis are in
  `notebooks/02_evaluation_results.ipynb`.

## Installation

Python 3.10 - 3.13 is required.

```bash
git clone https://github.com/MarioNita07/academic-keyword-extractor-nita-mario.git
cd academic-keyword-extractor-nita-mario

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
```

The Inspec dataset, the KeyBERT embedding model and the NLTK resources are downloaded
automatically and cached the first time they are needed, so the first run needs an
internet connection and takes longer.

**Fine-tuned model (only for the `bert` method):** download `distilbert-inspec.zip`
from the [model-v1 release](https://github.com/MarioNita07/academic-keyword-extractor-nita-mario/releases/tag/model-v1)
and unzip it so that the files (`config.json`, `model.safetensors`, ...) are directly
in `models/distilbert-inspec/`.

## Usage

All commands are run from the project folder.

**Extract keyphrases from any abstract** (given as text or as a `.txt` file):

```bash
python src/main.py extract --text "We propose a graph neural network for ..."
python src/main.py extract --file examples/abstract_physics.txt --methods textrank keybert_mmr --k 10
python src/main.py extract --file examples/abstract_physics.txt --methods all
```

- `--methods`: one or more of `tfidf`, `rake`, `yake`, `textrank`, `keybert`,
  `keybert_mmr`, `bert`, or `all` (default: `keybert_mmr`)
- `--k`: number of keyphrases (default: 10)

**Evaluate methods on the Inspec test split** (results saved in `results/evaluation_results.csv`):

```bash
python src/main.py evaluate --methods all --k 5 10
```

## Project structure

```
├── src/
│   ├── data_loading.py         # Inspec loading, tokens -> text
│   ├── dataset_statistics.py   # statistics used in the EDA
│   ├── preprocessing.py        # text cleaning, spaCy analysis, candidate phrases
│   ├── tfidf_extractor.py      
│   ├── rake_extractor.py       
│   ├── yake_extractor.py       
│   ├── textrank_extractor.py   
│   ├── keybert_extractor.py    
│   ├── bert_extractor.py       
│   ├── evaluation.py           # P / R / F1 @k, recall ceiling
│   └── main.py                 # command-line interface
├── notebooks/
│   ├── 01_eda.ipynb                     # dataset analysis
│   ├── 02_evaluation_results.ipynb      # results, figures, error analysis
│   └── 03_bert_finetuning_kaggle.ipynb  # DistilBERT training (run on Kaggle, GPU)
├── examples/      # arXiv abstracts from other domains
├── results/       # evaluation table and figures
├── docs/          # references
├── models/        # fine-tuned model (not in Git, see Installation)
└── requirements.txt
```

## Dataset

[Inspec](https://huggingface.co/datasets/midas/inspec) (Hulth, 2003): 2000 abstracts
of scientific papers with keyphrases annotated by people, split into 1000 training,
500 validation and 500 test abstracts. The raw `.jsonl` files are loaded directly,
because the dataset's loading script is not supported by recent versions of `datasets`.

## Limitations

- Only abstracts given as text or `.txt` files are supported; extracting the abstract
  from a PDF is left as future work.
- Keyphrases that do not appear in the text cannot be found by any of the methods.
- The fine-tuned model is trained only on Inspec, which is mostly computer science;
  it is weaker on other types of text.

## References

All sources (papers, libraries, datasets, example abstracts) are listed in
[`docs/references.md`](docs/references.md).