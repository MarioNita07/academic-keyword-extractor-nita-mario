# References

Sources used in this project. Each entry says what it was used for.

## Dataset

- **Inspec**: A. Hulth, "Improved Automatic Keyword Extraction Given More Linguistic Knowledge", EMNLP 2003.
  Used as the main dataset: abstracts with human-annotated keyphrases, used for evaluation.
- **midas/inspec** (Hugging Face): https://huggingface.co/datasets/midas/inspec
  Version of Inspec used in the project (train / validation / test split, BIO tags,
  extractive and abstractive keyphrases). Introduced in D. Sahrawat et al.,
  "Keyphrase Extraction as Sequence Labeling Using Contextualized Embeddings", ECIR 2020
  (arXiv:1910.08840).

## Methods

- **Survey / TF-IDF baseline / evaluation**: K. S. Hasan and V. Ng, "Automatic Keyphrase
  Extraction: A Survey of the State of the Art", ACL 2014.
  TF-IDF as the standard baseline; noun phrases as candidates; Precision / Recall / F1@k.
- **RAKE**: S. Rose, D. Engel, N. Cramer and W. Cowley, "Automatic Keyword Extraction
  from Individual Documents", in *Text Mining: Applications and Theory*, Wiley, 2010.
  Implementation: rake-nltk (https://github.com/csurfer/rake-nltk).
- **YAKE**: R. Campos, V. Mangaravite, A. Pasquali, A. Jorge, C. Nunes and A. Jatowt,
  "YAKE! Keyword Extraction from Single Documents Using Multiple Local Features",
  Information Sciences, 2020.
  Implementation: yake (https://github.com/LIAAD/yake).
- **TextRank**: R. Mihalcea and P. Tarau, "TextRank: Bringing Order into Texts", EMNLP 2004.
  Implementation: pytextrank (https://github.com/DerwenAI/pytextrank).
- **KeyBERT**: M. Grootendorst, "KeyBERT: Minimal keyword extraction with BERT", 2020.
  https://github.com/MaartenGr/KeyBERT
  Embedding model: sentence-transformers/all-MiniLM-L6-v2 (Hugging Face).
- **MMR**: J. Carbonell and J. Goldstein, "The Use of MMR, Diversity-Based Reranking for
  Reordering Documents and Producing Summaries", SIGIR 1998.
- **Keyphrase extraction as sequence labeling**: D. Sahrawat et al., "Keyphrase Extraction
  as Sequence Labeling Using Contextualized Embeddings", ECIR 2020 (arXiv:1910.08840).
  Model: distilbert-base-uncased (Hugging Face), fine-tuned with the transformers Trainer.

## Libraries and documentation

- **Hugging Face Datasets**, loading local and remote JSON files:
  https://huggingface.co/docs/datasets/loading
  Used to load the Inspec `.jsonl` files directly, because the dataset's loading script
  is not supported by recent versions of the library.
- **spaCy**, Linguistic Features (POS tags, noun chunks): https://spacy.io/usage/linguistic-features
  Text analysis and candidate phrase generation.
- **scikit-learn**, TfidfVectorizer:
  https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html
  IDF values for the TF-IDF method.
- **NLTK**, Porter stemmer and stopwords: https://www.nltk.org
  Normalization in the evaluation; stopword list used by RAKE.

## Example abstracts (examples/)

Abstracts from outside Inspec, used to test the command-line interface on other domains.

- `abstract_computer_science.txt`: "Four Candidates Suffice in Small Electorates: Condorcet
  Winning Sets with Few Rankings or Few Voters", arXiv:2612.44599, https://arxiv.org/abs/2612.44599
- `abstract_physics.txt`: "Percolation and Hidden Structural Transitions in Amorphous Silicon",
  arXiv:2612.45105, https://arxiv.org/abs/2612.45105
- `abstract_statistics.txt`: "Minimum description length estimation for stochastic processes:
  resolvability on path space", arXiv:2612.45173, https://arxiv.org/abs/2612.45173
  (copied from the PDF, to test the cleaning of line breaks and PDF artifacts)