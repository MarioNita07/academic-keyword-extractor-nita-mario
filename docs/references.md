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

## Libraries and documentation

- **Hugging Face Datasets**, loading local and remote JSON files:
  https://huggingface.co/docs/datasets/loading
  Used to load the Inspec `.jsonl` files directly, because the dataset's loading script
  is not supported by recent versions of the library.