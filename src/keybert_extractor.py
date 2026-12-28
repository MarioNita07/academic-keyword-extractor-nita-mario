"""KeyBERT keyphrase extraction, with and without MMR (embeddings from Hugging Face)."""

from keybert import KeyBERT

from preprocessing import clean_text, parse_text, get_candidate_phrases, MAX_CANDIDATE_WORDS

# Small sentence-transformers model, becasue it runs fast on CPU
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# library default value
MMR_DIVERSITY = 0.5

keybert_model = KeyBERT(model=EMBEDDING_MODEL_NAME)

def extract_with_keybert(text: str, k: int, use_mmr: bool) -> list[tuple[str, float]]:
    """Rank the noun-chunk candidates of the text by their similarity to the whole text."""
    candidates = get_candidate_phrases(parse_text(text))
    if len(candidates) == 0:
        return []

    # keyphrase_ngram_range must allow 1-3 words, because KeyBERT drops candidates
    # longer than this range; stop_words=None, because the candidates are already clean.
    return keybert_model.extract_keywords(
        clean_text(text),
        candidates=candidates,
        keyphrase_ngram_range=(1, MAX_CANDIDATE_WORDS),
        stop_words=None,
        top_n=k,
        use_mmr=use_mmr,
        diversity=MMR_DIVERSITY,
    )

def extract_keyphrases_keybert(text: str, k: int = 10) -> list[tuple[str, float]]:
    """KeyBERT: the k candidates most similar to the abstract."""
    return extract_with_keybert(text, k, use_mmr=False)


def extract_keyphrases_keybert_mmr(text: str, k: int = 10) -> list[tuple[str, float]]:
    """KeyBERT + MMR: similar to the abstract, but different from each other."""
    return extract_with_keybert(text, k, use_mmr=True)


# check: keyphrases for one abstract, then evaluation of both variants.
if __name__ == "__main__":
    from data_loading import load_inspec_split
    from evaluation import evaluate_method

    test_documents = load_inspec_split("test")
    first_text = test_documents[0]["text"]

    print("Top 10 KeyBERT keyphrases for the first test abstract:")
    for phrase, score in extract_keyphrases_keybert(first_text, k=10):
        print(round(score, 4), phrase)

    print("\nTop 10 KeyBERT + MMR keyphrases for the first test abstract:")
    for phrase, score in extract_keyphrases_keybert_mmr(first_text, k=10):
        print(round(score, 4), phrase)

    print("\nEvaluation KeyBERT (500 abstracts):")
    print(evaluate_method(extract_keyphrases_keybert, test_documents))

    print("\nEvaluation KeyBERT + MMR (500 abstracts):")
    print(evaluate_method(extract_keyphrases_keybert_mmr, test_documents))