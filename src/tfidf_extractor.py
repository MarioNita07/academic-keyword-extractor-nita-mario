"""TF-IDF keyphrase extraction.
A candidate phrase is important if it appears often in the abstract (TF)
and rarely in the other abstracts of the collection (IDF).
TF-IDF is the standard baseline in keyphrase extraction, so the other
methods are compared against it."""

from sklearn.feature_extraction.text import TfidfVectorizer

from data_loading import load_inspec_split
from preprocessing import clean_text, parse_text, get_candidate_phrases

# Vectorizer is buily only once
tfidf_vectorizer = None

def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Learn the IDF value of every 1-3 word n-gram from the training abstracts.
    Only train is used because the evaluation uses the test split, so the test abstracts must not influence the IDF values.
    token_pattern is used because the default one ignores one-letter words and this one keeps them, 
    so phrases such as "u" (uranium) or "c language" are not lost."""
    train_texts = []
    for document in load_inspec_split("train"):
        train_texts.append(document["text"])

    vectorizer = TfidfVectorizer(ngram_range=(1, 3), token_pattern=r"(?u)\b\w+\b")
    vectorizer.fit(train_texts)
    return vectorizer

def get_tfidf_vectorizer() -> TfidfVectorizer:
    """Return the vectorizer, building it the first time this function is called."""
    # global lets the function to change the variable defined at the top of the file
    global tfidf_vectorizer
    if tfidf_vectorizer is None:
        tfidf_vectorizer = build_tfidf_vectorizer()
    return tfidf_vectorizer

def extract_keyphrases_tfidf(text: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the k candidate phrases of the text with the highest TF-IDF score."""
    vectorizer = get_tfidf_vectorizer()

    # the same tokenizer that built the vocab is used for the text and the candidates
    # so "real-time systems" is looked up as "real time systems"
    tokenize = vectorizer.build_tokenizer()
    text_tokens = " " + " ".join(tokenize(clean_text(text).lower())) + " "
    unseen_phrase_idf = max(vectorizer.idf_)

    scored_phrases = []
    for phrase in get_candidate_phrases(parse_text(text)):
        phrase_key = " ".join(tokenize(phrase))
        if phrase_key == "":
            continue

        term_frequency = text_tokens.count(" " + phrase_key + " ")

        if phrase_key in vectorizer.vocabulary_:
            idf = vectorizer.idf_[vectorizer.vocabulary_[phrase_key]]
        else:
            idf = unseen_phrase_idf

        scored_phrases.append((phrase, term_frequency * idf))

    # sort by score, highest to lowest
    scored_phrases.sort(key=lambda pair: pair[1], reverse=True)
    return scored_phrases[:k]

# check: keyphrases for one abstract, then evaluation on the test split.
if __name__ == "__main__":
    from evaluation import evaluate_method

    test_documents = load_inspec_split("test")
    first_text = test_documents[0]["text"]

    print("Top 10 TF-IDF keyphrases for the first test abstract:")
    for phrase, score in extract_keyphrases_tfidf(first_text, k=10):
        print(round(score, 3), phrase)

    print("\nEvaluation on the test split (500 abstracts):")
    print(evaluate_method(extract_keyphrases_tfidf, test_documents))