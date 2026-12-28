"""RAKE: Rapid Automatic Keyword Extraction
The text is split into candidate phrases at stopwords and punctuation.
Each word gets a score from its frequency and from how many other words it
appears together with (degree); the score of a phrase is the sum of the
scores of its words.
This is a classic method that needs only the document itself (no corpus,
no training), so it works on any new abstract."""

import nltk
from rake_nltk import Rake

from preprocessing import clean_text

# NLTK resources needed by rake-nltk and the sentence tokenizer
NLTK_RESOURCES = {
    "corpora/stopwords": "stopwords",
    "tokenizers/punkt_tab": "punkt_tab",
}

def download_nltk_resources_if_missing():
    """Download the NLTK resources only if they are not already on the computer."""
    for resource_path, resource_name in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource_path)
        except LookupError:
            nltk.download(resource_name, quiet=True)


download_nltk_resources_if_missing()

# max_length=3 because about 91% of the Inspec keyphrases have 1-3 words.
# include_repeated_phrases=False: each phrase appears only once in the ranking.
rake = Rake(min_length=1, max_length=3, include_repeated_phrases=False)

def extract_keyphrases_rake(text: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the k phrases with the highest RAKE score"""
    rake.extract_keywords_from_text(clean_text(text))

    keyphrases = []
    # rake-nltk returns (score, phrase); the project convention is (phrase, score).
    for score, phrase in rake.get_ranked_phrases_with_scores()[:k]:
        keyphrases.append((phrase, score))
    return keyphrases

# check: keyphrases for one abstract, then evaluation on the test split.
if __name__ == "__main__":
    from data_loading import load_inspec_split
    from evaluation import evaluate_method

    test_documents = load_inspec_split("test")

    print("Top 10 RAKE keyphrases for the first test abstract:")
    for phrase, score in extract_keyphrases_rake(test_documents[0]["text"], k=10):
        print(round(score, 3), phrase)

    print("\nEvaluation on the test split (500 abstracts):")
    print(evaluate_method(extract_keyphrases_rake, test_documents))