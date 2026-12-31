"""TextRank keyphrase extraction (pytextrank, a spaCy pipeline component)."""

import spacy
import contextlib
import io

# pytextrank prints the path of its package when it is imported, so its output is redirected to an unused buffer.
with contextlib.redirect_stdout(io.StringIO()):
    import pytextrank # registers the "textrank" component in spaCy

from preprocessing import clean_text, CANDIDATE_POS_TAGS, MAX_CANDIDATE_WORDS

# a separate spaCy model is used, because adding TextRank to the shared one
# would slow down the other methods that only need noun chunks
textrank_nlp = spacy.load("en_core_web_sm")
textrank_nlp.add_pipe("textrank")

def extract_keyphrases_textrank(text: str, k: int = 10) -> list[tuple[str, float]]:
    """Return the k phrases with the highest TextRank score."""
    doc = textrank_nlp(clean_text(text))

    keyphrases = []
    for phrase in doc._.phrases: # already sorted from best to worst
        span = phrase.chunks[0] # first occurence of the phrase in the text

        # Leading words like "a" or "the" are skipped, as for the candidates
        start = span.start
        while start < span.end and doc[start].pos_ not in CANDIDATE_POS_TAGS:
            start += 1
        words = doc[start:span.end]

        # Only 1-3 word phrases are kept, like for other methods
        if 1 <= len(words) <= MAX_CANDIDATE_WORDS:
            keyphrases.append((words.text.lower(), phrase.rank))

        if len(keyphrases) == k:
            break

    return keyphrases

# check: keyphrases for one abstract, then evaluation on the test split.
if __name__ == "__main__":
    from data_loading import load_inspec_split
    from evaluation import evaluate_method

    test_documents = load_inspec_split("test")

    print("Top 10 TextRank keyphrases for the first test abstract:")
    for phrase, score in extract_keyphrases_textrank(test_documents[0]["text"], k=10):
        print(round(score, 4), phrase)

    print("\nEvaluation on the test split (500 abstracts):")
    print(evaluate_method(extract_keyphrases_textrank, test_documents))