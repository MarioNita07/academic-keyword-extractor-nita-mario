"""Text preprocessing shared by the extraction methods.
Source: spaCy documentation"""

import spacy

# the small English model is fast on CPU and contains everything needed

nlp = spacy.load("en_core_web_sm")

# Ligatures that often appear in text copied from pdf files.
LIGATURES = {
    "\ufb01": "fi",
    "\ufb02": "fl",
}

def clean_text(text: str) -> str:
    """Clean an abstract given by the user (typed in terminal or read from file.)
    
    - words split at end of line are joined back
    - ligatures from pdf copy paste are replaced with normal letters
    - new lines, tabs and repeated spaces become a single space"""
    text = text.replace("\r\n", "\n") # Windwos line endings
    text = text.replace("-\n", "") # word split at end of line

    for ligature, letters in LIGATURES.items():
        text = text.replace(ligature, letters)

    # split() without args splits on any whitespace
    return " ".join(text.split())

def parse_text(text: str):
    """Clean the text and analyse it with spaCy.
    Returns a spaCy Doc."""
    return nlp(clean_text(text))

# Parts of speech allowed at the start of a candidate phrase
# keyphrases are mostly nouns with adjectives in front of them
CANDIDATE_POS_TAGS = ["ADJ", "NOUN", "PROPN"]

# about 91% of the Inspec keyphrases have 1-3 words
MAX_CANDIDATE_WORDS = 3

def get_candidate_phrases(doc, max_words: int = MAX_CANDIDATE_WORDS) -> list[str]:
    """Build candidate keyphrases from the noun chunks of a spaCy Doc.
    
    1. leading words that are not adjectives or nouns are skipped
    2. sub-phrases of 1 to max_words words that end with the last word of the
    chunk are kept, e.g. "a new graphical user interface" gives
    "interface", "user interface" and "graphical user interface"."""
    candidates = []

    for chunk in doc.noun_chunks:
        start = chunk.start # index of first token of the chunk in the doc
        end = chunk.end # index right after the last token of the chunk

        # Skip leading words that are not adjectives or nouns.
        while start < end and doc[start].pos_ not in CANDIDATE_POS_TAGS:
            start += 1

        for number_of_words in range(1, max_words + 1):
            phrase_start = end - number_of_words
            if phrase_start < start:
                break # chunk shorter than number_of_words

            # A phrase must not start with a hyphen or other symbols
            if doc[phrase_start].pos_ not in CANDIDATE_POS_TAGS:
                continue

            # .text to keep original spacing
            phrase = doc[phrase_start:end].text.lower()
            if phrase not in candidates:
                candidates.append(phrase)

    return candidates

# check that shows what spaCy produces for one Inspec abstract
if __name__ == "__main__":
    from data_loading import load_inspec_split

    print(clean_text("A new repre-\nsentation   of\tgraphs"))

    first_document = load_inspec_split("test")[0]
    doc = parse_text(first_document["text"])

    print("\nFirst 15 tokens (text / part of speech / lemma):")
    for token in doc[:15]:
        print(token.text, "/", token.pos_, "/", token.lemma_)

    print("\nFirst 10 noun chunks:")
    for chunk in list(doc.noun_chunks)[:10]:
        print(chunk.text)

    print("\nCandidate phrases (first 15):")
    print(get_candidate_phrases(doc)[:15])

    # Candidate coverage: how many gold keyphrases are among the candidates.
    test_documents = load_inspec_split("test")
    found_keyphrases = 0
    total_keyphrases = 0
    for document in test_documents:
        candidates = get_candidate_phrases(parse_text(document["text"]))
        for phrase in document["keyphrases"] + document["absent_keyphrases"]:
            total_keyphrases += 1
            if phrase in candidates:
                found_keyphrases += 1

    print("\nGold keyphrases found among candidates (test):",
          round(100 * found_keyphrases / total_keyphrases, 1), "%")