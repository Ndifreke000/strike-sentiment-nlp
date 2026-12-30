"""Label the sentiment of short texts, group them into topics, and test a model.

The steps and settings come from asuu_sentiment_analysis.ipynb. The labels are
made by VADER, a fixed list of scored words. The accuracy printed at the end is
therefore agreement with VADER, not agreement with people. Pass --human-column
to compare VADER with labels that people wrote.

Only totals are printed or saved. No text from the input is written out.
"""
import argparse
import json
import re
from functools import lru_cache

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import word_tokenize
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

LABELS = ["Negative", "Neutral", "Positive"]
NLTK_DATA = {
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "vader_lexicon": "sentiment/vader_lexicon.zip",
}


@lru_cache(maxsize=None)
def load_tools():
    """Fetch the NLTK word lists once, then return the stop words and VADER."""
    for name, path in NLTK_DATA.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)
    return frozenset(stopwords.words("english")), SentimentIntensityAnalyzer()


def clean_text(text):
    """Lower the case and remove links, usernames and the retweet mark."""
    text = re.sub(r"http\S+", "", str(text).lower())
    text = re.sub(r"^\s*rt\s+(?=@)", "", text)
    text = re.sub(r"@\w+:?", "", text)
    return " ".join(text.split())


def filter_words(cleaned):
    """Keep words of 4 to 25 characters that are not common English words."""
    stop_words, _ = load_tools()
    return [w for w in word_tokenize(cleaned) if w not in stop_words and 4 <= len(w) <= 25]


def vader_score(words):
    """VADER's overall score, from -1 (negative) to 1 (positive)."""
    return load_tools()[1].polarity_scores(" ".join(words))["compound"]


def label_score(score):
    if score > 0.05:
        return "Positive"
    return "Negative" if score < -0.05 else "Neutral"


def label_texts(texts):
    """Return one row per text: cleaned text, kept words, score and label."""
    out = pd.DataFrame({"clean": [clean_text(t) for t in texts]})
    out["words"] = out["clean"].map(filter_words)
    out["score"] = out["words"].map(vader_score)
    out["label"] = out["score"].map(label_score)
    return out


def find_topics(word_lists, topics=5, top=10):
    """Group the texts with LDA and return the main words of each topic."""
    vectorizer = CountVectorizer(max_features=1000, stop_words="english")
    counts = vectorizer.fit_transform(" ".join(words) for words in word_lists)
    lda = LatentDirichletAllocation(n_components=topics, random_state=42).fit(counts)
    names = vectorizer.get_feature_names_out()
    return [[str(names[i]) for i in row.argsort()[::-1][:top]] for row in lda.components_]


def check_model(clean, labels):
    """Train an SVM on 80% of the texts and compare it with VADER on the rest."""
    x_train, x_test, y_train, y_test = train_test_split(
        clean, labels, test_size=0.2, random_state=42
    )
    if y_train.nunique() < 2:
        raise ValueError("The training texts all have the same label, so no model can be trained.")
    tfidf = TfidfVectorizer(max_features=5000)
    model = SVC(kernel="linear").fit(tfidf.fit_transform(x_train), y_train)
    predicted = model.predict(tfidf.transform(x_test))
    return {
        "test_size": len(y_test),
        "agreement_with_vader": round(float(accuracy_score(y_test, predicted)), 4),
        "always_guess_commonest": round(float((y_test == y_train.mode()[0]).mean()), 4),
        "test_texts_also_in_training": int(x_test.isin(set(x_train)).sum()),
        "per_label": classification_report(
            y_test, predicted, labels=LABELS, output_dict=True, zero_division=0
        ),
    }


def analyse(data, text_column="Text", topics=5, unique=False, human_column=None):
    """Run every step on a table and return the totals."""
    for column in filter(None, (text_column, human_column)):
        if column not in data.columns:
            raise ValueError(f"No column named {column!r}.")
    data = data.dropna(subset=[text_column]).reset_index(drop=True)
    rows = label_texts(data[text_column])
    if human_column:
        rows["human"] = data[human_column].astype("string").str.strip().str.capitalize()
    result = {"texts_read": len(rows), "repeated_texts": int(rows["clean"].duplicated().sum())}
    if unique:
        rows = rows.drop_duplicates("clean").reset_index(drop=True)
    result["texts_used"] = len(rows)
    result["vader_labels"] = {k: int((rows["label"] == k).sum()) for k in LABELS}
    if human_column:
        known = rows[rows["human"].isin(LABELS)]
        if known.empty:
            raise ValueError(f"{human_column!r} has no positive, neutral or negative labels.")
        result["human_check"] = {
            "texts": len(known),
            "vader_agreement_with_people": round(float((known["label"] == known["human"]).mean()), 4),
        }
    result["topics"] = find_topics(rows["words"], topics)
    result["model"] = check_model(rows["clean"], rows["label"])
    return result


def print_result(result):
    print(f"Texts read: {result['texts_read']:,} ({result['repeated_texts']:,} repeats)")
    print(f"Texts used: {result['texts_used']:,}")
    print("\nLabels given by VADER")
    for name, count in result["vader_labels"].items():
        print(f"  {name:<9}{count:>7,}  {count / result['texts_used']:.1%}")
    if "human_check" in result:
        check = result["human_check"]
        print(f"\nVADER agrees with people on {check['vader_agreement_with_people']:.1%}"
              f" of {check['texts']:,} texts")
    print("\nTopics")
    for number, words in enumerate(result["topics"], 1):
        print(f"  {number}. {', '.join(words)}")
    model = result["model"]
    print(f"\nModel, tested on {model['test_size']:,} texts")
    print(f"  Agreement with VADER, not with people: {model['agreement_with_vader']:.1%}")
    print(f"  Always guessing the commonest label:   {model['always_guess_commonest']:.1%}")
    print(f"  Test texts that were also in training: {model['test_texts_also_in_training']:,}")
    if model["test_size"] < 100:
        print("  Fewer than 100 test texts: these figures mean very little.")


def main():
    parser = argparse.ArgumentParser(description="Sentiment and topics for a CSV of short texts.")
    parser.add_argument("csv")
    parser.add_argument("--text-column", default="Text")
    parser.add_argument("--human-column", help="column of labels written by people")
    parser.add_argument("--encoding", default="utf-8", help="the original file used ISO-8859-1")
    parser.add_argument("--topics", type=int, default=5)
    parser.add_argument("--unique", action="store_true", help="count each repeated text once")
    parser.add_argument("--json", metavar="FILE", help="also save the totals to a file")
    args = parser.parse_args()
    try:
        data = pd.read_csv(args.csv, encoding=args.encoding)
        result = analyse(data, args.text_column, args.topics, args.unique, args.human_column)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print_result(result)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump(result, file, indent=2)


if __name__ == "__main__":
    main()
