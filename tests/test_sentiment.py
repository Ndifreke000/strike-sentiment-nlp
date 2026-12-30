"""Every sentence here is invented for the tests. None is a real tweet."""
from pathlib import Path

import pandas as pd
import pytest

import sentiment as s

EXAMPLE = Path(__file__).parent.parent / "examples" / "invented_sentences.csv"


def label(text):
    return s.label_texts([text])["label"][0]


def test_cleaning_removes_links_usernames_and_retweet_mark():
    text = "RT @invented_name: Classes RESUME soon https://example.com/a"
    assert s.clean_text(text) == "classes resume soon"


def test_only_words_of_four_to_25_letters_are_kept():
    assert s.filter_words("the exam is on for students " + "a" * 26) == ["exam", "students"]


@pytest.mark.parametrize("score, expected", [
    (0.06, "Positive"), (0.05, "Neutral"), (-0.05, "Neutral"), (-0.06, "Negative"),
])
def test_label_limits_match_the_notebook(score, expected):
    assert s.label_score(score) == expected


def test_clear_sentences():
    assert label("I love this wonderful campus") == "Positive"
    assert label("This terrible delay ruined everything") == "Negative"
    assert label("The library opens on Tuesday") == "Neutral"


def test_known_limit_the_word_strike_alone_counts_as_negative():
    row = s.label_texts(["The strike started in February"]).iloc[0]
    assert row["score"] == -0.128
    assert row["label"] == "Negative"


def test_known_limit_the_word_not_is_dropped():
    assert label("Students are not happy") == "Positive"


def test_whole_run_on_the_invented_file():
    data = pd.read_csv(EXAMPLE)
    assert data["Text"].str.startswith("INVENTED: ").all()
    data = pd.concat([data, data.head(3)])
    result = s.analyse(data, topics=2, human_column="Label")
    assert (result["texts_read"], result["repeated_texts"]) == (27, 3)
    assert sum(result["vader_labels"].values()) == 27
    assert len(result["topics"]) == 2
    assert result["human_check"]["texts"] == 27
    assert 0 <= result["model"]["agreement_with_vader"] <= 1
    unique = s.analyse(data, topics=2, unique=True)
    assert unique["texts_used"] == 24
    assert unique["model"]["test_texts_also_in_training"] == 0


def test_missing_column_gives_a_clear_error():
    with pytest.raises(ValueError, match="No column named"):
        s.analyse(pd.DataFrame({"other": ["x"]}))
