# Sentiment of tweets during the ASUU strike in Nigeria

ASUU is the union of university lecturers in Nigeria. It was on strike in 2022, and students, parents and lecturers argued about it on Twitter. This project takes 10,000 of those tweets, gives each one a mood label, groups them into five topics and trains a model to repeat the labels.

- `asuu_sentiment_analysis.ipynb` is the original analysis, run in Google Colab.
- `sentiment.py` runs the same method on any CSV with a text column.

## What was found

**The model matched VADER's labels on 92% of 2,000 test tweets.** VADER is a fixed list of words with mood scores. It made every label, and no person checked them. So 92% says how well the model copies VADER. It does not say how often the label is what a person would choose, and that has not been measured. Always guessing "negative" would match 53.5%.

The model trained on 8,000 tweets and was tested on the other 2,000:

| VADER label | Precision | Recall | F1 | Test tweets |
|---|---|---|---|---|
| Negative | 0.94 | 0.96 | 0.95 | 1,070 |
| Neutral | 0.87 | 0.92 | 0.90 | 386 |
| Positive | 0.94 | 0.86 | 0.90 | 544 |

The notebook did not save the label counts for all 10,000 tweets, so the counts here are for the test set only.

**Read the negative count with care.** VADER scores the word "strike" as negative. A tweet with "strike" and no other scored word gets -0.128, which is enough to be labelled negative, even if it only reports news.

**Five topics.** The topic model gives lists of words. The descriptions are my reading of them.

| Topic | Main words | About |
|---|---|---|
| 1 | make, money, students, school, want | Money and students |
| 2 | university, appeal, consider, resume, religious, body | Appeals to end the strike |
| 3 | today, agreement, president, soon, tinubu | Politics and the agreement |
| 4 | protest, sokoto, missing, people, killing | Protest and violence in the news |
| 5 | jamb, transcript, result, admission, unilag | Exams, results and admission |

![Bar chart of the ten most common words, led by asuu and strike](images/top_words.png)

## How it works

1. Lower the case, remove links and split the tweet into words.
2. Remove common English words, and keep words of 4 to 25 characters.
3. Score the words with VADER. Above 0.05 is positive, below -0.05 is negative, and the rest is neutral.
4. Group the tweets into five topics with LDA.
5. Turn the text into numbers with TF-IDF, train a support vector machine on 80% and test it on 20%.

The notebook also tried AFINN and a ready-made DistilBERT model. Neither was used for the labels or the 92%. A search over nine model settings gave the same scores as the first model.

## Run it

You need Python 3.10 or newer. The first run downloads three small NLTK word lists.

```
git clone https://github.com/Ndifreke000/Sentiment-Analysis-of-students-during-ASUU-Strike-in-Nigeria.git
cd Sentiment-Analysis-of-students-during-ASUU-Strike-in-Nigeria
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python sentiment.py examples/invented_sentences.csv --human-column Label --topics 2
```

The example file holds 24 invented sentences, not tweets. It only shows that the script works, so its scores mean nothing.

For your own file:

```
.venv/bin/python sentiment.py my_texts.csv --text-column Text
```

- `--human-column NAME` compares VADER with labels that people wrote (positive, neutral or negative).
- `--unique` counts each repeated text once.
- `--encoding ISO-8859-1` is for older files. The original tweets needed it.
- `--json FILE` saves the totals.

The script prints totals and topic words, never whole texts. It differs from the notebook in one way: it removes usernames and the "RT" mark before anything else.

Run the tests with `.venv/bin/python -m pytest -q`.

## Limits

- **The tweets are not here.** The file `asuu-finall.csv` is not in this repo, so the 92% cannot be reproduced from it. The numbers above come from the saved notebook outputs.
- **Repeats probably raise the 92%.** Many of the tweets are retweets, and they were not removed. Copies of one tweet can land in both the training and the test set. The script counts this, and `--unique` prevents exact copies.
- **"Not" is lost.** The cleaning removes "not" and "no" before scoring, so "not happy" is scored as "happy". It also removes short words such as "bad" and "sad".
- **Language.** VADER was built for English social media, not for Nigerian English or Pidgin.
- **Not only students.** Nothing in the data says who is a student. News outlets and politicians are in it too.
- **A short window.** The dates that were visible in the notebook are 15 and 16 May 2022. The notebook does not study change over time.

## Privacy

Tweets and usernames were removed from the saved notebook outputs. The code, the charts and the totals are unchanged, apart from one username hidden in the topic list. `.gitignore` keeps CSV files out of the repo.
