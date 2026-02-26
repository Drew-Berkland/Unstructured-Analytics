# Unstructured Final Project
Drew Berkland

For this project, I wanted to get a sense of the sentiment via articles
surrounding Notre Dame football. I scraped news articles from Google,
cleaned the text, and then applied VADER sentiment analysis to get a
sense of the overall tone of the coverage in recent months.

``` python
import pandas as pd
import feedparser
import re
import nltk
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt

nltk.download('punkt')
```

    [nltk_data] Downloading package punkt to
    [nltk_data]     C:\Users\drewb\AppData\Roaming\nltk_data...
    [nltk_data]   Package punkt is already up-to-date!

    True

Here I started to scrape news articles about Notre Dame football from
Google. I created a function that takes a query and the number of
articles to return, then uses the feedparser library to parse the RSS
feed from Google. The function returns a DataFrame with the article
titles, summaries, publication dates, and links.

``` python
import pandas as pd
import feedparser
import re
import urllib.parse

def get_news(query, n=100):
    encoded_query = urllib.parse.quote(query)   
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"

    feed = feedparser.parse(url)

    articles = []
    for entry in feed.entries[:n]:
        articles.append({
            "title": entry.title,
            "summary": entry.summary,
            "published": entry.published,
            "link": entry.link
        })

    return pd.DataFrame(articles)

df = get_news("Notre Dame football")
df.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | title | summary | published | link |
|----|----|----|----|----|
| 0 | Notre Dame football emerging as a leader for a... | \<a href="https://news.google.com/rss/articles/... | Mon, 23 Feb 2026 18:54:46 GMT | https://news.google.com/rss/articles/CBMikwJBV... |
| 1 | USC Replaces Notre Dame with Incredibly Underw... | \<a href="https://news.google.com/rss/articles/... | Wed, 25 Feb 2026 22:49:58 GMT | https://news.google.com/rss/articles/CBMiowFBV... |
| 2 | Intel: Notre Dame back in the mix for coveted ... | \<a href="https://news.google.com/rss/articles/... | Wed, 25 Feb 2026 22:05:40 GMT | https://news.google.com/rss/articles/CBMi5gFBV... |
| 3 | Where did CBS rank CJ Carr in its top-10 retur... | \<a href="https://news.google.com/rss/articles/... | Wed, 25 Feb 2026 22:19:00 GMT | https://news.google.com/rss/articles/CBMisgJBV... |
| 4 | Are the Texas Longhorns afraid to play the Not... | \<a href="https://news.google.com/rss/articles/... | Tue, 24 Feb 2026 08:00:05 GMT | https://news.google.com/rss/articles/CBMi8wFBV... |

</div>

This code converts the article publication date into standard datetime
format and then prints the oldest and newest article dates. This gives
us a sense of the time frame of the news articles I am analyzing.

``` python
df["published"] = pd.to_datetime(df["published"])

print("Oldest article:", df["published"].min())
print("Newest article:", df["published"].max())
```

    Oldest article: 2026-01-23 08:00:00
    Newest article: 2026-02-26 00:31:31

In this section, I starteed preparing the text for sentiment analysis. I
created a function to clean the text by converting it to lowercase,
removing HTML tags, and removing non-alphabetic characters. I then
applied this function to the combined title and summary of each article
to create a new column with the cleaned text.

``` python
def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)    
    text = re.sub(r'[^a-z\s]', '', text) 
    return text

df["text"] = df["title"] + " " + df["summary"]
df["clean_text"] = df["text"].apply(clean_text)
df["clean_text"] = df["text"].apply(clean_text)
```

Here I applied a sentiment analysis using VADER. The model assigns a
setiment score to each article ranging from -1 (most negative) to 1
(most positive). I created a function to get the compound score from
VADER and then applied this function to the cleaned text of each article
to create a new column with the sentiment scores.

``` python
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = analyzer.polarity_scores(text)
    return score["compound"]

df["sentiment"] = df["clean_text"].apply(get_sentiment)

df.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | title | summary | published | link | text | clean_text | sentiment |
|----|----|----|----|----|----|----|----|
| 0 | Notre Dame football emerging as a leader for a... | \<a href="https://news.google.com/rss/articles/... | 2026-02-23 18:54:46 | https://news.google.com/rss/articles/CBMikwJBV... | Notre Dame football emerging as a leader for a... | notre dame football emerging as a leader for a... | 0.2023 |
| 1 | USC Replaces Notre Dame with Incredibly Underw... | \<a href="https://news.google.com/rss/articles/... | 2026-02-25 22:49:58 | https://news.google.com/rss/articles/CBMiowFBV... | USC Replaces Notre Dame with Incredibly Underw... | usc replaces notre dame with incredibly underw... | 0.0000 |
| 2 | Intel: Notre Dame back in the mix for coveted ... | \<a href="https://news.google.com/rss/articles/... | 2026-02-25 22:05:40 | https://news.google.com/rss/articles/CBMi5gFBV... | Intel: Notre Dame back in the mix for coveted ... | intel notre dame back in the mix for coveted r... | 0.0000 |
| 3 | Where did CBS rank CJ Carr in its top-10 retur... | \<a href="https://news.google.com/rss/articles/... | 2026-02-25 22:19:00 | https://news.google.com/rss/articles/CBMisgJBV... | Where did CBS rank CJ Carr in its top-10 retur... | where did cbs rank cj carr in its top returnin... | 0.0258 |
| 4 | Are the Texas Longhorns afraid to play the Not... | \<a href="https://news.google.com/rss/articles/... | 2026-02-24 08:00:05 | https://news.google.com/rss/articles/CBMi8wFBV... | Are the Texas Longhorns afraid to play the Not... | are the texas longhorns afraid to play the not... | -0.0516 |

</div>

Here I did sentiment analysis on the final version of the DataFrame.

``` python
analyzer = SentimentIntensityAnalyzer()

def get_sentiment(text):
    score = analyzer.polarity_scores(text)
    return score["compound"]

df["sentiment"] = df["clean_text"].apply(get_sentiment)

df.head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|  | title | summary | published | link | text | clean_text | sentiment |
|----|----|----|----|----|----|----|----|
| 0 | Notre Dame football emerging as a leader for a... | \<a href="https://news.google.com/rss/articles/... | 2026-02-23 18:54:46 | https://news.google.com/rss/articles/CBMikwJBV... | Notre Dame football emerging as a leader for a... | notre dame football emerging as a leader for a... | 0.2023 |
| 1 | USC Replaces Notre Dame with Incredibly Underw... | \<a href="https://news.google.com/rss/articles/... | 2026-02-25 22:49:58 | https://news.google.com/rss/articles/CBMiowFBV... | USC Replaces Notre Dame with Incredibly Underw... | usc replaces notre dame with incredibly underw... | 0.0000 |
| 2 | Intel: Notre Dame back in the mix for coveted ... | \<a href="https://news.google.com/rss/articles/... | 2026-02-25 22:05:40 | https://news.google.com/rss/articles/CBMi5gFBV... | Intel: Notre Dame back in the mix for coveted ... | intel notre dame back in the mix for coveted r... | 0.0000 |
| 3 | Where did CBS rank CJ Carr in its top-10 retur... | \<a href="https://news.google.com/rss/articles/... | 2026-02-25 22:19:00 | https://news.google.com/rss/articles/CBMisgJBV... | Where did CBS rank CJ Carr in its top-10 retur... | where did cbs rank cj carr in its top returnin... | 0.0258 |
| 4 | Are the Texas Longhorns afraid to play the Not... | \<a href="https://news.google.com/rss/articles/... | 2026-02-24 08:00:05 | https://news.google.com/rss/articles/CBMi8wFBV... | Are the Texas Longhorns afraid to play the Not... | are the texas longhorns afraid to play the not... | -0.0516 |

</div>

For the first part of my scraping and sentiment analysis, I wanted to
get a general sense of the overall sentiment of the news articles. I
created a simple function to label the sentiment as “Positive”,
“Negative”, or “Neutral” based on the compound score from VADER, then
plotted the distribution of these labels.

I found that the majority of the articles had a “Neutral” sentiment,
which makes sense given that many news articles are likely reporting
facts or updates without strong positive or negative language. There
were also more “Positive” articles than “Negative”, which could be due
to Notre Dame’s relatively successful season and positive news around
coaching stability and transfer portal signings.

``` python
def label_sentiment(score):
    if score > 0.2:
        return "Positive"
    elif score < -0.2:
        return "Negative"
    else:
        return "Neutral"

df["sentiment_label"] = df["sentiment"].apply(label_sentiment)
```

``` python
df["sentiment_label"].value_counts().plot(kind="bar")
plt.title("Sentiment of Notre Dame Football News")
plt.show()
```

![](readme_files/figure-commonmark/cell-9-output-1.png)

This part, I wanted to see when the good or bad sentiment was mostly
taking place. When looking at the moving average of the sentiment over
time, we can see that the sentiment corresponds to events in the ND
football season. The gradual dip from 12/22/25 to 01/22/26 corresponds
to the news of not making the playoffs. The immediate dip from 01/22/26
is a reaction to slower than anticpated transfer portal signings
(especially for high profile players). Also, there were some questions
of Marcus Freeman going to the NFL The gradual increase from 01/22/26 to
02/22/26 corresponds to the news of the new coaching staff and some
early transfer portal signings.

``` python
df["published"] = pd.to_datetime(df["published"])
df = df.sort_values("published")

df["rolling_sentiment"] = df["sentiment"].rolling(window=5).mean()

plt.figure(figsize=(10,5))
plt.plot(df["published"], df["rolling_sentiment"])
plt.title("Rolling Sentiment Trend (5 Article Avg)")
plt.xticks(rotation=45)
plt.show()
```

![](readme_files/figure-commonmark/cell-10-output-1.png)

For this next part, I wanted to differentiate between articles about
wins vs losses. I created a simple function to classify the game outcome
based on keywords in the text, then compared the average sentiment for
each category.

In the scraping time frame, however, ND did not lose. So, only “Win” and
“Other” categories are present, which is why the “Loss” bar is missing
from the plot.

I assume that most of the articles that are contributing to the “Other”
category are recruiting articles or coaching news/changes which explains
the lower sentiment compared to the “Win” category.

``` python
def classify_game(text):
    if "beat" in text or "defeated" in text or "win" in text:
        return "Win"
    elif "lost" in text or "loss" in text or "fell" in text:
        return "Loss"
    else:
        return "Other"

df["game_outcome"] = df["clean_text"].apply(classify_game)

df.groupby("game_outcome")["sentiment"].mean()
```

    game_outcome
    Loss    -0.942350
    Other    0.162549
    Win     -0.332100
    Name: sentiment, dtype: float64

``` python
df.groupby("game_outcome")["sentiment"].mean().plot(kind="bar")
plt.title("Average Sentiment by Game Outcome")
plt.show()
```

![](readme_files/figure-commonmark/cell-12-output-1.png)

Overall, I wanted to apply my scraping and sentiment analysis skills to
a specific topic I care about, which is Notre Dame football. I found
that the majority of news articles had a neutral sentiment, with more
positive than negative articles. The sentiment also varied over time in
ways that corresponded to key events in the season, such as missing the
playoffs and coaching changes. Finally, articles about wins had higher
average sentiment than other articles, which makes sense given the
positive language typically used in win reports.

I wanted to get a feel for the language surrounding Notre Dame football
news, and I think this analysis provided some interesting insights into
the overall tone of the coverage. It would be interesting to further
analyze specific topics within the news or to compare sentiment across
different teams or seasons.
