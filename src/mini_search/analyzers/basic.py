import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

# one-time setup at first run: download stopwords
try:
    _ = stopwords.words("english")
except LookupError:
    nltk.download("stopwords")

STOP = set(stopwords.words("english"))
STEM = SnowballStemmer("english")

def analyze(text: str, use_stop=True, use_stem=False):
    tokens = re.findall(r"[A-Za-z0-9']+", (text or "").lower())
    if use_stop:
        tokens = [t for t in tokens if t not in STOP]
    if use_stem:
        tokens = [STEM.stem(t) for t in tokens]
    return tokens
