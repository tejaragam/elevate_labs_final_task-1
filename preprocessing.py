# utils/preprocessing.py
"""
Preprocessing utilities for Fake News Detector.

Contains:
- load_dataset(path): loads dataset from CSV, or returns an in-memory sample if not found.
- clean_text(text): performs safe cleaning (lowercase, remove urls, punctuation, numbers, stopwords).
- get_label_name(label): converts numeric label to human-readable label.
"""

import os
import re
import pandas as pd
import string

# Optional: use nltk stopwords
try:
    import nltk
    from nltk.corpus import stopwords
    nltk.data.find("corpora/stopwords")
except Exception:
    import nltk
    nltk.download("stopwords")
    from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("english"))

SAMPLE_DATA = [
    # id, title, text, label (0 = real, 1 = fake)
    (1, "Government rolls out new healthcare program", "The government announced a new healthcare program to support clinics.", 0),
    (2, "Scientist claims cure for aging discovered", "A viral claim says scientist discovered cure for ageing; sources not reliable.", 1),
    (3, "Stocks rally after tech earnings beat estimates", "Major tech companies reported quarterly earnings that beat analyst estimates.", 0),
    (4, "Miracle herb can cure diabetes overnight", "Social media post promises diabetes cure through a single herb; no evidence.", 1),
    (5, "City opens new public park near river", "A new public park with walking trails opened near the riverfront.", 0),
    (6, "Celebrity secretly runs for president", "A rumor that a celebrity is planning a secret campaign surfaced on blogs.", 1),
    (7, "Local school achieves top marks in exams", "Students and teachers celebrated after top exam results were published.", 0),
    (8, "Alien base found in remote mountains", "A conspiracy forum posted alleged pictures of an alien base in remote mountains.", 1),
    (9, "New renewable energy plant inaugurated", "Officials inaugurated a new solar and wind combined plant to reduce emissions.", 0),
    (10, "Drinking lemon water prevents cancer", "A widely spread message claims lemon water prevents cancer; it's false.", 1),
    (11, "University students win national hackathon", "Student teams took top positions in the national hackathon event.", 0),
    (12, "Government to ban all smartphones tomorrow", "Clickbait says government will ban smartphones — not true.", 1),
    (13, "New bus route reduces commute time", "A revised bus route reduced commuting time for many workers.", 0),
    (14, "Secret ingredient in fast food causes immortality", "A hoax claims a fast food chain uses ingredient for immortality.", 1),
    (15, "Hospital adds new emergency wing", "A new emergency wing will expand hospital capacity and reduce wait times.", 0),
    (16, "Drink water at midnight to double IQ", "Meme claims water at midnight increases intelligence; false.", 1),
    (17, "City plants 10,000 trees in a year", "Tree plantation drive completed planting 10,000 new trees.", 0),
    (18, "Study proves time travel possible using phone", "Fake story: time travel using smartphones, not credible.", 1),
    (19, "Farmers get access to low-interest loans", "Agricultural loans were announced by authorities to support farmers.", 0),
    (20, "Cure for common cold discovered in herbs", "An unverified herbal cure for common cold circulated widely.", 1),
]

def load_dataset(path: str = "dataset.csv") -> pd.DataFrame:
    """
    Load CSV dataset if available, otherwise return a sample DataFrame.

    Args:
        path: path to CSV file. Expected columns: title, text, label (0 or 1).

    Returns:
        pandas.DataFrame with columns ['title','text','label'].
    """
    if os.path.exists(path):
        df = pd.read_csv(path)
        # Normalize columns: if combined content column exists, keep it
        if 'label' not in df.columns:
            raise ValueError("Dataset must contain a 'label' column (0=real,1=fake).")
        # Ensure required columns exist
        if 'title' not in df.columns and 'text' not in df.columns and 'content' not in df.columns:
            raise ValueError("Dataset must contain 'title' and/or 'text' or 'content' column.")
        return df
    else:
        # Build sample DataFrame
        df = pd.DataFrame(SAMPLE_DATA, columns=['id', 'title', 'text', 'label'])
        return df[['title', 'text', 'label']]

def clean_text(text: str) -> str:
    """
    Clean a single text string:
    - lowercase
    - remove urls, emails
    - remove punctuation and numbers
    - remove stopwords (simple)
    - collapse whitespace

    Returns cleaned string.
    """
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove URLs and emails
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)
    # Remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', ' ', text)
    # Tokenize & remove stopwords
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    # Join back
    return " ".join(tokens)

def get_label_name(label: int) -> str:
    """Convert numeric label to string label."""
    return "Real" if int(label) == 0 else "Fake"
