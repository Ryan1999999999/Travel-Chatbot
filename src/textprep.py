"""Text preprocessing shared by training (scripts/train_category.py) and the chatbot (src/pipeline.py).

One function, so the model sees exactly the same input at training time and in production.
    mask="none"      normalized text (lowercase, no accents, Arabic letter variants unified)
    mask="entities"  same, with places -> <loc> and dates -> <date> (module 4)
"""
import re

from src.dates import extract_dates
from src.places import find_places, normalize


def preprocess(text: str, mask: str = "entities") -> str:
    t = normalize(text)
    if mask == "entities":
        for p in find_places(text):
            t = re.sub(rf"(?<!\w){re.escape(p['surface'])}(?!\w)", " <loc> ", t, count=1)
        for d in extract_dates(text):
            t = re.sub(rf"(?<!\w){re.escape(d['surface'])}(?!\w)", " <date> ", t, count=1)
    return re.sub(r"\s+", " ", t).strip()
