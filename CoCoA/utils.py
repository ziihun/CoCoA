import re
from functools import lru_cache

@lru_cache(maxsize=1)
def language_model():
    import spacy
    return spacy.load("en_core_web_sm")

def extract_targets(sentence: str, pattern = r"So I need the information about the following objects: (.+)"):
    match = re.search(pattern, sentence)
    if match:
        return match.group(1)
    return None

def split_targets_sentence(targets_sentence:str, split_tag = r' and |, '):
    if targets_sentence.endswith('.'):
        targets_sentence = targets_sentence[:-1]
    targets = re.split(split_tag, targets_sentence)
    return targets

def include_pronouns(text):
    doc = language_model()(text)
    for token in doc:
        if token.pos_ == 'PRON':
            return True
    return False