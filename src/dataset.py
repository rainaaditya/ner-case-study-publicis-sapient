# src/dataset.py
"""
Feature helpers for the NER case study.

This file provides:
- word2features(sent_tokens, i): features for token at index i (expects a list of tokens)
- sentence2features(sentence_or_tokens): accepts either
      * a tuple/list like (tokens, tags)  OR
      * a plain list of tokens
  and returns a list of token feature dicts.
- sentence2labels(sentence_or_tags): accepts either (tokens, tags) or a tags list.
- prepare_dataset(sentences): convenience to build X, y from a list of (tokens, tags).
"""

from typing import List, Tuple, Union

def word2features(sent: List[str], i: int) -> dict:
    """
    sent: list of tokens (strings)
    i: index of current token
    """
    word = str(sent[i])

    features = {
        'word.lower': word.lower(),
        'isupper': word.isupper(),
        'istitle': word.istitle(),
        'isdigit': word.isdigit(),
        'suffix3': word[-3:],
        'prefix3': word[:3],
    }

    # Previous word
    if i > 0:
        prev = sent[i-1]
        features['prev.lower'] = str(prev).lower()
        features['prev.isupper'] = str(prev).isupper()
        features['prev.istitle'] = str(prev).istitle()
    else:
        features['BOS'] = True  # beginning of sentence

    # Next word
    if i < len(sent)-1:
        nxt = sent[i+1]
        features['next.lower'] = str(nxt).lower()
        features['next.isupper'] = str(nxt).isupper()
        features['next.istitle'] = str(nxt).istitle()
    else:
        features['EOS'] = True  # end of sentence

    return features


def _extract_tokens(x: Union[Tuple[List[str], List[str]], List[str]]) -> List[str]:
    """
    Helper: accept either (tokens, tags) or tokens list and return tokens list.
    """
    # case: (tokens, tags) or [tokens, tags]
    if isinstance(x, (list, tuple)) and len(x) == 2 and isinstance(x[0], list):
        return x[0]
    # case: plain tokens list
    if isinstance(x, list) and all(isinstance(t, str) for t in x):
        return x
    # fallback: try to coerce to list of strings
    try:
        return [str(t) for t in x]
    except Exception:
        return []


def sentence2features(sentence_or_tokens: Union[Tuple[List[str], List[str]], List[str]]) -> List[dict]:
    """
    Accepts either:
      - (tokens, tags) tuple, or
      - tokens list
    Returns list of feature dicts (one per token).
    """
    tokens = _extract_tokens(sentence_or_tokens)
    return [word2features(tokens, i) for i in range(len(tokens))]


def sentence2labels(sentence_or_tags: Union[Tuple[List[str], List[str]], List[str]]) -> List[str]:
    """
    If passed (tokens, tags) -> return tags list
    If passed tags list -> return copy of tags list
    """
    # if tuple/list of (tokens, tags)
    if isinstance(sentence_or_tags, (list, tuple)) and len(sentence_or_tags) == 2 and isinstance(sentence_or_tags[1], list):
        return [str(t) for t in sentence_or_tags[1]]
    # if passed tags list directly
    if isinstance(sentence_or_tags, list) and all(isinstance(t, str) for t in sentence_or_tags):
        return [str(t) for t in sentence_or_tags]
    # fallback: try to coerce
    try:
        return [str(t) for t in sentence_or_tags]
    except Exception:
        return []


def prepare_dataset(sentences: List[Tuple[List[str], List[str]]]) -> Tuple[List[dict], List[str]]:
    """
    Convert a list of (tokens, tags) into flattened X, y lists suitable for token-level models.
    X will be a list of feature dicts (one per token); y will be a list of labels (one per token).
    """
    X = []
    y = []
    for item in sentences:
        # item can be (tokens, tags) or similar
        tokens = _extract_tokens(item)
        # tags can be second element or the item itself (depending on format)
        tags = item[1] if isinstance(item, (list, tuple)) and len(item) == 2 else None

        feats = sentence2features(tokens)
        X.extend(feats)

        if tags is not None:
            # ensure tags length matches tokens length, else pad/trim safely
            tags_list = [str(t) for t in tags]
            if len(tags_list) != len(tokens):
                # fallback: create 'O' tags if mismatch
                tags_list = (tags_list + ['O'] * len(tokens))[:len(tokens)]
            y.extend(tags_list)
        else:
            # unknown tags -> fill with 'O'
            y.extend(['O'] * len(tokens))
    return X, y
