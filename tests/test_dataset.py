from src.dataset import sentence2features

def test_sentence2features_basic():
    tokens = ["Hello", "World"]
    feats = sentence2features(tokens)
    
    # basic structure checks
    assert isinstance(feats, list)
    assert len(feats) == 2
    assert isinstance(feats[0], dict)
    assert "word.lower" in feats[0]
