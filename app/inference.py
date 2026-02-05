# inference.py
# Offline, rule-based sentiment analysis (No ML, No JSON, No Internet)

positive_words = [
    "good", "great", "amazing", "excellent", "love", "awesome",
    "fantastic", "best", "happy", "positive"
]

negative_words = [
    "bad", "worst", "boring", "hate", "terrible", "awful",
    "poor", "sad", "negative", "waste"
]

def predict_with_threshold(text, threshold=0.6):
    text = text.lower()

    pos_count = sum(word in text for word in positive_words)
    neg_count = sum(word in text for word in negative_words)

    total = pos_count + neg_count

    if total == 0:
        return "UNCERTAIN", 0.5, {"pos": 0, "neg": 0}

    confidence = max(pos_count, neg_count) / total

    if confidence < threshold:
        return "UNCERTAIN", confidence, {"pos": pos_count, "neg": neg_count}

    if pos_count > neg_count:
        return "POSITIVE", confidence, {"pos": pos_count, "neg": neg_count}
    elif neg_count > pos_count:
        return "NEGATIVE", confidence, {"pos": pos_count, "neg": neg_count}
    else:
        return "UNCERTAIN", confidence, {"pos": pos_count, "neg": neg_count}

def simple_explanation(text):
    text = text.lower()

    pos_hits = [w for w in positive_words if w in text]
    neg_hits = [w for w in negative_words if w in text]

    if pos_hits and not neg_hits:
        return f"Positive keywords detected: {pos_hits}"
    if neg_hits and not pos_hits:
        return f"Negative keywords detected: {neg_hits}"
    if pos_hits and neg_hits:
        return f"Mixed keywords detected. Positive: {pos_hits}, Negative: {neg_hits}"

    return "No strong sentiment keywords found. Result marked as UNCERTAIN."
