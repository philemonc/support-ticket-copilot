# Routing-review policy: review when the top class score is below 1.65 (~20% of validation tickets).
TOP_SCORE_THRESHOLD = 1.65
POLICY_NAME = "low_top_score"


def requires_routing_review(class_scores):
    return max(class_scores.values()) < TOP_SCORE_THRESHOLD
