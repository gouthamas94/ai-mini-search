def title_boost_score(q_terms, title_terms, boost=2.0):
    return boost * sum(1 for t in q_terms if t in title_terms)

def proximity_bonus(q_terms, content_terms, window=8, max_bonus=1.0):
    if len(q_terms) < 2 or not content_terms: return 0.0
    # crude: compute min distance between any two distinct query terms
    positions = {t: [] for t in set(q_terms)}
    for i, tok in enumerate(content_terms):
        if tok in positions: positions[tok].append(i)
    lists = [v for v in positions.values() if v]
    if len(lists) < 2: return 0.0
    mind = None
    for A in lists:
        for B in lists:
            if A is B: continue
            ia=ib=0
            while ia < len(A) and ib < len(B):
                d = abs(A[ia] - B[ib])
                mind = d if mind is None or d < mind else mind
                if A[ia] < B[ib]: ia += 1
                else: ib += 1
    if mind is None or mind > window: return 0.0
    return max_bonus * (1 - (mind-1)/window)
