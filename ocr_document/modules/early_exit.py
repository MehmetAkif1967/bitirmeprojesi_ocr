import re
from typing import Dict, Optional

# Rule-based patterns targeting Turkish financial document classes
EARLY_EXIT_RULES = {
    "Invoice": [
        r"\be[\-\s]?fatura\b",
        r"\be[\-\s]?ar[sş]iv\s+fatura\b",
        r"\bfatura\s*(no|numaras[ıi]|tarihi)\b",
        r"\bettn\b",
        r"\bkdv\s+matrah[ıi]\b",
    ],
    "Bank_Slip": [
        r"\bdekont\b",
        r"\bhesap\s+hareket\b",
        r"\bi[sş]lem\s+dekontu\b",
        r"\b(eft|havale|fast)\s+(i[sş]lemi|dekontu|referans)\b",
        r"\bsorgu\s*no\b.*\biban\b",
    ],
    "Cheque": [
        r"\b[cç]ek\s*(no|numaras[ıi]|yapra[gğ][ıi])\b",
        r"\bhamiline\b",
        r"\bke[sş]ide\s*(yeri|tarihi)\b",
        r"\bkar[sş][ıi]l[ıi][gğ][ıi]\s+bu\s+[cç]ek\b",
    ],
    "Promissory_Note": [
        r"\bemre\s+muharrer\b",
        r"\bbu\s+bono\s+mukabilinde\b",
        r"\bsenettir\b",
        r"\bmal[ıi]\s+teslim\s+ald[ıi]m\b",
        r"\bvade\s+tarihi\b.*\bbono\b",
    ],
    "Receipt": [
        r"\btahsilat\s+makbuzu\b",
        r"\b[oö]deme\s+makbuzu\b",
        r"\bteslim\s+tesell[uü]m\b",
        r"\bmali\s+de[gğ]eri\s+yoktur\b",
        r"\btop\s*kdv\b.*\bfi[sş]\s*no\b",
    ],
}


def _fold(text: str) -> str:
    """Lowercases Turkish text and maps dotted/dotless i to a plain 'i' (all patterns accept 'i')."""
    return text.replace("İ", "i").replace("I", "i").lower().replace("ı", "i").replace("\u0307", "")


def run_early_exit(merged_text: str, min_matches: int = 2) -> Optional[Dict]:
    """
    Evaluates rule-based regex patterns on merged text.
    Returns an early classification result if a single class clearly dominates.
    """
    if not merged_text or not merged_text.strip():
        return None

    normalized = _fold(merged_text)
    scores: Dict[str, int] = {}
    matched_patterns: Dict[str, list] = {}

    for cls_name, patterns in EARLY_EXIT_RULES.items():
        hits = [p for p in patterns if re.search(p, normalized, flags=re.DOTALL)]
        if hits:
            scores[cls_name] = len(hits)
            matched_patterns[cls_name] = hits

    if not scores:
        return None

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_class, top_hits = ranked[0]
    second_hits = ranked[1][1] if len(ranked) > 1 else 0

    # Require unambiguous match to trigger early exit
    if top_hits >= min_matches and top_hits > second_hits:
        confidence = top_hits / len(EARLY_EXIT_RULES[top_class])  # rule_match_ratio, not a probability (SDD 4.6)
        return {
            "predicted_class": top_class,
            "confidence": confidence,
            "method": "rule_match_ratio",
            "matched_hits": top_hits,
            "matched_patterns": matched_patterns[top_class],
        }

    return None