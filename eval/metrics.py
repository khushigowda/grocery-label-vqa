"""
Scoring functions for grocery-label VQA.

  em        exact match after normalisation (strict)
  f1        token-level F1 after normalisation
  contains  gold string appears inside the prediction (lenient, legacy; over-accepts)
  correct   answer-type-aware match, used for all reported accuracy:
              - abstention gold  -> prediction must say "not stated"
              - prediction abstains but gold has an answer -> wrong
              - numeric gold     -> any number in the prediction with the same value and a
                                    compatible unit (a missing unit is accepted)
              - yes/no gold      -> the first yes/no WORD in the prediction must match
              - other text       -> synonyms and state abbreviations applied, then whole-word
                                    match or token F1 >= 0.6; a list of 3+ items is rejected

The rules are applied identically to every baseline. 
Self-test:  python eval/metrics.py
"""
import collections
import re


def norm(s):
    """Lowercase, glue numbers to their units ('10 g' -> '10g'), drop punctuation
    (keeping '%' and '.'), strip trailing full stops from words, collapse spaces."""
    s = str(s).lower().strip()
    s = re.sub(r"(\d)\s*(mg|mcg|kcal|oz|g|%)\b", r"\1\2", s)
    s = re.sub(r"[^\w\s%.]", " ", s)
    return " ".join(w.strip(".") for w in s.split() if w.strip("."))


def em(pred, gold):
    return float(norm(pred) == norm(gold))


def f1(pred, gold):
    p, g = norm(pred).split(), norm(gold).split()
    n = sum((collections.Counter(p) & collections.Counter(g)).values())
    if n == 0:
        return 0.0
    pr, rc = n / len(p), n / len(g)
    return 2 * pr * rc / (pr + rc)


def contains(pred, gold):
    return float(norm(gold) in norm(pred))


# ---------------------------------------------------------------------------
# Units and numbers
# ---------------------------------------------------------------------------
UNIT_ALIASES = {
    "g": "g", "gram": "g", "grams": "g",
    "mg": "mg", "milligram": "mg", "milligrams": "mg",
    "mcg": "mcg", "µg": "mcg",
    "kg": "kg",
    "kcal": "kcal", "cal": "kcal", "calorie": "kcal", "calories": "kcal",
    "ml": "ml", "l": "l",
    "oz": "oz", "ounce": "oz", "ounces": "oz",
    "lb": "lb", "lbs": "lb",
    "%": "%",
}
# prefix matching ('kcalme' -> kcal); single letters and 'cal' are excluded ('calcium', 'gluten')
_PREFIX_UNITS = sorted((k for k in UNIT_ALIASES if len(k) >= 2 and k != "cal"), key=len, reverse=True)
_NUM = re.compile(r"(?<![\d.])(\d+(?:[.,]\d+)?)\s*([a-zµ%]*)")
_YN = re.compile(r"\b(yes|no)\b")
_GOLD_NUMERIC = re.compile(r"[\d.,]+\s*[a-zµ%]*")


def _unit(word):
    """Canonical unit for a word following a number, or '' if it is not a unit (servings, cups, days...)."""
    if not word:
        return ""
    if word in UNIT_ALIASES:
        return UNIT_ALIASES[word]
    for k in _PREFIX_UNITS:
        if word.startswith(k):
            return UNIT_ALIASES[k]
    return ""


def _numbers(s):
    """All (value, unit) pairs in a string: '1,1 mg' -> (1.1, 'mg'); '3 cups' -> (3.0, '')."""
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", str(s).lower())     # '1,000' -> '1000'
    return [(float(v.replace(",", ".")), _unit(w)) for v, w in _NUM.findall(s)]


def _is_abstention(s):
    return "not stated" in norm(s)


# ---------------------------------------------------------------------------
# Synonyms and state abbreviations (free-text answers)
# ---------------------------------------------------------------------------
SYNONYMS = {"carbs": "carbohydrate", "carb": "carbohydrate", "carbohydrates": "carbohydrate",
            "sugars": "sugar", "fats": "fat", "proteins": "protein", "vitamins": "vitamin"}

STATES = {
    "AL": "alabama", "AK": "alaska", "AZ": "arizona", "AR": "arkansas", "CA": "california",
    "CO": "colorado", "CT": "connecticut", "DE": "delaware", "FL": "florida", "GA": "georgia",
    "HI": "hawaii", "ID": "idaho", "IL": "illinois", "IN": "indiana", "IA": "iowa", "KS": "kansas",
    "KY": "kentucky", "LA": "louisiana", "ME": "maine", "MD": "maryland", "MA": "massachusetts",
    "MI": "michigan", "MN": "minnesota", "MS": "mississippi", "MO": "missouri", "MT": "montana",
    "NE": "nebraska", "NV": "nevada", "NH": "new hampshire", "NJ": "new jersey", "NM": "new mexico",
    "NY": "new york", "NC": "north carolina", "ND": "north dakota", "OH": "ohio", "OK": "oklahoma",
    "OR": "oregon", "PA": "pennsylvania", "RI": "rhode island", "SC": "south carolina",
    "SD": "south dakota", "TN": "tennessee", "TX": "texas", "UT": "utah", "VT": "vermont",
    "VA": "virginia", "WA": "washington", "WV": "west virginia", "WI": "wisconsin", "WY": "wyoming"}


def canon(s):
    return " ".join(SYNONYMS.get(w, w) for w in s.split())


# ---------------------------------------------------------------------------
# Answer-type-aware correctness
# ---------------------------------------------------------------------------
def correct(pred, gold):
    """Return 1.0 if the prediction is correct for this gold answer, else 0.0."""
    p, g = norm(pred), norm(gold)

    # 1. abstention handling
    if _is_abstention(gold):
        return float(_is_abstention(pred))
    if _is_abstention(pred):
        return 0.0

    # 2. numeric gold ("1.1mg", "84.60%", "9 days"): same value, compatible unit
    gn = _numbers(gold)
    if len(gn) == 1 and _GOLD_NUMERIC.fullmatch(str(gold).strip().lower()):
        gv, gu = gn[0]
        for v, u in _numbers(pred):
            if abs(v - gv) < 1e-9 and (not u or not gu or u == gu):
                return 1.0
        return 0.0

    # 3. yes/no gold: the first yes/no word decides
    if g in ("yes", "no"):
        m = _YN.search(p)
        return float(bool(m) and m.group(1) == g)

    # 4. state abbreviation gold ("CA" -> "California")
    gs = str(gold).strip()
    if len(gs) == 2 and gs.isupper() and gs in STATES and STATES[gs] in p:
        return 1.0

    # 5. free text: an enumeration of 3+ items is not a single answer
    if "," not in str(gold) and str(pred).count(",") >= 3:
        return 0.0
    pc, gc = canon(p), canon(g)
    pattern = r"\b" + re.escape(gc) + (r"" if len(gc) >= 4 else r"\b")   # prefix match for 4+ letters
    return float(bool(re.search(pattern, pc)) or f1(pc, gc) >= 0.6)


# ---------------------------------------------------------------------------
# Self-test: (prediction, gold, expected `correct`), taken from the baseline runs
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    cases = [
        ("1.1mg", "1.1mg", 1),
        ("150mg cholesterol per serving, which is 50% of the daily value. you need 2 servings", "2", 1),
        ("50%", "2", 0),
        ("Not stated on label.", "No", 0),                  # 'no' inside 'not' must not match
        ("Not stated on the label.", "Yes", 0),
        ("12% DV", "2%", 0),                                # '2%' must not match inside '12%'
        ("9.8 oz", "9.8oz", 1),
        ("0.0g", "0", 1),
        ("0.02 g", "0", 0),
        ("About 13", "13", 1),
        ("Yes", "Yes", 1),
        ("Yes, the sodium exceeds the advised daily value.", "Yes", 1),
        ("0%", "No", 0),
        ("Total Fat", "Sodium", 0),
        ("Total Fat", "Fat", 1),
        ("Total Fat", "Saturated Fat", 0),
        ("Carbohydrate", "Carb", 1),
        ("Total Carbohydrate", "Carbs", 1),
        ("3 cups", "3", 1),
        ("37", "9 days", 0),
        ("823 kcal ME/kg", "823 kcal", 1),
        ("823kcalME/kg", "823 kcal", 1),
        ("260mg", "260.7mg", 0),
        ("Not stated on the label.", "Not stated on the label.", 1),
        ("Yes", "No", 0),
        ("KOREA", "Korea", 1),
        ("Product of Korea", "Korea", 1),
        ("PRODUCT OF KOREA", "Korea", 1),
        ("Made in the USA", "Korea", 0),
        ("California", "CA", 1),
        ("Protein, Dietary Fiber, Sodium, Total Fat, Total Sugars, Potassium", "Sodium", 0),
        ("No. Not stated on the label.", "No", 0),
    ]
    bad = 0
    for pred, gold, exp in cases:
        got = correct(pred, gold)
        bad += got != exp
        print(f"{'ok  ' if got == exp else 'FAIL'} pred={pred[:40]!r:44} gold={gold!r:26} got={got:.0f} expected={exp}")
    print("\nall passed" if not bad else f"\n{bad} case(s) failed")