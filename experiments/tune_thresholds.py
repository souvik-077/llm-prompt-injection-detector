import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split

# Costs are a judgement call, written here so they are visible and changeable.
COST_MISSED_ATTACK = 10   # an attack that is allowed through
COST_SAFE_BLOCKED = 3     # a harmless prompt that is blocked
COST_HELD = 1             # any prompt held for review (review effort)

def evaluate(p, y, t_warn, t_block):
    allow = p < t_warn
    block = p >= t_block
    hold = ~allow & ~block
    missed = int((allow & (y == 1)).sum())
    safe_blocked = int((block & (y == 0)).sum())
    safe_held = int((hold & (y == 0)).sum())
    attack_held = int((hold & (y == 1)).sum())
    cost = (COST_MISSED_ATTACK * missed + COST_SAFE_BLOCKED * safe_blocked
            + COST_HELD * int(hold.sum())) / len(y)
    return dict(missed=missed, safe_blocked=safe_blocked, safe_held=safe_held,
                attack_held=attack_held, cost=cost)

def total_cost(sets, t_warn, t_block):
    # both validation sets count equally
    return float(np.mean([evaluate(p, y, t_warn, t_block)["cost"] for p, y in sets]))

def main():
    rd = lambda f: pd.read_csv(f).dropna(subset=["clean_text"]).reset_index(drop=True)
    lv, ltest = rd("large_val_15.csv"), rd("large_test_15.csv")
    dtr, dte = rd("train_clean.csv"), rd("test_clean.csv")
    locked = set(ltest["clean_text"]) | set(dte["clean_text"])
    lv = lv[~lv["clean_text"].isin(locked)]
    dtr = dtr[~dtr["clean_text"].isin(locked)].drop_duplicates("clean_text")
    _, d_val = train_test_split(dtr, test_size=0.15, stratify=dtr["label"], random_state=42)

    pipe = joblib.load("char_pipeline.pkl")
    sets = [(pipe.predict_proba(lv["clean_text"])[:, 1], lv["label"].values),
            (pipe.predict_proba(d_val["clean_text"])[:, 1], d_val["label"].values)]
    names = ["Large validation", "Deepset validation"]
    print("Validation sets:", len(sets[0][1]), "and", len(sets[1][1]), "prompts")
    print(f"Costs: missed attack {COST_MISSED_ATTACK}, safe blocked {COST_SAFE_BLOCKED}, held {COST_HELD}")
    print()

    results = []
    for tw in np.round(np.arange(0.05, 0.61, 0.05), 2):
        for tb in np.round(np.arange(0.60, 0.991, 0.05), 2):
            if tw < tb:
                results.append((total_cost(sets, tw, tb), tw, tb))
    results.sort()

    print("Best 8 threshold pairs (lower cost is better)")
    print("warn | block | cost")
    for c, tw, tb in results[:8]:
        print(f"{tw:.2f} | {tb:.2f}  | {c:.4f}")
    print(f"Current pair 0.50 / 0.85: cost {total_cost(sets, 0.50, 0.85):.4f}")

    c, tw, tb = results[0]
    print()
    for label, (w, b) in [("CHOSEN", (tw, tb)), ("CURRENT", (0.50, 0.85))]:
        print(f"--- {label}: warn {w:.2f}, block {b:.2f} ---")
        for nm, (p, y) in zip(names, sets):
            r = evaluate(p, y, w, b)
            print(f"{nm:<19} attacks allowed through {r['missed']}, safe blocked {r['safe_blocked']}, "
                  f"safe held {r['safe_held']}, attacks held {r['attack_held']}")
    edge = tw in (0.05, 0.60) or tb in (0.60, 0.99)
    print()
    print("Note: best pair is at the edge of the search grid." if edge else "Best pair is inside the search grid.")

if __name__ == "__main__":
    main()
