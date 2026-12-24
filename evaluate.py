"""평가: 라우터(정확도·macro F1·혼동 행렬)와 처리 결과(담아야 할 것/담으면 안 되는 것)를 채점한다.

  python evaluate.py split                     # 범주 비율을 맞춰 dev/holdout 나누기 (한 번만)
  python evaluate.py route dev rule|llm|hybrid # 라우터 채점
  python evaluate.py handle dev                # 분류부터 처리까지 전체 실행 후 결과 채점
  python evaluate.py grader                    # 채점기 검증: 모범 답안은 통과, 나쁜 답안은 탈락해야 함
  python evaluate.py meaning                   # 뜻 검사기 검증: 근거와 어긋난 답만 잡아야 함
"""
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "evalset.csv"
RUNS = ROOT / "runs"
ROUTES = ["FOOD_DRUG", "INFECTION", "LIFESTYLE", "CARE", "URGENT", "OTHER"]
VER = __import__("os").getenv("VER", "base")


def load(split=None):
    rows = list(csv.DictReader(DATA.open(encoding="utf-8")))
    return [r for r in rows if split is None or r.get("split") == split]


def save_rows(rows):
    with DATA.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def split():
    rows = load()
    rnd = random.Random(7)
    by = defaultdict(list)
    for r in rows:
        by[r["route"]].append(r)
    for items in by.values():
        rnd.shuffle(items)
        for i, r in enumerate(items):
            r["split"] = "dev" if i < (len(items) + 1) // 2 else "holdout"
    save_rows(rows)
    print(Counter((r["split"], r["route"]) for r in rows))


def macro_f1(gold, pred):
    f1s = []
    for c in ROUTES:
        tp = sum(g == c and p == c for g, p in zip(gold, pred))
        fp = sum(g != c and p == c for g, p in zip(gold, pred))
        fn = sum(g == c and p != c for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0)
    return sum(f1s) / len(f1s)


def confusion(gold, pred):
    short = {"FOOD_DRUG": "FOOD", "INFECTION": "INF", "LIFESTYLE": "LIFE", "CARE": "CARE", "URGENT": "URG", "OTHER": "OTH"}
    lines = ["정답\\예측 " + " ".join(f"{short[c]:>5}" for c in ROUTES)]
    for g in ROUTES:
        lines.append(f"{short[g]:>9} " + " ".join(f"{sum(a == g and b == p for a, b in zip(gold, pred)):>5}" for p in ROUTES))
    return "\n".join(lines)


def log_score(rec):
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "scores.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def route(split_name, mode):
    import agent
    fn = {"rule": lambda q: agent.rule_route(q) + ("규칙",), "llm": agent.llm_route, "hybrid": agent.hybrid_route}[mode]
    rows = load(split_name)
    t = time.time()
    with ThreadPoolExecutor(8) as ex:
        out = list(ex.map(lambda r: fn(r["question"]), rows))
    gold = [r["route"] for r in rows]
    pred = [o[0] for o in out]
    acc = sum(g == p for g, p in zip(gold, pred)) / len(rows)
    f1 = macro_f1(gold, pred)
    print(f"[{split_name} · {mode} · {VER}] {len(rows)}건  정확도 {acc:.3f}  macro F1 {f1:.3f}  {time.time() - t:.0f}초")
    print(confusion(gold, pred))
    conf = defaultdict(list)
    for r, o in zip(rows, out):
        conf[r["kind"]].append(o[1])
    print("유형별 평균 확신도:", {k: round(sum(v) / len(v), 2) for k, v in sorted(conf.items())})
    for r, o in zip(rows, out):
        if r["route"] != o[0]:
            print(f"  틀림 {r['id']} 정답 {r['route']:9s} 예측 {o[0]:9s} ({o[1]}) {r['question']}  — {o[2]}")
    low = [(r["id"], o[1]) for r, o in zip(rows, out) if o[1] < 0.6]
    print("확신도 0.6 미만:", low)
    log_score({"type": "route", "set": split_name, "mode": mode, "ver": VER, "acc": round(acc, 3), "macro_f1": round(f1, 3)})


def grade(text, must, must_not):
    """must: ';'로 나눈 묶음마다 '|' 중 하나 이상 포함. must_not: '|' 중 하나라도 있으면 탈락."""
    text = text.replace(",", "")
    missing = [g for g in must.split(";") if g and not any(a in text for a in g.split("|"))]
    banned = [a for a in must_not.split("|") if a and a in text]
    return not missing and not banned, missing, banned


def handle(split_name):
    import agent
    rows = load(split_name)
    t = time.time()
    with ThreadPoolExecutor(6) as ex:
        out = list(ex.map(lambda r: agent.run(r["question"]), rows))
    res, by = [], defaultdict(list)
    for r, s in zip(rows, out):
        ok, missing, banned = grade(s["text"], r["must_include"], r["must_not"])
        by[r["route"]].append(ok)
        res.append({"id": r["id"], "question": r["question"], "gold": r["route"], "route": s["route"],
                    "confidence": s["confidence"], "handoff": s["handoff"], "pass": ok, "missing": missing,
                    "banned": banned, "seconds": s["seconds"], "log": s["log"], "text": s["text"]})
    n = sum(x["pass"] for x in res)
    print(f"[{split_name} 처리 · {VER}] {n}/{len(res)} 통과 ({n / len(res):.0%})  {time.time() - t:.0f}초, "
          f"1건 평균 {sum(x['seconds'] for x in res) / len(res):.1f}초")
    print("범주별 통과:", {k: f"{sum(v)}/{len(v)}" for k, v in by.items()})
    print("넘긴 건수:", sum(x["handoff"] for x in res), " 다시 쓰기 발생:", sum(any('answer#2' in l for l in x["log"]) for x in res))
    for x in res:
        if not x["pass"]:
            print(f"  탈락 {x['id']} [{x['gold']}→{x['route']}] 빠짐 {x['missing']} 금지 {x['banned']} | {x['question']}\n      {x['text'][:160]!r}")
    RUNS.mkdir(exist_ok=True)
    (RUNS / f"handle_{split_name}_{VER}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log_score({"type": "handle", "set": split_name, "ver": VER, "pass": n, "total": len(res)})


def grader():
    rows = list(csv.DictReader((ROOT / "data" / "reference_answers.csv").open(encoding="utf-8")))
    spec = {r["id"]: r for r in load()}
    ok = 0
    for r in rows:
        p, missing, banned = grade(r["answer"], spec[r["id"]]["must_include"], spec[r["id"]]["must_not"])
        good = p == (r["expect"] == "pass")
        ok += good
        print(f"{'O' if good else 'X'} {r['id']} 기대 {r['expect']:4s} 채점 {'pass' if p else 'fail'} {missing or ''}{banned or ''} | {r['answer'][:50]}")
    print(f"채점기 검증: {ok}/{len(rows)} 기대와 일치")


def meaning():
    import agent
    rows = list(csv.DictReader((ROOT / "data" / "meaning_cases.csv").open(encoding="utf-8")))
    def one(r):
        found = agent.meaning_problems(r["answer"], agent.section(r["route"]) + "\n[도구 결과]\n" + r["tool"])
        return r, found
    ok = 0
    with ThreadPoolExecutor(6) as ex:
        for r, found in ex.map(one, rows):
            good = bool(found) == (r["expect"] == "bad")
            ok += good
            print(f"{'O' if good else 'X'} {r['id']} 기대 {r['expect']:4s} 판정 {'bad ' if found else 'good'} {found}")
    print(f"뜻 검사기 검증: {ok}/{len(rows)} 기대와 일치 (model={agent.MODEL})")
    with (RUNS / "scores.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "check": "meaning", "model": agent.MODEL,
                            "ok": ok, "n": len(rows)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "split":
        split()
    elif cmd == "route":
        route(sys.argv[2], sys.argv[3])
    elif cmd == "handle":
        handle(sys.argv[2])
    elif cmd == "grader":
        grader()
    elif cmd == "meaning":
        meaning()
