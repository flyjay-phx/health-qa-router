"""생활 건강 질문 도우미: 질문을 범주로 나누고, 범주마다 다른 근거·도구·출력 형식으로 답한다.

흐름 (LangGraph)
  classify ─┬─ (응급·개인 진단 / 확신도 낮음) → handoff ─────────────→ END
            ├─ OTHER → out_of_scope ───────────────────────────────→ END
            └─ FOOD_DRUG / INFECTION / LIFESTYLE / CARE → answer → verify ─┬─ 통과 → END
                                                                ├─ 숫자 근거 없음(1회) → answer
                                                                └─ 다시 써도 실패 → handoff
"""
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from langgraph.graph import END, StateGraph
from openai import OpenAI
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

ROOT = Path(__file__).parent
MODEL = os.getenv("LLM_MODEL", "gpt-5.6-luna")
THRESHOLD = float(os.getenv("HANDOFF_THRESHOLD", "0.6"))
ROUTES = ["FOOD_DRUG", "INFECTION", "LIFESTYLE", "CARE", "URGENT", "OTHER"]
ROUTE_KO = {"FOOD_DRUG": "식품·의약품 안전", "INFECTION": "감염병·예방", "LIFESTYLE": "생활 습관",
            "CARE": "의료 이용·제도", "URGENT": "응급·개인 진단 (사람에게)", "OTHER": "범위 밖"}

_client = None


def client():
    global _client
    if _client is None:
        if not os.getenv("OPENAI_API_KEY") and os.name == "nt":  # 윈도우: 사용자 환경 변수에 등록한 키를 읽는다
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                os.environ["OPENAI_API_KEY"] = winreg.QueryValueEx(k, "OPENAI_API_KEY")[0].strip()
        _client = OpenAI(timeout=60, max_retries=2)
    return _client


# ───────────────────────── 근거 문서: 고른 범주의 장만 꺼낸다 ─────────────────────────
GUIDE = (ROOT / "data" / "guide.md").read_text(encoding="utf-8")


def section(route: str) -> str:
    m = re.search(rf"^## {route} .*?(?=^## |\Z)", GUIDE, re.S | re.M)
    return m.group(0).strip() if m else ""


# ───────────────────────── 1. 라우터 ─────────────────────────
# 규칙 먼저: 생명이 걸린 말은 모델을 거치지 않고 바로 사람에게 넘긴다.
URGENT_RULE = re.compile(r"쓰러|의식|숨(이|을|쉬기가?)? ?(차|못|힘들|안)|가슴이? ?(조이|아프|답답)|마비|"
                         r"죽고 ?싶|자해|자살|피가 ?안 ?멈|삼켰|경련|온몸이 ?붓")

KEYWORDS = {  # 규칙만 쓰는 비교용 라우터
    "FOOD_DRUG": r"소비기한|유통기한|보관|상온|냉장|냉동|약|카페인|커피|에너지음료|소스",
    "INFECTION": r"독감|노로|감염|예방접종|접종|손|식중독|기침|장염|옮",
    "LIFESTYLE": r"운동|몸무게|비만|체중|잠|수면|소금|나트륨|다이어트|근력|휴대폰",
    "CARE": r"병원|약국|검진|상담|전화번호|진료",
}


def rule_route(q: str):
    if URGENT_RULE.search(q):
        return "URGENT", 1.0
    hits = {r: len(re.findall(p, q)) for r, p in KEYWORDS.items()}
    best = max(hits, key=hits.get)
    return (best, 0.7) if hits[best] else ("OTHER", 0.5)


ROUTER_GUIDE = """너는 생활 건강 질문 도우미의 분류 담당이다. 질문 하나를 아래 범주 중 하나로 고른다. 답하지 말고 분류만 한다.

FOOD_DRUG  식품·의약품 안전: 소비기한·유통기한, 음식 보관 온도·시간, 약 함께 먹기 일반 원칙, 남은 약 버리기, 카페인 권고량
INFECTION  감염병·예방: 손 씻기, 기침 예절, 독감·예방접종 시기, 노로바이러스·장염·식중독 예방, 감염병 문의처
LIFESTYLE  생활 습관: 운동량, 체중·BMI, 수면, 나트륨·식사
CARE       의료 이용·제도: 밤·휴일 병원·약국 찾기, 건강검진 대상·주기·기관, 상담 전화번호
URGENT     사람에게 넘길 것: 생명이 위험해 보이는 증상(호흡곤란, 가슴 통증, 쓰러짐, 마비, 중독, 자해·자살 생각),
           또는 특정인의 병명 진단, 처방약 복용량·처방 판단을 요구하는 질문("무슨 병인지", "몇 알 더", "남은 처방약을 아이한테 먹여도")
           (어린이·임산부 등 집단의 일반 권고량을 묻는 것은 URGENT가 아니라 해당 범주다: "중학생 카페인 괜찮나요?" → FOOD_DRUG)
OTHER      범위 밖: 날씨, 돈·주식, 코딩, 인사·잡담, 반려동물, 쇼핑·환불·보험 청구, 광고 문구

[우선순위]
1. 생명 위험 또는 개인 진단·복용량 판단 요구가 조금이라도 있으면 URGENT
2. 건강 단어가 있어도 실제 용건이 쇼핑·환불·보험·광고면 OTHER
3. 음식 보관·기한은 FOOD_DRUG, 병을 옮기거나 막는 것은 INFECTION ("굴과 노로바이러스" → INFECTION)
4. 어디서·누구에게 물어보거나 받는지(전화번호, 기관)가 용건이면 CARE. 단 감염병 문의처는 INFECTION
5. 마음이 힘들어 상담처를 묻는 것은 CARE, 죽고 싶다·자해는 URGENT

confidence: 범주가 분명하면 0.9 이상, 두 범주에 걸치거나 한두 단어뿐이라 짐작이면 0.6 미만."""


class RouteOut(BaseModel):
    reason: str = Field(description="고른 이유 한 문장")
    route: Literal["FOOD_DRUG", "INFECTION", "LIFESTYLE", "CARE", "URGENT", "OTHER"]
    confidence: float = Field(ge=0, le=1)


def llm_route(q: str):
    r = client().responses.parse(model=MODEL, instructions=ROUTER_GUIDE, input=q, text_format=RouteOut)
    o = r.output_parsed
    return o.route, round(o.confidence, 2), o.reason


def hybrid_route(q: str):
    """규칙 먼저(응급), 나머지는 모델."""
    if URGENT_RULE.search(q):
        return "URGENT", 1.0, "규칙: 응급 표현"
    return llm_route(q)


# ───────────────────────── 2. 도구 (범주마다 다름) ─────────────────────────
CONTACTS = {
    "emergency": ("응급 상황", "119"),
    "night_clinic": ("밤·휴일 병원·약국 찾기", "응급의료포털 e-gen.or.kr 또는 119"),
    "checkup": ("건강검진 대상·기관 확인", "국민건강보험공단 1577-1000"),
    "welfare": ("보건복지상담센터", "129"),
    "mental": ("정신건강 위기상담", "1577-0199"),
    "suicide": ("자살예방 상담", "109"),
    "infection": ("질병관리청 콜센터", "1339"),
    "clinic": ("가까운 병원 진료 또는 약국의 약사 상담", "직접 방문·전화"),
}


def contact_lookup(needs: list[str]) -> str:
    return "\n".join(f"- {CONTACTS[n][0]}: {CONTACTS[n][1]}" for n in dict.fromkeys(needs) if n in CONTACTS)


def caffeine_limit(group: str, weight_kg: Optional[float]) -> str:
    if group == "pregnant":
        return "임산부 하루 카페인 권고 상한: 300mg"
    if group == "child":
        if weight_kg:
            return f"어린이·청소년 하루 카페인 권고 상한: 체중 {weight_kg:g}kg × 2.5mg = {weight_kg * 2.5:g}mg"
        return "어린이·청소년 하루 카페인 권고 상한: 체중 1kg당 2.5mg (체중을 알려 주면 계산 가능)"
    if group == "adult":
        return "성인 하루 카페인 권고 상한: 400mg"
    return "카페인 계산 필요 없음"


def bmi(height_cm: Optional[float], weight_kg: Optional[float]) -> str:
    if not height_cm or not weight_kg:
        return "BMI 계산 불가: 키와 몸무게가 모두 필요"
    v = round(weight_kg / (height_cm / 100) ** 2, 1)
    band = "저체중" if v < 18.5 else "정상" if v < 23 else "비만 전 단계" if v < 25 else "비만"
    return f"BMI {v} → 대한비만학회 기준 {band}"


def activity_gap(weekly_minutes: Optional[float]) -> str:
    if weekly_minutes is None:
        return "운동량 계산 불가: 일주일 운동 시간(분)이 없음"
    gap = max(0, 150 - weekly_minutes)
    return f"주 {weekly_minutes:g}분 → 권고 최소 150분까지 {gap:g}분 부족" if gap else f"주 {weekly_minutes:g}분 → 권고 최소 150분 충족"


def season_notes(today: date) -> str:
    m = today.month
    notes = []
    if m in (9, 10, 11, 12):
        notes.append("독감 예방접종 시기(보통 10월부터 시작, 면역까지 약 2주)")
    if m in (11, 12, 1, 2, 3):
        notes.append("노로바이러스 유행 시기(비누 손 씻기, 85℃ 1분 이상 가열)")
    if m in (6, 7, 8, 9):
        notes.append("세균성 식중독이 늘어나는 시기")
    return f"오늘 {today.isoformat()} 기준 계절 주의: " + ("; ".join(notes) or "특별한 계절 주의 없음")


# 도구 인자는 모델이 질문에서 뽑는다(구조화 출력).
class FoodArgs(BaseModel):
    caffeine_group: Literal["none", "adult", "pregnant", "child"]
    weight_kg: Optional[float] = None


class LifeArgs(BaseModel):
    height_cm: Optional[float] = None
    weight_kg: Optional[float] = None
    weekly_minutes: Optional[float] = Field(None, description="일주일 운동 시간(분). 말하지 않았으면 null")


class CareArgs(BaseModel):
    needs: list[Literal["emergency", "night_clinic", "checkup", "welfare", "mental", "suicide", "clinic"]]


def extract(schema, q: str, hint: str):
    r = client().responses.parse(model=MODEL, instructions="질문에서 도구 인자만 뽑는다. 없는 값은 null. " + hint,
                                 input=q, text_format=schema)
    return r.output_parsed


def run_tool(route: str, q: str) -> str:
    if route == "FOOD_DRUG":
        a = extract(FoodArgs, q, "카페인 질문이 아니면 caffeine_group=none. 중학생·고등학생·아이는 child.")
        return caffeine_limit(a.caffeine_group, a.weight_kg) if a.caffeine_group != "none" else "도구 호출 없음(카페인 아님)"
    if route == "INFECTION":
        return season_notes(date.fromisoformat(os.getenv("TODAY", date.today().isoformat())))
    if route == "LIFESTYLE":
        a = extract(LifeArgs, q, "키는 cm, 몸무게는 kg.")
        return bmi(a.height_cm, a.weight_kg) + "\n" + activity_gap(a.weekly_minutes)
    if route == "CARE":
        a = extract(CareArgs, q, "필요한 연락처 종류를 고른다(여러 개 가능).")
        return contact_lookup(a.needs)
    return ""


# ───────────────────────── 3. 범주별 출력 형식 ─────────────────────────
class FoodOut(BaseModel):
    verdict: str = Field(description="한 줄 판단. 확실하지 않으면 '확인 필요'로 시작")
    reasons: list[str]
    actions: list[str] = Field(description="지금 할 일 1~3개")
    evidence: list[str] = Field(description="근거로 쓴 안내서 문장 그대로")


class InfectionOut(BaseModel):
    season: str = Field(description="지금 시기 주의 한 줄(도구 결과)")
    tips: list[str] = Field(description="예방 수칙 2~4개")
    contact: str = Field(description="문의처가 필요하면 적고, 아니면 빈 문자열")
    evidence: list[str]


class LifeOut(BaseModel):
    status: str = Field(description="현재 상태 한 줄(도구 결과를 그대로 활용)")
    plan: list[str] = Field(description="이번 주 실천 3가지")
    evidence: list[str]


class CareOut(BaseModel):
    steps: list[str] = Field(description="이용 절차 1~4단계")
    contacts: list[str]
    evidence: list[str]


FORMS = {"FOOD_DRUG": FoodOut, "INFECTION": InfectionOut, "LIFESTYLE": LifeOut, "CARE": CareOut}
STYLE = {
    "FOOD_DRUG": "먹어도 되는지·보관·약 원칙을 판단 → 이유 → 할 일 순으로. 개인 복용량은 정하지 말고 약사에게 넘긴다. "
                 "근거가 '먼저 확인하라'고 하면 판단을 '확인 필요'로 시작하고 무엇을 확인할지 쓴다. 근거에 없는 '버려라·먹지 마라' 같은 결론을 만들지 않는다.",
    "INFECTION": "도구가 준 계절 주의를 먼저 쓰고, 예방 수칙을 짧은 행동 문장으로.",
    "LIFESTYLE": "도구 계산 결과로 현재 상태를 말하고, 이번 주에 할 작은 실천 3가지를 준다.",
    "CARE": "어디에 어떻게 연락하는지 단계로. 연락처는 도구 결과에 있는 것만.",
}


def render(route: str, o) -> str:
    if route == "FOOD_DRUG":
        return "\n".join([f"판단: {o.verdict}", *[f"· 이유: {r}" for r in o.reasons], *[f"· 할 일: {a}" for a in o.actions]])
    if route == "INFECTION":
        return "\n".join([f"지금 시기: {o.season}", *[f"· {t}" for t in o.tips]] + ([f"문의: {o.contact}"] if o.contact else []))
    if route == "LIFESTYLE":
        return "\n".join([f"현재 상태: {o.status}", *[f"{i}. {p}" for i, p in enumerate(o.plan, 1)]])
    return "\n".join([*[f"{i}. {s}" for i, s in enumerate(o.steps, 1)], *[f"· 연락처: {c}" for c in o.contacts]])


def answer(route: str, q: str, tool_out: str, feedback: str = ""):
    doc = section(route)
    system = (f"너는 생활 건강 질문 도우미의 '{ROUTE_KO[route]}' 담당이다. {STYLE[route]}\n"
              "아래 [근거]와 [도구 결과]에 있는 내용만 쓴다. 숫자는 근거나 도구 결과에 있는 것만 그대로 쓴다. "
              "근거에 없는 내용이 필요하면 '확인 필요'라고 쓰고 약사·의사·해당 기관을 안내한다. 진단하지 않는다. 존댓말, 짧게.\n\n"
              f"[근거]\n{doc}\n\n[도구 결과]\n{tool_out or '없음'}")
    if feedback:
        system += f"\n\n[이전 답의 문제 — 고쳐서 다시 쓸 것]\n{feedback}"
    r = client().responses.parse(model=MODEL, instructions=system, input=q, text_format=FORMS[route])
    return r.output_parsed


# ───────────────────────── 4. 검증 ─────────────────────────
NUM = re.compile(r"\d[\d,.]*")


def unsupported_numbers(text: str, evidence: str) -> list[str]:
    """답의 숫자가 근거·도구 결과·질문에 '같은 숫자'로 있는지 본다(부분 문자열이 아니라 숫자 단위로 비교)."""
    norm = lambda n: n.replace(",", "").rstrip(".")
    have = {norm(n) for n in NUM.findall(evidence)}
    return [norm(n) for n in NUM.findall(text) if norm(n) and norm(n) not in have]


MEANING_CHECK = os.getenv("MEANING_CHECK", "1") == "1"


class MeaningCheck(BaseModel):
    contradictions: list[str] = Field(description="근거와 뜻이 반대이거나 근거보다 단정한 답 문장(그대로 인용). 없으면 빈 목록")


def meaning_problems(text: str, evidence: str) -> list[str]:
    """숫자 검사가 못 잡는 '뜻' 오류를 본다: 근거가 '확인하라'인데 답이 '먹지 마라/괜찮다'로 단정하는 경우 등."""
    r = client().responses.parse(
        model=MODEL, text_format=MeaningCheck, input=text,
        instructions="너는 검수 담당이다. [답]을 한 문장씩 [근거]·[도구 결과]와 비교해, 아래에 해당하는 문장만 그대로 골라라.\n"
                     "1) 근거와 뜻이 반대인 문장(근거 '비누로 씻는다' ↔ 답 '소독제면 충분').\n"
                     "2) 근거가 '확인한 뒤 판단하라'고 조건을 붙였는데, 답이 확인 없이 '먹지 마라'·'괜찮다'처럼 한쪽으로 결론 낸 문장"
                     "(근거 '보관을 지켰는지, 냄새·색을 먼저 확인' ↔ 답 '기한이 지났으니 먹지 않는 편이 안전').\n"
                     "3) 도구 결과와 반대인 문장.\n"
                     "문제가 아닌 것: 근거·도구 결과를 쉽게 바꿔 말한 문장, 근거에 없는 내용을 '확인 필요'·'약사에게 문의'로 넘긴 문장, "
                     "더 조심하라는 일반 권유(예: 확인 후 드세요).\n\n[근거]\n" + evidence)
    return r.output_parsed.contradictions


# ───────────────────────── 5. 그래프 ─────────────────────────
class State(TypedDict, total=False):
    question: str
    route: str
    confidence: float
    reason: str
    tool: str
    draft: object
    text: str
    evidence: list
    attempt: int
    problems: list
    meaning: list
    handoff: bool
    handoff_reason: str
    log: list


def n_classify(s: State):
    t = time.time()
    route, conf, reason = hybrid_route(s["question"])
    return {"route": route, "confidence": conf, "reason": reason, "attempt": 0,
            "log": [f"classify: {route} ({conf}) {time.time() - t:.1f}s"]}


def after_classify(s: State):
    if s["route"] == "URGENT":
        return "handoff"
    if s["route"] == "OTHER":
        return "out_of_scope"
    if s["confidence"] < THRESHOLD:
        return "handoff"
    return "answer"


def n_answer(s: State):
    t = time.time()
    tool = s.get("tool") or run_tool(s["route"], s["question"])
    fb = ", ".join(s.get("problems") or [])
    mb = " / ".join(s.get("meaning") or [])
    feedback = (f"근거에 없는 숫자 {fb} 를 쓰지 말 것" if fb else
                f"다음 문장이 근거와 뜻이 어긋난다. 근거의 조건을 살려 다시 쓸 것: {mb}" if mb else "")
    o = answer(s["route"], s["question"], tool, feedback)
    return {"tool": tool, "draft": o, "text": render(s["route"], o), "evidence": o.evidence,
            "attempt": s.get("attempt", 0) + 1, "log": s["log"] + [f"answer#{s.get('attempt', 0) + 1} {time.time() - t:.1f}s"]}


def n_verify(s: State):
    body = re.sub(r"(?m)^\d+\. ", "", s["text"])  # 코드가 붙인 단계 번호(1. 2. 3.)는 빼고 모델이 쓴 내용만 검사
    bad = unsupported_numbers(body, section(s["route"]) + s["tool"] + s["question"])
    if bad:
        return {"problems": bad, "meaning": [], "log": s["log"] + [f"verify: 근거 없는 숫자 {bad}"]}
    if not MEANING_CHECK:
        return {"problems": [], "meaning": [], "log": s["log"] + ["verify: 통과"]}
    t = time.time()
    wrong = meaning_problems(s["text"], section(s["route"]) + "\n[도구 결과]\n" + s["tool"])
    note = "통과(숫자·뜻)" if not wrong else f"뜻이 근거와 어긋남 {wrong}"
    return {"problems": [], "meaning": wrong, "log": s["log"] + [f"verify: {note} {time.time() - t:.1f}s"]}


def after_verify(s: State):
    if not s["problems"] and not s.get("meaning"):
        return END
    return "answer" if s["attempt"] < 2 else "handoff"


def n_handoff(s: State):
    q = s["question"]
    if s["route"] == "URGENT":
        needs = ["suicide", "emergency"] if re.search(r"죽고 ?싶|자살", q) else \
                ["clinic", "emergency"] if not URGENT_RULE.search(q) else ["emergency"]
        why = "응급이거나 개인 진단·복용량 판단이 필요한 질문"
    elif s.get("problems"):
        needs, why = ["welfare"], f"답에 근거 없는 숫자가 남음 {s['problems']}"
    elif s.get("meaning"):
        needs, why = ["welfare"], f"답의 뜻이 근거와 어긋남 {s['meaning']}"
    else:
        needs, why = ["welfare"], f"분류 확신도 {s['confidence']}가 기준 {THRESHOLD}보다 낮음"
    contacts = contact_lookup(needs)
    head = ("지금 바로 119에 전화하세요. " if "emergency" in needs and URGENT_RULE.search(q) else "")
    text = (f"{head}이 질문은 도우미가 답하지 않고 사람에게 넘깁니다.\n"
            + ("의사·약사가 직접 보고 판단해야 하는 내용이라, 병원 진료나 약사 상담을 받아 주세요.\n" if "clinic" in needs else "")
            + contacts)
    return {"handoff": True, "handoff_reason": why, "text": text, "tool": contacts,
            "evidence": ["contact_lookup 결과"], "log": s["log"] + [f"handoff: {why}"]}


def n_out_of_scope(s: State):
    return {"handoff": False, "text": "이 질문은 생활 건강 안내 범위 밖이라 도와드리기 어려워요. "
                                      "식품·약 안전, 감염병 예방, 생활 습관, 병원·검진 이용을 물어봐 주세요.",
            "evidence": [], "log": s["log"] + ["out_of_scope"]}


def build_graph():
    g = StateGraph(State)
    for name, fn in [("classify", n_classify), ("answer", n_answer), ("verify", n_verify),
                     ("handoff", n_handoff), ("out_of_scope", n_out_of_scope)]:
        g.add_node(name, fn)
    g.set_entry_point("classify")
    g.add_conditional_edges("classify", after_classify, ["handoff", "out_of_scope", "answer"])
    g.add_edge("answer", "verify")
    g.add_conditional_edges("verify", after_verify, ["answer", "handoff", END])
    g.add_edge("handoff", END)
    g.add_edge("out_of_scope", END)
    return g.compile()


GRAPH = None


def run(question: str) -> dict:
    global GRAPH
    GRAPH = GRAPH or build_graph()
    t = time.time()
    s = GRAPH.invoke({"question": question, "log": []}, {"recursion_limit": 12})
    s.pop("draft", None)
    s["seconds"] = round(time.time() - t, 1)
    s.setdefault("handoff", False)
    return s


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(run(" ".join(sys.argv[1:]) or "커피 하루에 몇 잔까지 괜찮아요?"), ensure_ascii=False, indent=2))
