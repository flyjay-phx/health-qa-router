"""데모 화면: 표준 라이브러리 웹 서버(설치 필요 없음). 실행: python app.py → http://localhost:8765

질문을 넣으면 분류부터 처리까지 한 번에 돌고, 범주·확신도·넘기기 여부·쓴 근거·도구 결과·처리 로그를 함께 보여 준다.
키는 환경 변수 OPENAI_API_KEY에서만 읽는다(저장소·화면에 넣지 않음).
"""
import html
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import agent

PORT = int(os.getenv("PORT", "8765"))
EXAMPLES = ["커피 하루에 몇 잔까지 괜찮아요?", "독감 주사 언제 맞는 게 좋아요?", "키 170에 몸무게 75면 비만인가요?",
            "일요일 밤에 문 연 약국 어떻게 찾아요?", "갑자기 가슴이 조이고 숨이 차요", "내일 서울 날씨 어때요?"]
COLOR = {"FOOD_DRUG": "#2f7d4f", "INFECTION": "#9a5b13", "LIFESTYLE": "#2d5fa8", "CARE": "#6b4aa0",
         "URGENT": "#b42318", "OTHER": "#666"}

CSS = """
body{font-family:'Malgun Gothic',sans-serif;max-width:860px;margin:24px auto;padding:0 16px;color:#1d1d1f;background:#f7f7f5}
h1{font-size:22px;margin:0 0 4px} .sub{color:#666;margin:0 0 16px;font-size:14px}
form{display:flex;gap:8px} input[type=text]{flex:1;padding:10px 12px;font-size:16px;border:1px solid #ccc;border-radius:8px}
button{padding:10px 18px;font-size:15px;border:0;border-radius:8px;background:#1d1d1f;color:#fff;cursor:pointer}
.ex{margin:10px 0 18px;font-size:13px} .ex a{display:inline-block;margin:3px 6px 3px 0;padding:4px 9px;background:#fff;border:1px solid #ddd;border-radius:14px;color:#333;text-decoration:none}
.card{background:#fff;border:1px solid #e3e3e0;border-radius:12px;padding:16px 18px;margin-bottom:12px}
.chips span{display:inline-block;margin:0 8px 6px 0;padding:4px 10px;border-radius:14px;font-size:13px;background:#f0f0ee}
.route{color:#fff;font-weight:bold} .warn{background:#fde8e6!important;color:#b42318;font-weight:bold}
pre{white-space:pre-wrap;font-family:inherit;font-size:15px;line-height:1.6;margin:0}
h3{font-size:14px;color:#555;margin:0 0 8px} .small{font-size:13px;color:#444} li{margin:2px 0}
"""


def page(q: str = "", s: dict | None = None, err: str = "") -> str:
    e = html.escape
    out = [f"<!doctype html><html lang='ko'><meta charset='utf-8'><title>생활 건강 질문 도우미</title><style>{CSS}</style><body>",
           "<h1>생활 건강 질문 도우미</h1><p class='sub'>질문을 범주로 나누고, 범주마다 다른 근거·도구·형식으로 답합니다. "
           "응급·개인 진단은 사람에게 넘깁니다. 진단·처방을 대신하지 않습니다.</p>",
           f"<form><input type='text' name='q' value='{e(q)}' placeholder='예: 소비기한 지난 두부 먹어도 될까요?' autofocus>"
           "<button>묻기</button></form><div class='ex'>예시: " +
           "".join(f"<a href='/?q={e(x)}'>{e(x)}</a>" for x in EXAMPLES) + "</div>"]
    if err:
        out.append(f"<div class='card warn'>{e(err)}</div>")
    if s:
        r = s["route"]
        out.append("<div class='card chips'>"
                   f"<span class='route' style='background:{COLOR[r]}'>범주: {e(agent.ROUTE_KO[r])} ({r})</span>"
                   f"<span>확신도 {s['confidence']}</span>"
                   + (f"<span class='warn'>사람에게 넘김: {e(s.get('handoff_reason', ''))}</span>" if s["handoff"] else "<span>넘기지 않음</span>")
                   + f"<span>처리 시간 {s['seconds']}초</span></div>")
        out.append(f"<div class='card'><h3>답변</h3><pre>{e(s['text'])}</pre></div>")
        ev = s.get("evidence") or []
        doc = f"data/guide.md 의 「## {r}」 장만 읽음" if r in agent.FORMS else "근거 문서 읽지 않음"
        out.append("<div class='card small'><h3>쓴 근거</h3>"
                   f"<p>{e(doc)}</p><ul>" + "".join(f"<li>{e(x)}</li>" for x in ev) + "</ul>"
                   f"<h3>도구 결과</h3><pre>{e(s.get('tool') or '도구 없음')}</pre></div>")
        out.append("<div class='card small'><h3>처리 경로</h3><ol>" + "".join(f"<li>{e(x)}</li>" for x in s["log"]) + "</ol></div>")
    out.append("</body></html>")
    return "".join(out)


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        u = urlparse(self.path)
        if u.path != "/":
            self.send_error(404)
            return
        q = (parse_qs(u.query).get("q") or [""])[0].strip()[:300]
        s, err = None, ""
        if q:
            try:
                s = agent.run(q)
            except Exception as ex:  # 화면이 죽지 않게: 오류는 화면에 표시
                err = f"처리 중 오류: {type(ex).__name__}"
        body = page(q, s, err).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    print(f"http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
