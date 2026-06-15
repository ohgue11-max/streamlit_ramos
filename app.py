import math
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from urllib.parse import quote
from typing import Dict, List, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from openai import OpenAI
import requests


st.set_page_config(page_title="오늘의 종목 대시보드", layout="wide")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Noto Sans KR', sans-serif;
    }

    .stApp {
        background: linear-gradient(180deg, #f8fbff 0%, #ffffff 45%, #f4f7fb 100%);
    }

    .card-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        gap: 14px;
        margin-top: 8px;
        margin-bottom: 8px;
    }

    .stock-card {
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid rgba(0,0,0,0.06);
        border-radius: 18px;
        padding: 18px 18px 16px 18px;
        box-shadow: 0 8px 24px rgba(18, 38, 63, 0.06);
    }

    .stock-name {
        font-size: 1.02rem;
        font-weight: 800;
        margin-bottom: 10px;
        color: #10233d;
    }

    .stock-price {
        font-size: 1.65rem;
        font-weight: 800;
        margin-bottom: 8px;
        color: #0f172a;
    }

    .stock-change {
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: -0.01em;
    }

    .section-title {
        font-size: 1.35rem;
        font-weight: 800;
        margin: 0.5rem 0 0.4rem 0;
        color: #0f172a;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


KOREAN_STOCKS: List[Tuple[str, str]] = [
    ("005930.KS", "삼성전자"),
    ("000660.KS", "SK하이닉스"),
    ("035420.KS", "NAVER"),
    ("051910.KS", "LG화학"),
    ("006400.KS", "삼성SDI"),
    ("035720.KS", "카카오"),
    ("207940.KS", "삼성바이오로직스"),
    ("005380.KS", "현대차"),
    ("000270.KS", "기아"),
    ("068270.KS", "셀트리온"),
]

FOREIGN_STOCKS: List[Tuple[str, str]] = [
    ("AAPL", "Apple"),
    ("MSFT", "Microsoft"),
    ("NVDA", "NVIDIA"),
    ("AMZN", "Amazon"),
    ("GOOGL", "Alphabet"),
    ("META", "Meta"),
]


@st.cache_data(ttl=60 * 15)
def fetch_history(ticker: str, period: str) -> pd.DataFrame:
    data = yf.Ticker(ticker).history(period=period, auto_adjust=False)
    if data is None or data.empty:
        return pd.DataFrame()
    data = data.reset_index()
    if "Date" not in data.columns and "Datetime" in data.columns:
        data = data.rename(columns={"Datetime": "Date"})
    return data


@st.cache_data(ttl=60 * 30)
def fetch_news(ticker: str) -> List[dict]:
    try:
        return yf.Ticker(ticker).news or []
    except Exception:
        return []


def parse_key_values(text: str) -> Dict[str, str]:
    params: Dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if key:
            params[key] = value
    return params


def format_price(value: float) -> str:
    if pd.isna(value):
        return "-"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:,.2f}"


def get_current_info(ticker: str, name: str) -> Dict[str, float | str | None]:
    hist = fetch_history(ticker, "10d")
    if hist.empty or len(hist) < 2:
        return {"name": name, "price": None, "change_pct": None}

    close = hist["Close"].dropna()
    if len(close) < 2:
        return {"name": name, "price": None, "change_pct": None}

    latest = float(close.iloc[-1])
    prev = float(close.iloc[-2])
    change_pct = ((latest - prev) / prev) * 100 if prev else None
    return {"name": name, "price": latest, "change_pct": change_pct}


def make_card(info: Dict[str, float | str | None]) -> str:
    name = info["name"]
    price = info["price"]
    change_pct = info["change_pct"]

    if price is None or change_pct is None or (isinstance(change_pct, float) and math.isnan(change_pct)):
        change_text = "데이터 없음"
        change_color = "#64748b"
    else:
        sign = "+" if float(change_pct) >= 0 else ""
        change_text = f"{sign}{float(change_pct):.2f}%"
        change_color = "#FF4444" if float(change_pct) >= 0 else "#0066CC"

    price_text = "-" if price is None else format_price(float(price))
    return f"""
    <div class="stock-card">
        <div class="stock-name">{name}</div>
        <div class="stock-price">{price_text}</div>
        <div class="stock-change" style="color: {change_color};">{change_text}</div>
    </div>
    """


def build_line_chart(tickers: List[Tuple[str, str]], title: str, period: str = "30d") -> go.Figure:
    fig = go.Figure()
    for ticker, name in tickers:
        hist = fetch_history(ticker, period)
        if hist.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=hist["Date"],
                y=hist["Close"],
                mode="lines",
                name=name,
                line=dict(width=2.5),
            )
        )
    fig.update_layout(
        title=title,
        height=480,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_white",
        hovermode="x unified",
        legend_title_text="",
        font=dict(family="Noto Sans KR, sans-serif"),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig


def build_volatility_chart(tickers: List[Tuple[str, str]], title: str, period: str) -> go.Figure:
    labels = []
    values = []
    for ticker, name in tickers:
        hist = fetch_history(ticker, period)
        if hist.empty or len(hist) < 2:
            continue
        daily_ret = hist["Close"].pct_change().dropna() * 100
        if daily_ret.empty:
            continue
        labels.append(name)
        values.append(float(daily_ret.std()))

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color="#0ea5e9",
                text=[f"{v:.2f}%" for v in values],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        height=460,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_white",
        font=dict(family="Noto Sans KR, sans-serif"),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(title_text="일간 변동성(표준편차, %)", showgrid=True, gridcolor="rgba(148,163,184,0.18)")
    return fig


def build_stock_context() -> str:
    lines = []
    for ticker, name in KOREAN_STOCKS + FOREIGN_STOCKS:
        hist = fetch_history(ticker, "30d")
        if hist.empty or len(hist) < 2:
            continue
        close = hist["Close"].dropna()
        if len(close) < 2:
            continue
        latest = float(close.iloc[-1])
        prev = float(close.iloc[-2])
        change_pct = ((latest - prev) / prev) * 100 if prev else 0.0
        vol = float((hist["Close"].pct_change().dropna() * 100).std())
        lines.append(
            f"- {name} ({ticker}): 현재가 {latest:.2f}, 전일 대비 {change_pct:+.2f}%, 30일 일간 변동성 {vol:.2f}%"
        )
    return "\n".join(lines)


def build_news_context(limit_per_stock: int = 2) -> List[Tuple[str, List[dict]]]:
    items = []
    for ticker, name in KOREAN_STOCKS[:5] + FOREIGN_STOCKS[:5]:
        news = fetch_news(ticker)[:limit_per_stock]
        items.append((name, news))
    return items


def fetch_opendart_disclosures(api_key: str, stock_code: str, page_count: int = 5) -> List[dict]:
    if not api_key or not stock_code:
        return []
    url = "https://opendart.fss.or.kr/api/list.json"
    params = {
        "crtfc_key": api_key,
        "stock_code": stock_code,
        "page_count": page_count,
        "sort": "date",
        "sort_mth": "desc",
    }
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()
    if payload.get("status") != "000":
        return []
    return payload.get("list", [])


def build_opendart_context(stock_code: str, api_key: str) -> str:
    disclosures = fetch_opendart_disclosures(api_key, stock_code)
    if not disclosures:
        return "OpenDART 공시 데이터가 없습니다."
    lines = []
    for item in disclosures[:5]:
        corp_name = item.get("corp_name", "")
        report_nm = item.get("report_nm", "")
        rcept_dt = item.get("rcept_dt", "")
        flr_nm = item.get("flr_nm", "")
        lines.append(f"- {corp_name} / {report_nm} / {rcept_dt} / {flr_nm}")
    return "\n".join(lines)


def fetch_public_api_json(endpoint: str, service_key: str, params_text: str) -> str:
    if not endpoint or not service_key:
        return "공공기관 API endpoint 또는 serviceKey가 비어 있습니다."
    params = parse_key_values(params_text)
    if "serviceKey" not in params:
        params["serviceKey"] = service_key
    elif not params["serviceKey"]:
        params["serviceKey"] = service_key
    headers = {"Accept": "application/json"}
    response = requests.get(endpoint, params=params, headers=headers, timeout=20)
    response.raise_for_status()
    try:
        data = response.json()
        return pd.json_normalize(data).to_string(index=False)
    except Exception:
        return response.text[:4000]


def summarize_news_block() -> str:
    blocks = []
    for name, news_items in build_news_context():
        if not news_items:
            continue
        headlines = []
        for item in news_items:
            title = item.get("title", "").strip()
            publisher = item.get("publisher", "").strip()
            if title:
                if publisher:
                    headlines.append(f"{title} ({publisher})")
                else:
                    headlines.append(title)
        if headlines:
            blocks.append(f"{name}: " + " / ".join(headlines))
    return "\n".join(blocks)


def ask_chatbot(api_key: str, question: str) -> str:
    client = OpenAI(api_key=api_key)
    stock_context = build_stock_context()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": (
                    "당신은 주식 대시보드 보조 챗봇입니다. "
                    "아래 yfinance로 수집된 데이터를 바탕으로만 답변하세요. "
                    "확실하지 않으면 추정이라고 명확히 말하고, 투자 조언이 아니라 정보 제공임을 밝히세요. "
                    "답변은 한국어로 간결하게 작성하세요."
                ),
            },
            {
                "role": "user",
                "content": f"현재 종목 데이터:\n{stock_context}\n\n사용자 질문: {question}",
            },
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content or "답변을 생성하지 못했습니다."


def build_report_text() -> str:
    stock_lines = []
    for ticker, name in KOREAN_STOCKS[:5]:
        info = get_current_info(ticker, name)
        stock_lines.append(
            f"{name}: 현재가 {format_price(info['price']) if info['price'] is not None else '-'}, "
            f"전일 대비 {info['change_pct']:+.2f}%" if info["change_pct"] is not None else f"{name}: 데이터 없음"
        )
    news_text = summarize_news_block()
    dart_text = ""
    if st.session_state.get("dart_api_key") and st.session_state.get("dart_stock_code"):
        try:
            dart_text = build_opendart_context(
                st.session_state["dart_stock_code"],
                st.session_state["dart_api_key"],
            )
        except Exception as exc:
            dart_text = f"OpenDART 조회 실패: {exc}"
    public_api_text = st.session_state.get("public_api_preview", "")
    report = [
        "오늘의 종목 및 뉴스 보고서",
        "",
        "[주요 종목]",
        *stock_lines,
        "",
        "[뉴스 요약]",
        news_text if news_text else "수집된 뉴스가 없습니다.",
        "",
        "[OpenDART 공시]",
        dart_text if dart_text else "OpenDART 설정이 없습니다.",
        "",
        "[공공기관 API]",
        public_api_text if public_api_text else "공공기관 API 설정이 없습니다.",
        "",
        "[참고]",
        "본 보고서는 yfinance 수집 데이터와 뉴스 헤드라인을 기반으로 생성되었습니다.",
    ]
    return "\n".join(report)


def build_report_html() -> str:
    report_text = build_report_text().replace("\n", "<br>")
    return f"""
    <html>
      <body style="font-family: Arial, 'Noto Sans KR', sans-serif; line-height: 1.6; color: #0f172a;">
        <h2>오늘의 종목 및 뉴스 보고서</h2>
        <p>{report_text}</p>
      </body>
    </html>
    """


def send_mail_smtp(
    smtp_host: str,
    smtp_port: int,
    sender_email: str,
    app_password: str,
    recipient_email: str,
    subject: str,
    html_body: str,
) -> None:
    message = MIMEMultipart("alternative")
    message["From"] = sender_email
    message["To"] = recipient_email
    message["Subject"] = subject
    message.attach(MIMEText(html_body, "html", "utf-8"))

    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        server.starttls()
        server.login(sender_email, app_password)
        server.sendmail(sender_email, [recipient_email], message.as_string())


st.title("오늘의 종목 대시보드")
st.caption("yfinance 기반으로 한국/해외 종목을 한눈에 보고, OpenAI 챗봇과 SMTP 메일 발송을 사용할 수 있습니다.")

period_label = st.sidebar.radio("조회 기간 선택", ["7일", "30일", "90일"], index=1)
period_map = {"7일": "7d", "30일": "30d", "90일": "90d"}
selected_period = period_map[period_label]

st.sidebar.divider()
st.sidebar.subheader("챗봇 설정")
api_key = st.sidebar.text_input("OpenAI API Key", type="password", help="입력한 키는 현재 세션에서만 사용됩니다.")
st.sidebar.caption("모델: gpt-4o-mini")

st.sidebar.divider()
st.sidebar.subheader("SMTP 메일 설정")
smtp_host = st.sidebar.text_input("SMTP 서버", value="smtp.gmail.com")
smtp_port = st.sidebar.number_input("SMTP 포트", value=587, step=1)
sender_email = st.sidebar.text_input("발신 계정")
app_password = st.sidebar.text_input("앱 비밀번호", type="password")
recipient_email = st.sidebar.text_input("수신 이메일")
mail_subject = st.sidebar.text_input("메일 제목", value="오늘의 종목 및 뉴스 보고서")

st.sidebar.divider()
st.sidebar.subheader("OpenDART 설정")
dart_api_key = st.sidebar.text_input("OpenDART API Key", type="password")
dart_stock_label = st.sidebar.selectbox("공시 조회 종목", [name for _, name in KOREAN_STOCKS], index=0)
dart_stock_code = next(code for code, name in KOREAN_STOCKS if name == dart_stock_label)
st.session_state["dart_api_key"] = dart_api_key
st.session_state["dart_stock_code"] = dart_stock_code

st.sidebar.divider()
st.sidebar.subheader("공공기관 API 설정")
public_api_service_key = st.sidebar.text_input("공공기관 serviceKey", type="password")
public_api_endpoint = st.sidebar.text_input(
    "API endpoint",
    value="https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList",
)
public_api_params = st.sidebar.text_area(
    "추가 파라미터 (key=value)",
    value="dataType=JSON\nnumOfRows=5\npageNo=1\nstnId=108\ntm=202406150100",
    height=120,
)
if st.sidebar.button("공공기관 API 미리보기"):
    try:
        preview = fetch_public_api_json(public_api_endpoint, public_api_service_key, public_api_params)
        st.session_state["public_api_preview"] = preview
        st.sidebar.success("미리보기 데이터를 불러왔습니다.")
    except Exception as exc:
        st.sidebar.error(f"조회 실패: {exc}")
        st.session_state["public_api_preview"] = ""

st.markdown('<div class="section-title">한국 종목 10개</div>', unsafe_allow_html=True)
cards = [make_card(get_current_info(ticker, name)) for ticker, name in KOREAN_STOCKS]
st.markdown(f'<div class="card-grid">{"".join(cards)}</div>', unsafe_allow_html=True)

st.markdown('<div class="section-title">종가 추이</div>', unsafe_allow_html=True)
line_tabs = st.tabs(["한국", "해외"])
with line_tabs[0]:
    st.plotly_chart(build_line_chart(KOREAN_STOCKS, "한국 종목 종가 추이", "30d"), use_container_width=True)
with line_tabs[1]:
    st.plotly_chart(build_line_chart(FOREIGN_STOCKS, "해외 종목 종가 추이", "30d"), use_container_width=True)

st.markdown('<div class="section-title">일간 변동성</div>', unsafe_allow_html=True)
vol_tabs = st.tabs(["한국", "해외"])
with vol_tabs[0]:
    st.plotly_chart(build_volatility_chart(KOREAN_STOCKS, f"한국 종목 일간 변동성 ({period_label})", selected_period), use_container_width=True)
with vol_tabs[1]:
    st.plotly_chart(build_volatility_chart(FOREIGN_STOCKS, f"해외 종목 일간 변동성 ({period_label})", selected_period), use_container_width=True)

st.markdown('<div class="section-title">주식 데이터 챗봇</div>', unsafe_allow_html=True)
st.write("종목명, 등락률, 변동성 같은 대시보드 데이터를 바탕으로 질문할 수 있습니다.")

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = [
        {"role": "assistant", "content": "안녕하세요. 상단 종목 데이터나 차트 내용을 바탕으로 질문해 주세요."}
    ]

for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_prompt = st.chat_input("예: 오늘 가장 많이 오른 한국 종목은 뭐야?")

if user_prompt:
    st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    if not api_key:
        answer = "왼쪽 사이드바에 OpenAI API Key를 입력해 주세요."
    else:
        with st.chat_message("assistant"):
            with st.spinner("답변 생성 중..."):
                try:
                    answer = ask_chatbot(api_key, user_prompt)
                except Exception as exc:
                    answer = f"챗봇 응답 생성 실패: {exc}"
            st.markdown(answer)

    st.session_state.chat_messages.append({"role": "assistant", "content": answer})

st.markdown('<div class="section-title">OpenDART / 공공기관 API</div>', unsafe_allow_html=True)
api_tabs = st.tabs(["OpenDART 공시", "공공기관 API"])

with api_tabs[0]:
    st.write("선택한 한국 종목의 최근 공시를 OpenDART에서 불러옵니다.")
    if dart_api_key:
        try:
            dart_items = fetch_opendart_disclosures(dart_api_key, dart_stock_code)
            if dart_items:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "회사명": item.get("corp_name", ""),
                                "보고서명": item.get("report_nm", ""),
                                "접수일자": item.get("rcept_dt", ""),
                                "제출인": item.get("flr_nm", ""),
                            }
                            for item in dart_items
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("공시 결과가 없습니다. API 키나 종목을 확인해 주세요.")
        except Exception as exc:
            st.error(f"OpenDART 조회 실패: {exc}")
    else:
        st.info("사이드바에 OpenDART API Key를 입력하면 공시를 조회할 수 있습니다.")

with api_tabs[1]:
    st.write("공공데이터포털 API를 범용 JSON 방식으로 호출할 수 있습니다.")
    if st.session_state.get("public_api_preview"):
        st.code(st.session_state["public_api_preview"], language="text")
    else:
        st.info("사이드바에서 API endpoint와 serviceKey를 넣고 미리보기를 눌러 주세요.")

st.markdown('<div class="section-title">보고서 메일 발송</div>', unsafe_allow_html=True)
st.write("수집한 주식 데이터와 뉴스 헤드라인을 바탕으로 보고서를 작성해 SMTP로 전송합니다.")

with st.form("mail_form", clear_on_submit=False):
    report_preview = build_report_text()
    st.text_area("보고서 미리보기", value=report_preview, height=260)
    send_clicked = st.form_submit_button("보고서 메일 보내기")

    if send_clicked:
        if not all([smtp_host, smtp_port, sender_email, app_password, recipient_email]):
            st.error("SMTP 서버, 포트, 발신 계정, 앱 비밀번호, 수신 이메일을 모두 입력해 주세요.")
        else:
            try:
                html_body = build_report_html()
                send_mail_smtp(
                    smtp_host=smtp_host,
                    smtp_port=int(smtp_port),
                    sender_email=sender_email,
                    app_password=app_password,
                    recipient_email=recipient_email,
                    subject=mail_subject,
                    html_body=html_body,
                )
                st.success(f"메일을 보냈습니다: {recipient_email}")
            except Exception as exc:
                st.error(f"메일 전송 실패: {exc}")
