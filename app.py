# app.py
# Streamlit "AI 습관 트래커" - single-file app
# Run: streamlit run app.py
#
# Required packages:
#   pip install streamlit pandas requests openai

from __future__ import annotations

import os
import re
from datetime import date, timedelta
from typing import Dict, Any, Optional, Tuple, List

import requests
import pandas as pd
import streamlit as st

# OpenAI (official SDK)
from openai import OpenAI  # uses OPENAI_API_KEY env by default, but we'll pass api_key explicitly


# =========================
# Page config
# =========================
st.set_page_config(page_title="AI 습관 트래커", page_icon="📊", layout="wide")


# =========================
# Sidebar: API keys
# =========================
st.sidebar.header("🔑 API 설정")

openai_api_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")
owm_api_key = st.sidebar.text_input("OpenWeatherMap API Key", type="password", placeholder="...")

st.sidebar.caption(
    "키는 브라우저 세션에만 저장됩니다(session_state) - 배포 시에는 Secrets 사용을 권장합니다."
)


# =========================
# Constants / UI options
# =========================
HABITS = [
    ("wake", "🌅", "기상 미션"),
    ("water", "💧", "물 마시기"),
    ("study", "📚", "공부/독서"),
    ("workout", "🏃", "운동하기"),
    ("sleep", "🛌", "수면"),
]

CITIES = [
    "Seoul",
    "Busan",
    "Incheon",
    "Daegu",
    "Daejeon",
    "Gwangju",
    "Suwon",
    "Ulsan",
    "Jeju",
    "Sejong",
]

COACH_STYLES = {
    "스파르타 코치": "sparta",
    "따뜻한 멘토": "mentor",
    "게임 마스터": "gm",
}


# =========================
# Helpers: session_state init
# =========================
def _sample_days() -> List[Dict[str, Any]]:
    """Demo 6 days of sample data (for chart), excluding today."""
    # deterministic-ish demo pattern
    base = date.today() - timedelta(days=6)  # 6 days ago
    samples = []
    patterns = [
        # (habits_checked, mood)
        (["wake", "water", "study"], 6),
        (["wake", "water", "study", "workout"], 7),
        (["wake", "water"], 5),
        (["wake", "water", "study", "sleep"], 7),
        (["wake", "study", "workout", "sleep"], 8),
        (["wake", "water", "study", "workout", "sleep"], 9),
    ]

    for i in range(6):
        d = base + timedelta(days=i)
        checked, mood = patterns[i]
        habits_dict = {k: (k in checked) for k, _, _ in HABITS}
        samples.append(
            {
                "date": d.isoformat(),
                "city": "Seoul",
                "coach_style": "mentor",
                "mood": mood,
                "habits": habits_dict,
            }
        )
    return samples


def init_state() -> None:
    if "records" not in st.session_state:
        st.session_state.records = _sample_days()  # 6 days demo

    if "today" not in st.session_state:
        st.session_state.today = {
            "date": date.today().isoformat(),
            "city": "Seoul",
            "coach_style": "mentor",
            "mood": 7,
            "habits": {k: False for k, _, _ in HABITS},
        }

    if "last_report" not in st.session_state:
        st.session_state.last_report = None

    if "last_weather" not in st.session_state:
        st.session_state.last_weather = None

    if "last_dog" not in st.session_state:
        st.session_state.last_dog = None


init_state()


# =========================
# API: Weather / Dog
# =========================
def get_weather(city: str, api_key: str) -> Optional[Dict[str, Any]]:
    """
    OpenWeatherMap current weather
    - Korean language, Celsius
    - timeout=10
    - Failure -> None
    """
    if not api_key:
        return None

    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": city,
        "appid": api_key,
        "units": "metric",
        "lang": "kr",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()

        weather_desc = (data.get("weather") or [{}])[0].get("description")
        main = data.get("main") or {}
        temp = main.get("temp")
        feels = main.get("feels_like")
        humidity = main.get("humidity")

        wind = data.get("wind") or {}
        wind_speed = wind.get("speed")

        return {
            "city": city,
            "description": weather_desc,
            "temp_c": temp,
            "feels_like_c": feels,
            "humidity": humidity,
            "wind_speed": wind_speed,
        }
    except Exception:
        return None


def _breed_from_dog_url(image_url: str) -> str:
    """
    Dog CEO image URL typically contains `/breeds/<breed>/...`
    Example: https://images.dog.ceo/breeds/hound-afghan/n02088094_1003.jpg
    """
    try:
        m = re.search(r"/breeds/([^/]+)/", image_url)
        if not m:
            return "알 수 없음"
        raw = m.group(1)  # e.g., hound-afghan or shiba
        parts = raw.split("-")
        # If it's like "hound-afghan", treat last as sub-breed for nicer label
        # We'll just title-case all parts.
        pretty = " ".join(p.title() for p in parts)
        return pretty
    except Exception:
        return "알 수 없음"


def get_dog_image() -> Optional[Dict[str, Any]]:
    """
    Dog CEO random image
    - timeout=10
    - Failure -> None
    """
    url = "https://dog.ceo/api/breeds/image/random"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        image_url = data.get("message")
        if not image_url:
            return None
        breed = _breed_from_dog_url(image_url)
        return {"image_url": image_url, "breed": breed}
    except Exception:
        return None


# =========================
# AI Coach: prompt + report
# =========================
def _system_prompt(style_key: str) -> str:
    if style_key == "sparta":
        return (
            "너는 엄격한 스파르타 코치다. "
            "핑계는 차단하고, 핵심만 찌르며, 행동을 강하게 요구한다. "
            "단, 모욕/비하 없이 단호하고 구체적으로 말한다."
        )
    if style_key == "gm":
        return (
            "너는 RPG 게임 마스터다. "
            "사용자의 하루를 퀘스트/스탯/보상 개념으로 재해석해서 재미있게 피드백한다. "
            "유치하지 않게, 짧고 타격감 있게."
        )
    # mentor default
    return (
        "너는 따뜻한 멘토다. "
        "사용자의 작은 성취를 인정하고, 다음 행동을 쉽게 만들며, 부담을 줄이는 방식으로 코칭한다. "
        "감정 공감은 짧게, 실행 제안은 구체적으로."
    )


def _habits_summary(habits: Dict[str, bool]) -> Tuple[int, int, List[str], List[str]]:
    total = len(HABITS)
    done_keys = [k for k, _, _ in HABITS if habits.get(k)]
    miss_keys = [k for k, _, _ in HABITS if not habits.get(k)]

    label_map = {k: label for k, _, label in HABITS}
    done_labels = [label_map[k] for k in done_keys]
    miss_labels = [label_map[k] for k in miss_keys]
    return len(done_keys), total, done_labels, miss_labels


def generate_report(
    openai_key: str,
    coach_style_key: str,
    today_payload: Dict[str, Any],
    weather: Optional[Dict[str, Any]],
    dog: Optional[Dict[str, Any]],
) -> Optional[str]:
    """
    OpenAI Responses API
    - model: gpt-5-mini
    - Failure -> None
    """
    if not openai_key:
        return None

    done_cnt, total_cnt, done_labels, miss_labels = _habits_summary(today_payload["habits"])
    rate = round(done_cnt / total_cnt * 100)

    weather_text = "날씨 정보 없음"
    if weather:
        weather_text = (
            f"{weather.get('city')} - {weather.get('description')}, "
            f"{weather.get('temp_c')}°C(체감 {weather.get('feels_like_c')}°C), "
            f"습도 {weather.get('humidity')}%, 바람 {weather.get('wind_speed')}m/s"
        )

    dog_text = "강아지 정보 없음"
    if dog:
        dog_text = f"품종: {dog.get('breed')}, 이미지URL: {dog.get('image_url')}"

    # 요구 출력 형식
    format_spec = (
        "아래 형식으로만 출력해:\n"
        "1) 컨디션 등급: (S/A/B/C/D 중 하나)\n"
        "2) 습관 분석: (잘한 점 1~2개 - 개선 포인트 1~2개)\n"
        "3) 날씨 코멘트: (날씨를 고려한 짧은 조언)\n"
        "4) 내일 미션: (체크박스 습관 기준 - 3개 이하 - 아주 구체적으로)\n"
        "5) 오늘의 한마디: (한 줄)\n"
    )

    user_text = (
        f"오늘 날짜: {today_payload['date']}\n"
        f"도시: {today_payload['city']}\n"
        f"기분(1~10): {today_payload['mood']}\n"
        f"달성률: {rate}% ({done_cnt}/{total_cnt})\n"
        f"달성 습관: {', '.join(done_labels) if done_labels else '없음'}\n"
        f"미달성 습관: {', '.join(miss_labels) if miss_labels else '없음'}\n"
        f"날씨: {weather_text}\n"
        f"강아지: {dog_text}\n\n"
        f"{format_spec}"
    )

    try:
        client = OpenAI(api_key=openai_key)
        resp = client.responses.create(
            model="gpt-5-mini",
            input=[
                {"role": "system", "content": _system_prompt(coach_style_key)},
                {"role": "user", "content": user_text},
            ],
        )
        # Official SDK convenience property
        report_text = getattr(resp, "output_text", None)
        if not report_text:
            # fallback: try to stringify
            report_text = str(resp)
        return report_text
    except Exception:
        return None


# =========================
# Header
# =========================
st.title("📊 AI 습관 트래커")
st.caption("오늘의 습관 체크 - 7일 흐름 - 날씨/강아지/AI 코치 리포트까지 한 번에.")


# =========================
# Habit check-in UI
# =========================
st.subheader("✅ 오늘 체크인")

col_a, col_b = st.columns(2, gap="large")

# Two-column checkbox layout (2 columns, 5 items)
left, right = st.columns(2, gap="large")

today = st.session_state.today

with left:
    for key, emoji, label in HABITS[:3]:
        today["habits"][key] = st.checkbox(
            f"{emoji} {label}",
            value=bool(today["habits"].get(key, False)),
            key=f"habit_{key}",
        )

with right:
    for key, emoji, label in HABITS[3:]:
        today["habits"][key] = st.checkbox(
            f"{emoji} {label}",
            value=bool(today["habits"].get(key, False)),
            key=f"habit_{key}",
        )

today["mood"] = st.slider("🙂 기분 점수", min_value=1, max_value=10, value=int(today.get("mood", 7)))

col_city, col_style = st.columns([1, 1], gap="large")
with col_city:
    today["city"] = st.selectbox("🏙️ 도시 선택", CITIES, index=CITIES.index(today.get("city", "Seoul")))
with col_style:
    style_label = st.radio("🎭 코치 스타일", list(COACH_STYLES.keys()), horizontal=True)
    today["coach_style"] = COACH_STYLES[style_label]

# persist
st.session_state.today = today


# =========================
# Metrics + chart data
# =========================
done_cnt, total_cnt, done_labels, miss_labels = _habits_summary(today["habits"])
achievement_rate = round(done_cnt / total_cnt * 100)

m1, m2, m3 = st.columns(3, gap="large")
m1.metric("달성률", f"{achievement_rate}%")
m2.metric("달성 습관", f"{done_cnt}개", help=", ".join(done_labels) if done_labels else "아직 달성한 습관이 없습니다.")
m3.metric("기분", f"{today['mood']}/10")

st.divider()

st.subheader("📈 최근 7일 달성률")

# Combine demo 6 days + today => 7 days
# Ensure we keep only one record per date
records_map = {r["date"]: r for r in st.session_state.records}
records_map[today["date"]] = today  # overwrite / insert today

# rebuild ordered by date ascending, last 7 days window
all_dates = sorted(records_map.keys())
# keep last 7 by date
last7_dates = all_dates[-7:]
last7 = [records_map[d] for d in last7_dates]

def _calc_rate(rec: Dict[str, Any]) -> int:
    d, t, *_ = _habits_summary(rec["habits"])
    return round(d / t * 100)

chart_df = pd.DataFrame(
    {
        "date": [r["date"] for r in last7],
        "achievement_rate": [_calc_rate(r) for r in last7],
        "mood": [r["mood"] for r in last7],
    }
)

chart_df["date"] = pd.to_datetime(chart_df["date"])
chart_df = chart_df.sort_values("date")

st.bar_chart(chart_df.set_index("date")["achievement_rate"])


# Save back (session_state)
st.session_state.records = [records_map[d] for d in sorted(records_map.keys())]


# =========================
# Report generation UI
# =========================
st.divider()
st.subheader("🧠 AI 코치 컨디션 리포트")

btn = st.button("컨디션 리포트 생성", type="primary", use_container_width=True)

if btn:
    # Fetch weather + dog
    weather = get_weather(today["city"], owm_api_key)
    dog = get_dog_image()

    st.session_state.last_weather = weather
    st.session_state.last_dog = dog

    # Generate report (if key exists)
    report = generate_report(
        openai_key=openai_api_key,
        coach_style_key=today["coach_style"],
        today_payload=today,
        weather=weather,
        dog=dog,
    )
    st.session_state.last_report = report


# =========================
# Display results
# =========================
weather = st.session_state.last_weather
dog = st.session_state.last_dog
report = st.session_state.last_report

c1, c2 = st.columns(2, gap="large")

with c1:
    st.markdown("### 🌦️ 오늘 날씨")
    if weather:
        st.write(f"**도시:** {weather.get('city')}")
        st.write(f"**상태:** {weather.get('description')}")
        st.write(f"**기온:** {weather.get('temp_c')}°C (체감 {weather.get('feels_like_c')}°C)")
        st.write(f"**습도:** {weather.get('humidity')}%")
        st.write(f"**바람:** {weather.get('wind_speed')} m/s")
    else:
        st.info("날씨 정보를 가져오지 못했습니다. (API Key/도시/네트워크 확인)")

with c2:
    st.markdown("### 🐶 오늘의 강아지")
    if dog:
        st.write(f"**품종:** {dog.get('breed')}")
        st.image(dog.get("image_url"), use_container_width=True)
    else:
        st.info("강아지 이미지를 가져오지 못했습니다. (네트워크 확인)")

st.markdown("### 📝 AI 리포트")
if report:
    st.markdown(report)
elif btn and (not openai_api_key):
    st.warning("OpenAI API Key를 사이드바에 입력하면 리포트를 생성할 수 있습니다.")
elif btn and openai_api_key and (report is None):
    st.error("리포트 생성에 실패했습니다. (API Key/요금/네트워크/모델 접근 권한 확인)")


# =========================
# Share text (st.code)
# =========================
st.markdown("### 📌 공유용 텍스트")

weather_line = "날씨: 정보 없음"
if weather:
    weather_line = (
        f"날씨: {weather.get('city')} - {weather.get('description')}, "
        f"{weather.get('temp_c')}°C(체감 {weather.get('feels_like_c')}°C)"
    )

dog_line = "강아지: 정보 없음"
if dog:
    dog_line = f"강아지: {dog.get('breed')}"

share = (
    f"📊 AI 습관 트래커 ({today['date']})\n"
    f"- 달성률: {achievement_rate}% ({done_cnt}/{total_cnt})\n"
    f"- 달성: {', '.join(done_labels) if done_labels else '없음'}\n"
    f"- 기분: {today['mood']}/10\n"
    f"- {weather_line}\n"
    f"- {dog_line}\n\n"
    f"🧠 AI 리포트:\n{report if report else '(리포트 없음)'}\n"
)

st.code(share, language="text")


# =========================
# API guide (expander)
# =========================
with st.expander("🔎 API 안내 / 설정 팁"):
    st.markdown(
        """
**1) OpenAI API Key**
- OpenAI 대시보드에서 발급한 키를 사용합니다.
- 이 앱은 **Responses API** 방식으로 호출합니다.
- 모델: `gpt-5-mini`

**2) OpenWeatherMap API Key**
- OpenWeatherMap에서 키 발급 후 사용합니다.
- 현재 날씨(Current Weather) API를 사용합니다.
- 옵션: `units=metric` (섭씨), `lang=kr` (한국어)

**3) Dog CEO**
- 무료 공개 API입니다.
- 랜덤 이미지 URL에서 품종을 추정합니다(`/breeds/<breed>/...`).

**4) 배포 팁**
- Streamlit Community Cloud 배포 시 `st.secrets`로 키를 관리하는 방식을 권장합니다.
        """
    )
# =========================
# (continue) Quality-of-life: 저장/히스토리/다운로드/리셋 + 캐싱 + Secrets fallback
# 아래 코드를 app.py 맨 아래(Expander 다음) 또는 적당한 위치에 추가하세요.
# =========================

# ---- Secrets fallback (if sidebar empty) ----
# Streamlit Cloud 배포 시 st.secrets["OPENAI_API_KEY"], st.secrets["OPENWEATHER_API_KEY"] 지원
if not openai_api_key:
    openai_api_key = st.secrets.get("OPENAI_API_KEY", "")
if not owm_api_key:
    owm_api_key = st.secrets.get("OPENWEATHER_API_KEY", "")

# ---- Caching (avoid repeated API hits during reruns) ----
@st.cache_data(ttl=600, show_spinner=False)
def cached_weather(city: str, api_key: str) -> Optional[Dict[str, Any]]:
    return get_weather(city, api_key)

@st.cache_data(ttl=600, show_spinner=False)
def cached_dog() -> Optional[Dict[str, Any]]:
    return get_dog_image()

# ---- Controls ----
st.divider()
st.subheader("🗂️ 기록 관리")

ctl1, ctl2, ctl3, ctl4 = st.columns([1, 1, 1, 2], gap="large")

with ctl1:
    save_today = st.button("💾 오늘 기록 저장", use_container_width=True)
with ctl2:
    reset_today = st.button("♻️ 오늘 체크 초기화", use_container_width=True)
with ctl3:
    clear_cache = st.button("🧹 캐시 비우기", use_container_width=True)

with ctl4:
    st.caption("저장하면 7일 차트/히스토리에 반영됩니다. (session_state 기반)")

if clear_cache:
    cached_weather.clear()
    cached_dog.clear()
    st.toast("캐시를 비웠습니다.")

if reset_today:
    st.session_state.today = {
        "date": date.today().isoformat(),
        "city": today.get("city", "Seoul"),
        "coach_style": today.get("coach_style", "mentor"),
        "mood": 7,
        "habits": {k: False for k, _, _ in HABITS},
    }
    # 체크박스 키도 초기화
    for key, _, _ in HABITS:
        st.session_state[f"habit_{key}"] = False
    st.session_state.last_report = None
    st.session_state.last_weather = None
    st.session_state.last_dog = None
    st.toast("오늘 체크인을 초기화했습니다. (페이지가 자동 rerun 됩니다)")
    st.rerun()

if save_today:
    # records_map 형태로 합쳐 저장 (중복 날짜는 덮어쓰기)
    records_map = {r["date"]: r for r in st.session_state.records}
    records_map[st.session_state.today["date"]] = st.session_state.today
    st.session_state.records = [records_map[d] for d in sorted(records_map.keys())]
    st.toast("오늘 기록을 저장했습니다.")

# ---- History table + CSV download ----
st.markdown("### 📚 히스토리 (최근 14일)")

records = st.session_state.records.copy()
records_map = {r["date"]: r for r in records}
records_map[st.session_state.today["date"]] = st.session_state.today  # today 포함
records = [records_map[d] for d in sorted(records_map.keys())]

# 최근 14일
cutoff = date.today() - timedelta(days=13)
records_14 = []
for r in records:
    try:
        d = pd.to_datetime(r["date"]).date()
        if d >= cutoff:
            records_14.append(r)
    except Exception:
        pass

def _row(rec: Dict[str, Any]) -> Dict[str, Any]:
    done_cnt, total_cnt, done_labels, miss_labels = _habits_summary(rec["habits"])
    rate = round(done_cnt / total_cnt * 100)
    return {
        "date": rec["date"],
        "city": rec.get("city"),
        "coach_style": rec.get("coach_style"),
        "mood": rec.get("mood"),
        "achievement_rate": rate,
        "done": ", ".join(done_labels) if done_labels else "",
        "miss": ", ".join(miss_labels) if miss_labels else "",
    }

hist_df = pd.DataFrame([_row(r) for r in records_14])
if not hist_df.empty:
    hist_df["date"] = pd.to_datetime(hist_df["date"])
    hist_df = hist_df.sort_values("date", ascending=False)

    st.dataframe(
        hist_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "achievement_rate": st.column_config.NumberColumn("achievement_rate(%)", format="%d"),
        },
    )

    csv_bytes = hist_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ CSV 다운로드",
        data=csv_bytes,
        file_name=f"ai_habit_tracker_{date.today().isoformat()}.csv",
        mime="text/csv",
        use_container_width=True,
    )
else:
    st.info("표시할 기록이 없습니다.")

# ---- Improve report generation button behavior (optional replacement) ----
# 위쪽의 btn 로직을 더 깔끔하게 하고 싶다면, 기존 'if btn:' 블록을 아래로 교체하세요.
#
# if btn:
#     with st.spinner("날씨/강아지/리포트를 생성하는 중..."):
#         weather = cached_weather(st.session_state.today["city"], owm_api_key)
#         dog = cached_dog()
#         st.session_state.last_weather = weather
#         st.session_state.last_dog = dog
#         report = generate_report(
#             openai_key=openai_api_key,
#             coach_style_key=st.session_state.today["coach_style"],
#             today_payload=st.session_state.today,
#             weather=weather,
#             dog=dog,
#         )
#         st.session_state.last_report = report
