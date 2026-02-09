# app.py
# Streamlit "AI 습관 트래커" - single-file app
# Run: streamlit run app.py
#
# Dependencies:
#   pip install streamlit pandas requests openai plotly

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Dict, Any, Optional, Tuple, List

import pandas as pd
import requests
import streamlit as st
import plotly.express as px

from openai import OpenAI


# =========================
# Page config
# =========================
st.set_page_config(page_title="AI 습관 트래커", page_icon="📊", layout="wide")


# =========================
# Sidebar: API keys + debug
# =========================
st.sidebar.header("🔑 API 설정")

openai_api_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")
owm_api_key = st.sidebar.text_input("OpenWeatherMap API Key", type="password", placeholder="...")

debug_mode = st.sidebar.toggle("🐞 디버그 모드 (API 에러 표시)", value=False)
use_city_country = st.sidebar.toggle("🌐 도시를 'City,KR'로 요청", value=True)

st.sidebar.caption("키는 이 브라우저 세션에만 입력됩니다 - 배포 시에는 Secrets 사용을 권장합니다.")

# Secrets fallback (Streamlit Cloud)
if not openai_api_key:
    openai_api_key = st.secrets.get("OPENAI_API_KEY", "")
if not owm_api_key:
    owm_api_key = st.secrets.get("OPENWEATHER_API_KEY", "")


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
# Session state init
# =========================
def _sample_days() -> List[Dict[str, Any]]:
    """Demo 6 days of sample data (excluding today)."""
    base = date.today() - timedelta(days=6)
    samples: List[Dict[str, Any]] = []
    patterns = [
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
        st.session_state.records = _sample_days()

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
# Utils
# =========================
def _habits_summary(habits: Dict[str, bool]) -> Tuple[int, int, List[str], List[str]]:
    total = len(HABITS)
    done_keys = [k for k, _, _ in HABITS if habits.get(k)]
    miss_keys = [k for k, _, _ in HABITS if not habits.get(k)]

    label_map = {k: label for k, _, label in HABITS}
    done_labels = [label_map[k] for k in done_keys]
    miss_labels = [label_map[k] for k in miss_keys]
    return len(done_keys), total, done_labels, miss_labels


# =========================
# API: Weather / Dog (with debug)
# =========================
def get_weather(city: str, api_key: str, debug: bool = False, force_kr: bool = True) -> Optional[Dict[str, Any]]:
    """
    OpenWeatherMap current weather
    - Korean language, Celsius
    - timeout=10
    - Failure -> None
    - debug=True면 에러 상세를 st.error/st.code로 출력
    """
    if not api_key:
        if debug:
            st.error("OpenWeatherMap API Key가 비어있습니다.")
        return None

    url = "https://api.openweathermap.org/data/2.5/weather"

    q = city
    if force_kr and "," not in city:
        q = f"{city},KR"

    params = {
        "q": q,
        "appid": api_key.strip(),
        "units": "metric",
        "lang": "kr",
    }

    try:
        r = requests.get(url, params=params, timeout=10)

        if r.status_code != 200:
            if debug:
                st.error(f"OpenWeatherMap 호출 실패 - HTTP {r.status_code}")
                st.code(
                    {
                        "url": url,
                        "params": {**params, "appid": "***masked***"},
                        "final_url": r.url.replace(api_key.strip(), "***masked***"),
                        "response_text": r.text[:2000],
                    },
                    language="json",
                )
            return None

        data = r.json()

        weather_desc = (data.get("weather") or [{}])[0].get("description")
        main = data.get("main") or {}
        temp = main.get("temp")
        feels = main.get("feels_like")
        humidity = main.get("humidity")

        wind = data.get("wind") or {}
        wind_speed = wind.get("speed")

        result = {
            "city": city,
            "q": q,
            "description": weather_desc,
            "temp_c": temp,
            "feels_like_c": feels,
            "humidity": humidity,
            "wind_speed": wind_speed,
        }

        if debug:
            st.success("날씨 API 호출 성공")
            st.code(result, language="json")

        return result

    except requests.exceptions.Timeout:
        if debug:
            st.error("OpenWeatherMap 요청 timeout(10초) 발생")
        return None
    except requests.exceptions.RequestException as e:
        if debug:
            st.error("OpenWeatherMap 네트워크/요청 예외")
            st.code(str(e))
        return None
    except Exception as e:
        if debug:
            st.error("OpenWeatherMap 처리 중 예외")
            st.code(str(e))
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
        raw = m.group(1)
        parts = raw.split("-")
        return " ".join(p.title() for p in parts)
    except Exception:
        return "알 수 없음"


def get_dog_image(debug: bool = False) -> Optional[Dict[str, Any]]:
    """
    Dog CEO random image
    - timeout=10
    - Failure -> None
    """
    url = "https://dog.ceo/api/breeds/image/random"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            if debug:
                st.error(f"Dog CEO 호출 실패 - HTTP {r.status_code}")
                st.code({"url": url, "response_text": r.text[:2000]}, language="json")
            return None
        data = r.json()
        image_url = data.get("message")
        if not image_url:
            if debug:
                st.error("Dog CEO 응답에 message(image_url)가 없습니다.")
                st.code(data, language="json")
            return None
        breed = _breed_from_dog_url(image_url)
        return {"image_url": image_url, "breed": breed}
    except requests.exceptions.Timeout:
        if debug:
            st.error("Dog CEO 요청 timeout(10초) 발생")
        return None
    except Exception as e:
        if debug:
            st.error("Dog CEO 처리 중 예외")
            st.code(str(e))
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
    return (
        "너는 따뜻한 멘토다. "
        "사용자의 작은 성취를 인정하고, 다음 행동을 쉽게 만들며, 부담을 줄이는 방식으로 코칭한다. "
        "감정 공감은 짧게, 실행 제안은 구체적으로."
    )


def generate_report(
    openai_key: str,
    coach_style_key: str,
    today_payload: Dict[str, Any],
    weather: Optional[Dict[str, Any]],
    dog: Optional[Dict[str, Any]],
    debug: bool = False,
) -> Optional[str]:
    """
    OpenAI Responses API
    - model: gpt-5-mini
    - Failure -> None (debug=True면 에러 출력)
    """
    if not openai_key:
        if debug:
            st.error("OpenAI API Key가 비어있습니다.")
        return None

    done_cnt, total_cnt, done_labels, miss_labels = _habits_summary(today_payload["habits"])
    rate = round(done_cnt / total_cnt * 100)

    weather_text = "날씨 정보 없음"
    if weather:
        weather_text = (
            f"{weather.get('q') or weather.get('city')} - {weather.get('description')}, "
            f"{weather.get('temp_c')}°C(체감 {weather.get('feels_like_c')}°C), "
            f"습도 {weather.get('humidity')}%, 바람 {weather.get('wind_speed')}m/s"
        )

    dog_text = "강아지 정보 없음"
    if dog:
        dog_text = f"품종: {dog.get('breed')}, 이미지URL: {dog.get('image_url')}"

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
        report_text = getattr(resp, "output_text", None)
        if not report_text:
            report_text = str(resp)

        if debug:
            st.success("OpenAI 리포트 생성 성공")

        return report_text

    except Exception as e:
        if debug:
            st.error("OpenAI 리포트 생성 실패")
            st.code(str(e))
        return None


# =========================
# Cache helpers (optional)
# =========================
@st.cache_data(ttl=600, show_spinner=False)
def cached_dog() -> Optional[Dict[str, Any]]:
    return get_dog_image(debug=False)


# =========================
# Header
# =========================
st.title("📊 AI 습관 트래커")
st.caption("오늘의 습관 체크 - 7일 흐름 - 날씨/강아지/AI 코치 리포트")


# =========================
# Habit check-in UI
# =========================
st.subheader("✅ 오늘 체크인")

today = st.session_state.today

left, right = st.columns(2, gap="large")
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

today["mood"] = st.slider("🙂 기분 슬라이더", min_value=1, max_value=10, value=int(today.get("mood", 7)))

col_city, col_style = st.columns([1, 1], gap="large")
with col_city:
    idx = CITIES.index(today.get("city", "Seoul")) if today.get("city", "Seoul") in CITIES else 0
    today["city"] = st.selectbox("🏙️ 도시 선택", CITIES, index=idx)

with col_style:
    style_label = st.radio("🎭 코치 스타일", list(COACH_STYLES.keys()), horizontal=True)
    today["coach_style"] = COACH_STYLES[style_label]

st.session_state.today = today


# =========================
# Metrics + chart
# =========================
done_cnt, total_cnt, done_labels, _ = _habits_summary(today["habits"])
achievement_rate = round(done_cnt / total_cnt * 100)

m1, m2, m3 = st.columns(3, gap="large")
m1.metric("달성률", f"{achievement_rate}%")
m2.metric("달성 습관", f"{done_cnt}개", help=", ".join(done_labels) if done_labels else "아직 달성한 습관이 없습니다.")
m3.metric("기분", f"{today['mood']}/10")

st.divider()
st.subheader("📈 최근 7일 달성률 (데모 6일 + 오늘)")

# Merge records + today (one per date)
records_map = {r["date"]: r for r in st.session_state.records}
records_map[today["date"]] = today

def _calc_rate(rec: Dict[str, Any]) -> int:
    d, t, *_ = _habits_summary(rec["habits"])
    return round(d / t * 100)

all_dates = sorted(records_map.keys())
last7_dates = all_dates[-7:]
last7 = [records_map[d] for d in last7_dates]

chart_df = pd.DataFrame(
    {
        "date": [r["date"] for r in last7],
        "achievement_rate": [_calc_rate(r) for r in last7],
    }
)
chart_df["date"] = pd.to_datetime(chart_df["date"])
chart_df = chart_df.sort_values("date")
st.bar_chart(chart_df.set_index("date")["achievement_rate"])

# Persist back
st.session_state.records = [records_map[d] for d in sorted(records_map.keys())]


# =========================
# Report generation
# =========================
st.divider()
st.subheader("🧠 AI 코치 컨디션 리포트")

btn = st.button("컨디션 리포트 생성", type="primary", use_container_width=True)

if btn:
    with st.spinner("날씨/강아지/리포트를 생성하는 중..."):
        # Weather: do NOT cache during debug - so you always see fresh error payload
        weather = get_weather(
            city=st.session_state.today["city"],
            api_key=owm_api_key,
            debug=debug_mode,
            force_kr=use_city_country,
        )
        dog = cached_dog() if not debug_mode else get_dog_image(debug=True)

        st.session_state.last_weather = weather
        st.session_state.last_dog = dog

        report = generate_report(
            openai_key=openai_api_key,
            coach_style_key=st.session_state.today["coach_style"],
            today_payload=st.session_state.today,
            weather=weather,
            dog=dog,
            debug=debug_mode,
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
        st.write(f"**도시:** {weather.get('city')}  (요청: `{weather.get('q')}`)")
        st.write(f"**상태:** {weather.get('description')}")
        st.write(f"**기온:** {weather.get('temp_c')}°C (체감 {weather.get('feels_like_c')}°C)")
        st.write(f"**습도:** {weather.get('humidity')}%")
        st.write(f"**바람:** {weather.get('wind_speed')} m/s")
    else:
        st.info("날씨 정보를 가져오지 못했습니다. (디버그 모드 ON이면 원인이 화면에 표시됩니다)")

with c2:
    st.markdown("### 🐶 오늘의 강아지")
    if dog:
        st.write(f"**품종:** {dog.get('breed')}")
        st.image(dog.get("image_url"), use_container_width=True)
    else:
        st.info("강아지 이미지를 가져오지 못했습니다. (디버그 모드 ON이면 원인이 화면에 표시됩니다)")

st.markdown("### 📝 AI 리포트")
if report:
    st.markdown(report)
elif btn and (not openai_api_key):
    st.warning("OpenAI API Key를 사이드바에 입력하면 리포트를 생성할 수 있습니다.")
elif btn and openai_api_key and (report is None):
    st.error("리포트 생성에 실패했습니다. (디버그 모드 ON이면 원인이 화면에 표시됩니다)")


# =========================
# Share text
# =========================
st.markdown("### 📌 공유용 텍스트")

done_cnt, total_cnt, done_labels, miss_labels = _habits_summary(st.session_state.today["habits"])
achievement_rate = round(done_cnt / total_cnt * 100)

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
    f"📊 AI 습관 트래커 ({st.session_state.today['date']})\n"
    f"- 달성률: {achievement_rate}% ({done_cnt}/{total_cnt})\n"
    f"- 달성: {', '.join(done_labels) if done_labels else '없음'}\n"
    f"- 미달성: {', '.join(miss_labels) if miss_labels else '없음'}\n"
    f"- 기분: {st.session_state.today['mood']}/10\n"
    f"- {weather_line}\n"
    f"- {dog_line}\n\n"
    f"🧠 AI 리포트:\n{report if report else '(리포트 없음)'}\n"
)
st.code(share, language="text")


# =========================
# Record management + history + download
# =========================
st.divider()
st.subheader("🗂️ 기록 관리")

ctl1, ctl2, ctl3 = st.columns([1, 1, 1], gap="large")
save_today = ctl1.button("💾 오늘 기록 저장", use_container_width=True)
reset_today = ctl2.button("♻️ 오늘 체크 초기화", use_container_width=True)
clear_cache = ctl3.button("🧹 캐시 비우기", use_container_width=True)

if clear_cache:
    cached_dog.clear()
    st.toast("캐시를 비웠습니다.")

if reset_today:
    st.session_state.today = {
        "date": date.today().isoformat(),
        "city": st.session_state.today.get("city", "Seoul"),
        "coach_style": st.session_state.today.get("coach_style", "mentor"),
        "mood": 7,
        "habits": {k: False for k, _, _ in HABITS},
    }
    for key, _, _ in HABITS:
        st.session_state[f"habit_{key}"] = False
    st.session_state.last_report = None
    st.session_state.last_weather = None
    st.session_state.last_dog = None
    st.toast("오늘 체크인을 초기화했습니다.")
    st.rerun()

if save_today:
    records_map = {r["date"]: r for r in st.session_state.records}
    records_map[st.session_state.today["date"]] = st.session_state.today
    st.session_state.records = [records_map[d] for d in sorted(records_map.keys())]
    st.toast("오늘 기록을 저장했습니다.")

st.markdown("### 📚 히스토리 (최근 14일)")
records = st.session_state.records.copy()
records_map = {r["date"]: r for r in records}
records_map[st.session_state.today["date"]] = st.session_state.today
records = [records_map[d] for d in sorted(records_map.keys())]

cutoff = date.today() - timedelta(days=13)
records_14: List[Dict[str, Any]] = []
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
        column_config={"achievement_rate": st.column_config.NumberColumn("achievement_rate(%)", format="%d")},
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


# =========================
# Calendar heatmap
# =========================
st.divider()
st.subheader("📅 달력형 달성률 히트맵")

range_days = st.slider("표시할 범위 (일)", min_value=30, max_value=90, value=60, step=5)
start_date = date.today() - timedelta(days=range_days - 1)
date_range = [start_date + timedelta(days=i) for i in range(range_days)]

rate_map: Dict[str, Optional[int]] = {}
for d in date_range:
    key = d.isoformat()
    if key in records_map:
        rate_map[key] = _calc_rate(records_map[key])
    else:
        rate_map[key] = 0

range_df = pd.DataFrame(
    {
        "date": [d.isoformat() for d in date_range],
        "achievement_rate": [rate_map[d.isoformat()] for d in date_range],
    }
)
range_df["date"] = pd.to_datetime(range_df["date"])
range_df["month"] = range_df["date"].dt.strftime("%Y-%m")
range_df["day"] = range_df["date"].dt.day
range_df["date_label"] = range_df["date"].dt.strftime("%Y-%m-%d")

months = sorted(range_df["month"].unique())
days = list(range(1, 32))

pivot_rate = range_df.pivot_table(index="month", columns="day", values="achievement_rate", aggfunc="first")
pivot_date = range_df.pivot_table(index="month", columns="day", values="date_label", aggfunc="first")

pivot_rate = pivot_rate.reindex(index=months, columns=days)
pivot_date = pivot_date.reindex(index=months, columns=days)

customdata = []
for month in months:
    row = []
    for day in days:
        date_label = pivot_date.loc[month, day]
        rate_value = pivot_rate.loc[month, day]
        if pd.isna(date_label):
            row.append({"date": "해당 없음", "rate": "기록 없음"})
        else:
            if pd.isna(rate_value):
                rate_value = 0
            row.append({"date": date_label, "rate": f"{int(rate_value)}%"})
    customdata.append(row)

fig = px.imshow(
    pivot_rate,
    color_continuous_scale="YlGnBu",
    zmin=0,
    zmax=100,
    aspect="auto",
)
fig.update_traces(
    customdata=customdata,
    hovertemplate="날짜: %{customdata.date}<br>달성률: %{customdata.rate}<extra></extra>",
)
fig.update_layout(
    coloraxis_colorbar_title="달성률(%)",
    xaxis_title="일",
    yaxis_title="월",
    margin=dict(l=40, r=40, t=20, b=40),
)

st.plotly_chart(fig, use_container_width=True)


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
- 도시 인식이 애매하면 **'City,KR'** 형태(예: `Seoul,KR`)로 요청하면 안정적입니다.

**3) Dog CEO**
- 무료 공개 API입니다.
- 랜덤 이미지 URL에서 품종을 추정합니다(`/breeds/<breed>/...`).

**4) 디버그 모드**
- 디버그 모드를 켜면, OpenWeatherMap/Dog/OpenAI 호출 실패 시
  HTTP 코드 - 요청 URL - 응답 본문(일부)을 화면에 표시합니다.
        """
    )
# =========================
# (continue) 더 강하게 “에러 보이기” - 디버그 패널 + Raw Response 저장 + 재시도 버튼
# 아래를 app.py 맨 아래(Expander 다음) 혹은 원하는 위치에 그대로 추가하세요.
# =========================

st.divider()
st.subheader("🧪 디버그 패널")

# 디버그 로그 저장소
if "debug_logs" not in st.session_state:
    st.session_state.debug_logs = []
if "last_weather_raw" not in st.session_state:
    st.session_state.last_weather_raw = None

def _log(event: str, payload: Any):
    st.session_state.debug_logs.append(
        {"ts": pd.Timestamp.now().isoformat(timespec="seconds"), "event": event, "payload": payload}
    )
    # 너무 길어지면 자르기
    if len(st.session_state.debug_logs) > 50:
        st.session_state.debug_logs = st.session_state.debug_logs[-50:]


# --- get_weather에 raw 저장 + 예외 표시를 더 세게 하고 싶으면 아래처럼 get_weather 내부에 2줄만 추가 ---
# 1) r = requests.get(...) 직후:
#    st.session_state.last_weather_raw = {"status": r.status_code, "text": r.text[:5000], "url": r.url}
# 2) except Exception as e: 블록 안에서:
#    if debug: st.exception(e)

# 위 “2줄 추가”를 적용하기 싫으면, 아래처럼 별도 재시도 호출로 raw를 확보해도 됩니다.

re1, re2, re3 = st.columns([1, 1, 2], gap="large")

with re1:
    retry_weather = st.button("🌦️ 날씨 재시도(즉시)", use_container_width=True)
with re2:
    clear_logs = st.button("🧹 로그 초기화", use_container_width=True)

with re3:
    st.caption("디버그 모드 ON 상태에서 재시도하면 - HTTP 코드/응답 본문을 더 확실히 잡아냅니다.")

if clear_logs:
    st.session_state.debug_logs = []
    st.session_state.last_weather_raw = None
    st.toast("디버그 로그를 초기화했습니다.")

if retry_weather:
    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        city = st.session_state.today.get("city", "Seoul")
        q = f"{city},KR" if use_city_country and "," not in city else city
        params = {"q": q, "appid": (owm_api_key or "").strip(), "units": "metric", "lang": "kr"}

        r = requests.get(url, params=params, timeout=10)
        st.session_state.last_weather_raw = {"status": r.status_code, "text": r.text[:5000], "url": r.url}
        _log("weather_retry", {"q": q, "status": r.status_code, "url": r.url})

        if r.status_code == 200:
            st.success("날씨 재시도 성공 - 아래 Raw Response 확인")
        else:
            st.error(f"날씨 재시도 실패 - HTTP {r.status_code} (아래 Raw Response 확인)")
    except Exception as e:
        _log("weather_retry_exception", str(e))
        st.exception(e)

# ---- Raw Response Viewer ----
raw = st.session_state.last_weather_raw
if raw:
    st.markdown("#### 📦 OpenWeatherMap Raw Response")
    st.code(
        {
            "status": raw.get("status"),
            "url": raw.get("url"),
            "text": raw.get("text"),
        },
        language="json",
    )

# ---- Debug logs viewer ----
if debug_mode:
    st.markdown("#### 🧾 최근 디버그 로그(최대 50개)")
    if st.session_state.debug_logs:
        st.dataframe(pd.DataFrame(st.session_state.debug_logs), use_container_width=True, hide_index=True)
    else:
        st.info("아직 로그가 없습니다.")

# ---- Quick diagnosis helper (status_code 기준으로 해석) ----
if debug_mode and raw and isinstance(raw.get("status"), int):
    status = raw["status"]
    st.markdown("#### 🔍 빠른 진단")
    if status == 401:
        st.warning(
            "HTTP 401: API Key 문제 - 키 오타/공백/비활성화(발급 직후 지연)/플랜 제한 가능성이 큽니다.\n"
            "- 키를 복붙할 때 앞뒤 공백 제거\n"
            "- OpenWeatherMap 대시보드에서 키 활성화 여부 확인"
        )
    elif status == 404:
        st.warning(
            "HTTP 404: 도시 인식 실패 가능 - `City,KR`(예: Seoul,KR) 유지 권장.\n"
            "- 특히 Sejong/Jeju 등은 표기 변형이 있을 수 있음"
        )
    elif status == 429:
        st.warning("HTTP 429: 호출 제한 초과 - 잠시 후 재시도하거나 캐시(ttl)를 늘리세요.")
    elif status >= 500:
        st.warning("HTTP 5xx: OpenWeatherMap 서버 측 문제 가능 - 잠시 후 재시도.")
    elif status != 200:
        st.info("기타 상태코드 - Raw Response의 message를 확인하세요.")
