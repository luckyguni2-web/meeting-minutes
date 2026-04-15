import os
import re
import json
import time
import tempfile
from pathlib import Path
from datetime import datetime

import streamlit as st
import google.generativeai as genai
from audio_recorder_streamlit import audio_recorder

# ── 설정 ──────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = "gen-lang-client-0887161929"

st.set_page_config(
    page_title="회의록 자동 생성",
    page_icon="🎙️",
    layout="centered"
)

st.markdown("""
<style>
    .main { max-width: 720px; margin: 0 auto; }
    .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-size: 16px;
        font-weight: 600;
        padding: 12px;
    }
    .result-box {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 24px;
        border: 1px solid #e0e0e0;
        white-space: pre-wrap;
        font-family: monospace;
        font-size: 13px;
        line-height: 1.8;
    }
</style>
""", unsafe_allow_html=True)


# ── Gemini STT ────────────────────────────────────────────────────────────────
def transcribe(audio_path: str) -> str:
    genai.configure(api_key=GEMINI_API_KEY)
    audio_file = genai.upload_file(path=audio_path, display_name=Path(audio_path).name)

    while audio_file.state.name == "PROCESSING":
        time.sleep(2)
        audio_file = genai.get_file(audio_file.name)

    if audio_file.state.name != "ACTIVE":
        raise RuntimeError(f"파일 처리 실패: {audio_file.state.name}")

    model = genai.GenerativeModel("gemini-2.0-flash")
    prompt = """
아래 오디오를 정확하게 전사해주세요.
- 발화자 구분 가능하면 [화자명/소속] 형식 표시
- 영어 발화는 한국어 번역 (원문 괄호 병기)
- 불명확한 부분은 [불명확] 표시
- 필러(어, 음, 그) 제거, 자연스럽게 정리
- 전사 결과만 출력
"""
    resp = model.generate_content([prompt, audio_file])
    genai.delete_file(audio_file.name)
    return resp.text


# ── Gemini 회의록 생성 ─────────────────────────────────────────────────────────
def generate_minutes(transcript: str, title: str, org: str) -> dict:
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-2.0-flash")
    today = datetime.today().strftime("%Y년 %m월 %d일")

    prompt = f"""
아래 회의 전사 텍스트를 분석하여 JSON 형식으로 회의록을 작성하세요.
오늘 날짜: {today} / 회의 제목(힌트): {title} / 주최 조직(힌트): {org}

모든 출력은 한국어. 영어 전문 용어는 그대로 유지.
JSON만 출력 (마크다운 코드블록, 설명 없이):

{{
  "title_ko": "한국어 회의 제목 (날짜 포함)",
  "title_en": "영문 제목",
  "date": "일시",
  "location": "장소 (언급 없으면 '-')",
  "attendees": [{{"org": "조직명", "members": ["이름/직책"]}}],
  "background": "배경 설명 (2~4문장)",
  "key_outcomes": [{{"item": "항목명", "details": "내용"}}],
  "next_steps": ["① Action1", "② Action2"],
  "sections": [
    {{"number": "1", "title": "미팅 배경 및 목적", "content": "단락"}},
    {{
      "number": "2",
      "title": "핵심 논의 사항",
      "subsections": [{{
        "number": "2-1", "title": "소주제", "content": "단락",
        "table": [{{"col1": "구분", "col2": "세부 내용"}}]
      }}]
    }},
    {{
      "number": "3",
      "title": "합의 사항 및 Action Items",
      "action_items": [{{"no": "1", "action": "내용", "owner": "담당", "note": "비고"}}]
    }},
    {{
      "number": "4",
      "title": "주요 시사점",
      "insights": [{{"no": "(1)", "title": "제목", "content": "내용"}}]
    }}
  ]
}}

--- 전사 텍스트 ---
{transcript}
"""
    resp = model.generate_content(prompt)
    raw  = re.sub(r"^```json\s*|^```\s*|\s*```$", "", resp.text.strip(), flags=re.MULTILINE).strip()
    return json.loads(raw)


# ── 회의록 텍스트 렌더링 ──────────────────────────────────────────────────────
def render_minutes(m: dict) -> str:
    out = f"{m['title_ko']}\n{m['title_en']}\n\n"
    out += f"일시   {m['date']}\n장소   {m['location']}\n"
    for a in m["attendees"]:
        out += f"참석자 ({a['org']})  {', '.join(a['members'])}\n"
    out += f"\nBackground: {m['background']}\n\n"
    out += "── Key Outcomes ────────────────────\n"
    for k in m["key_outcomes"]:
        out += f"• {k['item']}: {k['details']}\n"
    out += "\n── Immediate Next Steps ────────────\n"
    for s in m["next_steps"]:
        out += f"{s}\n"
    for sec in m["sections"]:
        out += f"\n{sec['number']}. {sec['title']}\n{'─'*40}\n"
        if "content" in sec:
            out += f"{sec['content']}\n"
        if "subsections" in sec:
            for sub in sec["subsections"]:
                out += f"\n  {sub['number']}. {sub['title']}\n"
                if sub.get("content"): out += f"  {sub['content']}\n"
                if sub.get("table"):
                    for row in sub["table"]:
                        out += f"  [{row['col1']}]  {row['col2']}\n"
        if "action_items" in sec:
            for a in sec["action_items"]:
                out += f"  {a['no']}. {a['action']}  [{a['owner']}]  {a['note']}\n"
        if "insights" in sec:
            for i in sec["insights"]:
                out += f"  {i['no']} {i['title']}: {i['content']}\n"
    return out


# ── 오디오 처리 공통 함수 ──────────────────────────────────────────────────────
def process_audio(audio_bytes: bytes, suffix: str, title: str, org: str):
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        with st.status("처리 중...", expanded=True) as status:
            st.write("🎙️ 음성 인식 중 (Gemini STT)...")
            transcript = transcribe(tmp_path)

            st.write("📋 회의록 생성 중...")
            minutes_json = generate_minutes(transcript, title, org)

            st.write("✅ 완료!")
            status.update(label="완료!", state="complete")

        st.session_state["transcript"]   = transcript
        st.session_state["minutes_json"] = minutes_json
        st.session_state["minutes_text"] = render_minutes(minutes_json)

    finally:
        os.unlink(tmp_path)


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎙️ 회의록 자동 생성")
st.caption("음성을 녹음하거나 파일을 업로드하면 회의록이 자동으로 완성됩니다")
st.divider()

col1, col2 = st.columns(2)
with col1:
    title = st.text_input("회의 제목", placeholder="예: NVIDIA x SKT 미팅")
with col2:
    org = st.text_input("조직명", placeholder="예: SKT")

st.divider()

# ── 탭: 녹음 / 파일 업로드 ────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🔴  마이크 녹음", "📁  파일 업로드"])

with tab1:
    st.markdown("**버튼을 눌러 녹음을 시작하세요**")
    audio_bytes = audio_recorder(
        text="",
        recording_color="#ff3b3b",
        neutral_color="#333333",
        icon_name="microphone",
        icon_size="3x",
        pause_threshold=3.0
    )

    if audio_bytes and len(audio_bytes) > 1000:
        if st.button("🚀 회의록 생성", key="rec_btn", type="primary"):
            process_audio(audio_bytes, ".wav", title, org)

with tab2:
    uploaded = st.file_uploader(
        "오디오 파일 선택",
        type=["mp3", "m4a", "wav", "mp4", "ogg", "flac", "webm"]
    )
    if uploaded:
        st.audio(uploaded)
        if st.button("🚀 회의록 생성", key="file_btn", type="primary"):
            suffix = Path(uploaded.name).suffix or ".mp3"
            process_audio(uploaded.read(), suffix, title, org)

# ── 결과 출력 ──────────────────────────────────────────────────────────────────
if "minutes_text" in st.session_state:
    st.divider()
    st.subheader("📄 회의록")

    minutes_text = st.session_state["minutes_text"]
    minutes_json = st.session_state["minutes_json"]

    # 다운로드 버튼
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="⬇️ 텍스트 다운로드 (.txt)",
            data=minutes_text.encode("utf-8"),
            file_name=f"회의록_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True
        )
    with col2:
        st.download_button(
            label="⬇️ JSON 다운로드",
            data=json.dumps(minutes_json, ensure_ascii=False, indent=2).encode("utf-8"),
            file_name=f"회의록_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
            mime="application/json",
            use_container_width=True
        )

    st.markdown(f'<div class="result-box">{minutes_text}</div>', unsafe_allow_html=True)

    # 전사본 보기 (접기)
    with st.expander("전사 원문 보기"):
        st.text(st.session_state["transcript"])
