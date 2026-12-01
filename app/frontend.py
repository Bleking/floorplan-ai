# 아파트 평면도 VQA 서비스 스트림릿 화면

import os
from pathlib import Path

import requests
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageOps, UnidentifiedImageError

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = ROOT / "examples" / "floorplans" / "APT_FP_SPA_018847495.PNG"  # 평면도 샘플 이미지
load_dotenv(ROOT / ".env")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")  # FastAPI 주소
REQUEST_TIMEOUT = 300  # 추론 대기 시간 (초)

def preview_image(source):  # 이미지 디스플레이 함수
    with Image.open(source) as image:
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((1400, 1400))
        return preview


def ask_model(name, data, question):  # FastAPI /predict 호출
    response = requests.post(
        f"{API_URL}/predict",
        files={"image": (name, data)},
        data={"question": question},
        timeout=REQUEST_TIMEOUT,
    )
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        if isinstance(detail, dict):
            detail = f"{detail.get('message')} (request_id: {detail.get('request_id')})"
        raise RuntimeError(f"{response.status_code}: {detail or response.text[:200]}")
    return response.json()


st.set_page_config(page_title="FloorPlan AI", layout="wide")
st.markdown(
    """
    <style>
    .block-container { max-width: 1120px; padding-top: 3rem; padding-bottom: 3rem; }
    [data-testid="stHorizontalBlock"] { gap: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("FloorPlan AI")
st.write("아파트 평면도를 올리고 공간 구성이나 배치에 대해 질문해 보세요.")

plan_column, question_column = st.columns([1.35, 1])  # 평면도 이미지 입력, 질문 입력

# 평면도 이미지 입력
with plan_column:
    with st.container(border=True):
        st.subheader("평면도")
        upload = st.file_uploader(
            "평면도 이미지 업로드", type=["png", "jpg", "jpeg"], label_visibility="collapsed"
        )
        source = upload if upload is not None else SAMPLE_IMAGE  # 업로드한 사진이 없으면 샘플 이미지 사용
        image_ready = False
        try:
            if upload is not None or SAMPLE_IMAGE.is_file():
                st.image(  # 샘플 평면도 이미지
                    preview_image(source),
                    caption=upload.name if upload is not None else "샘플 평면도 · AIHub 건축 도면 데이터",
                    use_column_width=True,
                )
                image_ready = True  # 이미지 입력됨
            else:
                st.info("PNG 또는 JPEG 평면도를 올려 주세요.")
        except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
            st.error("이미지를 열 수 없어요. 다른 PNG 또는 JPEG 파일을 올려 주세요.")

# 질문 입력
with question_column:
    with st.container(border=True):
        st.subheader("질문")
        with st.form("floorplan_question"):
            question = st.text_area(
                "평면도에 대한 질문을 입력하세요.", value="How many bedrooms are there?",
                max_chars=500,
            )
            submitted = st.form_submit_button("입력", type="primary", use_container_width=True)

    with st.container(border=True):
        st.subheader("답변")
        if submitted and not image_ready:  # 평면도 이미지 미입력
            st.error("먼저 평면도 이미지를 올려 주세요.")
        elif submitted and not question.strip():  # 질문 미입력
            st.error("질문을 입력해 주세요.")
        elif submitted:  # 평면도 이미지, 질문 모두 입력
            name = upload.name if upload is not None else SAMPLE_IMAGE.name
            data = upload.getvalue() if upload is not None else SAMPLE_IMAGE.read_bytes()
            try:
                with st.spinner("평면도를 분석하고 있어요..."):
                    result = ask_model(name, data, question.strip())
            except requests.ConnectionError:
                st.error(f"API 서버({API_URL})에 연결할 수 없어요. uvicorn이 실행 중인지 확인해 주세요.")
            except requests.Timeout:
                st.error(f"{REQUEST_TIMEOUT}초 안에 응답이 오지 않았어요.")
            except (requests.RequestException, RuntimeError) as error:
                st.error(f"추론에 실패했어요. {error}")
            else:
                st.write(result["answer"])
                elapsed = result.get("inference_time")
                st.caption(
                    f"{result['backend']} · {result['model']}"
                    + (f" · {elapsed / 1000:.2f}초" if elapsed is not None else "")
                )
        else:
            st.caption("질문을 입력하고 입력 버튼을 눌러 주세요.")

    st.caption(f"API: {API_URL}")
