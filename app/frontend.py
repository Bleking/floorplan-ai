# 아파트 평면도 VQA 서비스 스트림릿 화면

from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

SAMPLE_IMAGE = Path(__file__).resolve().parents[1] / "examples" / "floorplans" / "APT_FP_SPA_018847495.PNG"  # 평면도 샘플 이미지

def preview_image(source):  # 이미지 디스플레이 함수
    with Image.open(source) as image:
        preview = ImageOps.exif_transpose(image).convert("RGB")
        preview.thumbnail((1400, 1400))
        return preview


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
            # 예시 응답 #
            st.caption("예시 응답")
            st.write("모델 연결 후 이곳에 평면도에 대한 답변이 표시됩니다.")
            ###########
        else:
            st.caption("질문을 입력하고 Analyze를 눌러 주세요.")

    st.caption("화면 미리보기 · 모델 연결 전")
