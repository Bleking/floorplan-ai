# d아파트 평면도 VQA 백엔드

import base64
import logging
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from PIL import Image, ImageOps
from pydantic import BaseModel
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile

from app.inference.load_model import DEFAULT_ADAPTER, DEFAULT_BASE_MODEL, load_model


logger = logging.getLogger("uvicorn.error")  # 로그
MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 최대 이미지 크기
IMAGE_MIME_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg"}  # 이미지 파일 타입


class Prediction(BaseModel):
    request_id: str  # 요청 ID
    backend: str  # 요청을 처리할 추론 방식 (mock, llava, openai)
    model: str  # 모델명
    answer: str  # 답변
    inference_time: int | None  # 추론 시간 (ms)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")

    # # 추론 방식 정의 # #
    backend = os.getenv("INFERENCE_BACKEND", "mock").strip().lower()
    app.state.backend = backend
    app.state.lock = Lock()

    # 1. LLaVA로 추론
    if backend == "llava":
        adapter = os.getenv("MODEL_ID") or DEFAULT_ADAPTER
        revision = os.getenv("MODEL_REVISION") or "main"
        app.state.model_name = f"{adapter}@{revision}"
        app.state.client = load_model(
            base_model=os.getenv("BASE_MODEL_ID") or DEFAULT_BASE_MODEL,
            adapter_id=adapter,
            revision=revision,
        )
    
    # 2. OpenAI 모델로 추론
    elif backend == "openai":
        from openai import OpenAI

        model = os.getenv("OPENAI_MODEL", "").strip()
        if not model or not os.getenv("OPENAI_API_KEY", "").strip():
            raise RuntimeError("OpenAI를 사용하기 위해서는 OpenAI 모델과 API 키를 설정해주세요.")
        
        app.state.model_name = model
        with OpenAI(timeout=60, max_retries=0) as client:
            app.state.client = client
            yield
        return
    
    # 3. 모의 모델이면
    elif backend == "mock":
        app.state.model_name = "mock"
    
    # 4. 추론 방식이 정의되지 않으면
    else:
        raise RuntimeError("추론 방식이 정의되지 않았습니다. INFERENCE_BACKEND를 mock, llava, openai 중 하나로 설정해주세요.")
    
    yield


app = FastAPI(title="FloorPlan AI", lifespan=lifespan)

@app.get("/health")
def health(request: Request) -> dict[str, str]:
    state = request.app.state
    return {"status": "ready", "backend": state.backend, "model": state.model_name}

@app.post("/predict", response_model=Prediction)  # 주론 방식 결정
def predict(request: Request, image: UploadFile = File(), question: str = Form()):
    # 질문
    question = question.strip()
    if not question or len(question) > 500 or "<image>" in question:  # 질문 내용이 없거나, 500자를 넘으면 + 이미지 토큰만 입력된 상태면
        raise HTTPException(422, "이미지 토큰 없이 질문을 500자 내로 입력해주세요.")

    # 이미지
    data = image.file.read(MAX_IMAGE_BYTES + 1)  # 첨부된 이미지 파일
    if len(data) > MAX_IMAGE_BYTES:  # 첨부된 이미지 크기가 20MB를 초과하면
        raise HTTPException(413, "첨부된 이미지의 크기가 20MB를 넘습니다.")
    
    try:
        with Image.open(BytesIO(data)) as source:
            mime_type = IMAGE_MIME_TYPES.get(source.format)  # 이미지 파일 타입
            if mime_type is None:  # 지정된 이미지 파일 타입이 아니면
                raise HTTPException(415, "PNG나 JPEG 이미지 파일을 올려주세요.")
            decoded = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        raise HTTPException(415, "이미지 디코딩 실패") from error


    state = request.app.state
    request_id = uuid4().hex  # 요청 id
    model_name = state.model_name  # 모델명
    elapsed = None  # 추론하는데 걸린 시간
    try:
        # LLaVA 모델로 추론
        if state.backend == "llava":
            with state.lock:
                start = perf_counter()
                answer = state.client.answer(decoded, question)
                elapsed = round((perf_counter() - start) * 1000)
        
        # OpenAI 모델로 추론
        elif state.backend == "openai":
            encoded = base64.b64encode(data).decode("ascii")
            start = perf_counter()
            result = state.client.responses.create(
                model=model_name,
                store=False,
                input=[
                    {
                        "role": "user", 
                        "content": [
                            {"type": "input_text", "text": question}, 
                            {"type": "input_image", "image_url": f"data:{mime_type};base64,{encoded}"},
                        ]
                    }
                ],
            )
            elapsed = round((perf_counter() - start) * 1000)
            answer = result.output_text.strip()
            model_name = result.model or model_name
        
        #  추론 모델로 선택된 것이 없으면
        else:
            answer = "예시 응답입니다. 이미지와 질문을 받았습니다."
        
        # 출력된 답이 없으면
        if not answer:
            raise RuntimeError("출력된 답이 없습니다.")
    except Exception as error:
        logger.error("request_id=%s backend=%s error=%s", request_id, state.backend, type(error).__name__)
        raise HTTPException(502, {"message": "Inference failed.", "request_id": request_id}) from error

    logger.info("request_id=%s backend=%s inference_time=%s", request_id, state.backend, elapsed)  # 로그에서 요청 id, 추론 모델, 추론 시간 측정
    return Prediction(
        answer=answer, backend=state.backend, model=model_name, inference_time=elapsed,
        request_id=request_id,
    )
