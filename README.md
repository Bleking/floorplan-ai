# FloorPlan AI

아파트 평면도 이미지와 자연어 질문을 입력받아 답변을 생성하는 석사 연구 데모입니다.

## 로컬에서 화면 미리보기

프로젝트 루트에서 실행한 뒤 브라우저에서 `http://localhost:8501`을 엽니다.

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app/frontend.py
```

기본 평면도를 확인하거나 PNG·JPEG 이미지를 업로드할 수 있습니다. `입력`을 누르면 `.env`의 `API_URL`(기본값 `http://127.0.0.1:8000`)로 `/predict`를 호출하고 답변을 표시하므로, 아래 예측 API를 먼저 실행해 두어야 합니다.

## 예측 API 실행

프로젝트 루트에서 실행합니다. 기본 백엔드는 `mock`이며 모델과 API 키 없이 요청 형식을 확인할 수 있습니다.

```bash
python -m pip install -r requirements-api.txt
python -m uvicorn app.api:app --host 127.0.0.1 --port 8000
```

`http://127.0.0.1:8000/docs`에서 `POST /predict`에 평면도 파일(`image`)과 질문(`question`)을 제출할 수 있습니다. `GET /health`에서 실행 중인 백엔드를 확인합니다.

실제 추론을 연결하려면 `.env.example`을 프로젝트 루트의 `.env`로 복사하고 서버를 다시 시작합니다.

| 백엔드 | 설정 |
|---|---|
| `mock` | `INFERENCE_BACKEND=mock`. 예시 답변을 반환합니다. |
| `llava` | Linux GPU에서 `requirements-gpu.txt`도 설치하고 `INFERENCE_BACKEND=llava`로 설정합니다. 기본값은 `BASE_MODEL_ID=liuhaotian/llava-v1.6-vicuna-7b`, `MODEL_ID=Bleking/llava-v1.6-vicuna-7b`입니다. 모델은 서버 시작 시 로드되므로 Uvicorn 워커 한 개로 실행합니다. |
| `openai` | `INFERENCE_BACKEND=openai`, 이미지 입력을 지원하는 `OPENAI_MODEL`, `OPENAI_API_KEY`를 설정합니다. 요청은 OpenAI Responses API를 사용합니다. |

Streamlit 화면은 예측 API를 호출합니다. 두 서버를 각각 다른 터미널에서 실행합니다.

## 모델 구성
- 베이스 모델: [LLaVA-v1.6-Vicuna-7B](https://huggingface.co/liuhaotian/llava-v1.6-vicuna-7b)
- [연구 체크포인트](https://huggingface.co/Bleking/llava-v1.6-vicuna-7b) (LoRA r=8, alpha=16) 루트에서 LoRA 어댑터, 모델 설정, `non_lora_trainables.bin`을 받습니다.
- [원본 LLaVA 로더](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/builder.py)가 가중치를 적용하고 LoRA를 병합합니다. 이미지 전처리에는 체크포인트 `config.json`의 설정(`image_aspect_ratio: pad`)을 사용하며, 질문에는 Vicuna용 `llava_v1` 템플릿을 적용합니다.

## GPU에서 단독 추론
CUDA를 사용할 수 있는 Linux 환경에서 프로젝트 루트로 이동합니다. Python 3.10을 기준으로 작성한 초안입니다. 7B FP16 가중치는 약 14GB이며 이미지 처리, 생성, LoRA 병합에 추가 메모리가 필요하므로 VRAM 24GB 이상을 권장합니다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
cp .env.example .env
```

아래 명령에서 샘플 평면도를 사용하거나 다른 이미지 경로를 지정합니다. 기본 설정은 `.env`에서 수정할 수 있습니다.

```bash
python -m scripts.smoke_inference \
  --image examples/floorplans/APT_FP_SPA_018847495.PNG \
  --question "How many bedrooms are there?"
```

첫 실행은 HuggingFace에서 모델 파일을 내려받습니다. 스크립트는 모델 ID, 답변, 모델 준비 시간과 추론 시간을 출력합니다. 모델 준비 시간에는 캐시 확인과 필요한 다운로드가 포함됩니다.

## 파일과 검증 상태
- `app/inference/load_model.py`에서 모델 로딩과 단일 이미지 질의응답을 담당합니다.
- `scripts/smoke_inference.py`는 로컬 이미지 한 장과 질문으로 추론을 확인하는 진입점입니다.
- GPU 의존성 설치와 실제 모델 추론은 검증 예정입니다. 첫 성공 후 GPU 사양, 베이스 및 어댑터 커밋, 실행 명령, 실제 답변과 소요 시간을 기록합니다.

## 이미지 출처
[AIHub 건축 도면 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71465)
