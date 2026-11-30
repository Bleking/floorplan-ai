# FloorPlan AI

아파트 평면도 이미지와 자연어 질문을 입력받아 답변을 생성하는 석사 연구 데모입니다.

## 로컬에서 화면 미리보기

프로젝트 루트에서 실행한 뒤 브라우저에서 `http://localhost:8501`을 엽니다.

```bash
python -m pip install -r requirements-ui.txt
python -m streamlit run app/frontend.py
```

기본 평면도를 확인하거나 PNG·JPEG 이미지를 업로드할 수 있습니다. `Analyze`를 누르면 예시 응답이 표시됩니다.

## 모델 구성
- 베이스 모델: [LLaVA-v1.6-34B](https://huggingface.co/liuhaotian/llava-v1.6-34b)
- [연구 체크포인트](https://huggingface.co/Bleking/llava-v1.6-34b) 루트에서 LoRA 어댑터, 모델 설정, `non_lora_trainables.bin`을 받습니다.
- [원본 LLaVA 로더](https://github.com/haotian-liu/LLaVA/blob/c121f0432da27facab705978f83c4ada465e46fd/llava/model/builder.py)가 가중치를 적용하고 LoRA를 병합합니다. 이미지 전처리에는 체크포인트의 `anyres` 설정을 사용하며, 질문에는 LLaVA 34B 예제의 `chatml_direct` 템플릿을 적용합니다.

## GPU에서 단독 추론
CUDA를 사용할 수 있고 34B FP16 모델을 올릴 메모리가 있는 Linux 환경에서 프로젝트 루트로 이동합니다. Python 3.10을 기준으로 작성한 초안입니다. FP16 가중치만 약 68GB이며 이미지 처리, 생성, LoRA 병합에도 메모리가 필요합니다.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-gpu.txt
cp .env.example .env
```

시연에 사용할 평면도 한 장을 `examples/floorplans/demo.png`에 넣거나, 아래 명령에서 실제 이미지 경로를 지정합니다. 기본 설정은 `.env`에서 수정할 수 있습니다.

```bash
python -m scripts.smoke_inference \
  --image examples/floorplans/demo.png \
  --question "How many bedrooms are there?"
```

첫 실행은 HuggingFace에서 모델 파일을 내려받습니다. 스크립트는 모델 ID, 답변, 모델 준비 시간과 추론 시간을 출력합니다. 모델 준비 시간에는 캐시 확인과 필요한 다운로드가 포함됩니다.

## 파일과 검증 상태
- `app/inference/llava.py`에서 모델 로딩과 단일 이미지 질의응답을 담당합니다.
- `scripts/smoke_inference.py`는 로컬 이미지 한 장과 질문으로 추론을 확인하는 진입점입니다.
- GPU 의존성 설치와 실제 모델 추론은 검증 예정입니다. 첫 성공 후 GPU 사양, 베이스 및 어댑터 커밋, 실행 명령, 실제 답변과 소요 시간을 기록합니다.

## 이미지 출처
[AIHub 건축 도면 데이터](https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=71465)
