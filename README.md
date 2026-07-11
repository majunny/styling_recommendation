# styling_recommendation

모바일 환경에서 의류 추천을 수행하는 GNN 및 ResNet 기반 안드로이드 어플리케이션 프로젝트입니다.

[![Hugging Face Badge](https://img.shields.io/badge/%F0%9F%A4%97-Hugging%20Face-orange?style=for-the-badge)](https://huggingface.co/majun2442/styling_recommendation_model)

---

## 🚀 시작하기 전에 (대용량 파일 배치 안내)

이 프로젝트는 대용량 AI 모델 가중치 및 이미지 데이터셋을 포함하고 있어, GitHub 저장소 용량 제한으로 인해 해당 파일들이 제외되어 있습니다. 
애플리케이션을 정상적으로 빌드하고 실행하기 위해서는 아래 안내에 따라 대용량 파일들을 다운로드하여 수동으로 배치해야 합니다.

### 1. AI 모델 및 데이터 다운로드
[Hugging Face Repository](https://huggingface.co/majun2442/styling_recommendation_model)에 접속하여 아래 파일들과 이미지 데이터셋을 다운로드합니다.

* **가중치 및 데이터 파일**:
  * `my_fashion_resnet_3.0.pt`
  * `my_fashion_resnet_3.0.pth`
  * `gnn_sage_bipartite_with_cnn.pt`
  * `gnn_data.json`
* **의류 이미지 데이터셋**:
  * `images/` 폴더 내의 JPG 이미지들

---

### 2. 파일 배치 경로

다운로드한 파일들을 프로젝트 내의 다음 경로에 맞춰 저장해 주세요.

#### 📂 안드로이드 Asset 폴더 (`app/src/main/assets/`)
앱 리소스로 직접 사용되는 핵심 모델 및 이미지들이 위치하는 곳입니다.
* `app/src/main/assets/my_fashion_resnet_3.0.pt`
* `app/src/main/assets/my_fashion_resnet_3.0.pth`
* `app/src/main/assets/gnn_sage_bipartite_with_cnn.pt`
* `app/src/main/assets/gnn_data.json`
* `app/src/main/assets/images/` (의류 이미지 파일들이 담긴 폴더)

#### 📂 파이썬 추천 모듈 폴더 (`app/clothapp/` & `app/last_cloth/`)
모델 변환 및 로컬 테스트용 파이썬 환경의 경로입니다.
* `app/clothapp/models/my_fashion_resnet_3.0.pth`
* `app/clothapp/models/gnn_sage_bipartite_with_cnn.pt`
* `app/clothapp/images/` (테스트용 이미지 데이터셋)
* `app/last_cloth/models/my_fashion_resnet_3.0.pth`
* `app/last_cloth/models/gnn_sage_bipartite_with_cnn.pt`
* `app/last_cloth/images/` (테스트용 이미지 데이터셋)

---

## 🛠️ 개발 환경 및 실행
* **IDE**: Android Studio Koala 이상 권장
* **SDK**: Min SDK 24 / Target SDK 34
* **Language**: Kotlin 1.9+, Python 3.8+
* **AI Frameworks**: PyTorch Mobile (Android), PyTorch (Python)

### 빌드 방법
1. 대용량 파일들을 위의 경로에 맞게 모두 배치합니다.
2. Android Studio에서 프로젝트를 오픈합니다.
3. Gradle Sync가 완료된 후, 기기 혹은 에뮬레이터를 연결하여 `Run`을 실행합니다.
