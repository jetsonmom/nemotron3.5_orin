# Jetson Orin Nano (8GB / 500GB SSD) 로컬 AI (Nemotron 3.5 Bolt) 구축 및 Q&A 정리

Jetson Orin Nano에서 llama.cpp로 Nemotron 3.5 Bolt E4B를 실행하는 과정을 정리한 문서입니다.

- 참고: [ROBOTIS OMX 소프트웨어 설정 가이드](https://docs.robotis.com/docs/systems/omx/quick_start_guide/setup_software)

## 목차

1. [한글 입력기(fcitx5) 및 폰트 복구](#1-한글-입력기fcitx5-및-폰트-복구)
2. [Jetson Orin Nano 사양 및 환경 확인](#2-jetson-orin-nano-사양-및-환경-확인)
3. [Swap 메모리 확장 (16GB)](#3-swap-메모리-확장-16gb)
4. [Nemotron 모델 선택](#4-nemotron-모델-선택)
5. [llama.cpp, 양자화, 빌드 개념 정리](#5-llamacpp-양자화-빌드-개념-정리)
6. [llama.cpp CUDA 빌드 및 Nemotron 실행](#6-llamacpp-cuda-빌드-및-nemotron-실행)
7. [로컬 AI와 OMX-AI 활용](#7-로컬-ai와-omx-ai-활용)

---

## 1. 한글 입력기(fcitx5) 및 폰트 복구

**상황:** 한글이 깨지고 입력기가 작동하지 않을 때 fcitx5를 재설치하고 재부팅합니다.

터미널(`Ctrl + Alt + T`)에서 실행:

```bash
sudo apt update && \
sudo apt install -y language-pack-ko fonts-noto-cjk && \
sudo locale-gen ko_KR.UTF-8 && \
sudo apt purge -y 'fcitx*' ibus-hangul && \
sudo apt autoremove -y && \
sudo apt install -y fcitx5 fcitx5-hangul fcitx5-config-qt im-config && \
im-config -n fcitx5 && \
{ grep -q "GTK_IM_MODULE=fcitx" /etc/environment || \
  printf "GTK_IM_MODULE=fcitx\nQT_IM_MODULE=fcitx\nXMODIFIERS=@im=fcitx\n" | sudo tee -a /etc/environment; } && \
sudo reboot
```

**재부팅 후 설정:**

1. `fcitx5-configtool` 실행
2. 오른쪽 목록에서 **Hangul**을 왼쪽(Current Input Method)으로 추가
3. `Ctrl + Space` 또는 한/영 키로 전환

---

## 2. Jetson Orin Nano 사양 및 환경 확인

### 메모리, SSD, 보드 정보 확인

| 확인 항목 | 명령어 | 참고 |
|---|---|---|
| 메모리(RAM) | `free -h` | `7.4Gi`로 표시되면 8GB 모델 |
| SSD 용량 | `df -h /` | |
| JetPack 및 보드 모델명 | `cat /etc/nv_tegra_release && head -n 1 /proc/device-tree/model` | |

### 터미널에 `(base) orin@localhost:~$`가 보이는데 가상 머신인가요?

아니요. **실제 Jetson Orin Nano 본체**입니다. `(base)`는 파이썬 가상환경(Conda)이 활성화되어 있다는 표시일 뿐입니다.

---

## 3. Swap 메모리 확장 (16GB)

**질문:** 500GB SSD가 있는데도 Swap 설정이 필요한가요?

**답변:** 네, 필요합니다.

- SSD(500GB)는 **저장 창고**, RAM(8GB)은 **작업 책상**입니다.
- Orin Nano는 CPU와 GPU가 8GB를 **공유**합니다.
- AI 모델을 불러올 때 메모리가 부족(OOM)해 강제 종료되는 것을 막으려면, SSD 일부를 비상용 보조 메모리(Swap)로 할당해야 합니다.

**오류 해결 (`fallocate failed: Text file busy`):** 기존 2GB `/swapfile`을 끈 뒤 16GB로 다시 만듭니다.

```bash
sudo swapoff /swapfile && \
sudo fallocate -l 16G /swapfile && \
sudo chmod 600 /swapfile && \
sudo mkswap /swapfile && \
sudo swapon /swapfile && \
{ grep -q "^/swapfile " /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab; } && \
free -h
```

---

## 4. Nemotron 모델 선택

**질문:** Nemotron 3.5도 Orin Nano 8GB에서 실행할 수 있나요?

| 모델 | 실행 가능 여부 | 비고 |
|---|---|---|
| Nemotron 3 Nano 4B (Q4_K_M) | 가능 | 가장 안정적, 약 2.5~3GB 사용 |
| Nemotron 3.5 Bolt E4B | 가능 | 엣지용 소형 3.5 모델 (**이 문서에서 사용**) |
| Nemotron 3.5 Decision (8B) | 조건부 가능 | 에이전트 라우팅·판단 전용 |
| Nemotron 3.5 Lightning (30B) / Super VL (120B) | **불가** | 메모리 초과, NVIDIA NIM 클라우드 API 연동 필요 |

---

## 5. llama.cpp, 양자화, 빌드 개념 정리

### llama.cpp를 쓰는 이유

거대한 AI 모델을 Orin Nano의 GPU(CUDA)에서 가볍고 빠르게 돌리기 위한 **전용 추론 엔진(실행기)** 입니다.

### 양자화 (Quantization)

- 모델 가중치의 정밀도를 낮춰(예: 16비트 → 4비트 `Q4_K_M`) 용량을 줄이고 속도를 높이는 압축 기술입니다.
- llama.cpp는 원본 모델을 양자화(GGUF 변환)하는 도구이자, 양자화된 GGUF 파일을 실행하는 엔진입니다.
- 이미 양자화되어 공개된 GGUF 모델은 명령어 한 줄로 내려받아 실행하면 됩니다. 직접 Hugging Face에 올릴 필요는 없습니다.

### 컴파일 vs 빌드 vs 설치

| 용어 | 의미 |
|---|---|
| **컴파일 (Compile)** | 소스코드(C/C++/CUDA)를 Jetson의 ARM CPU와 CUDA 8.7 GPU가 이해하는 기계어로 번역하는 과정. 특히 CUDA 커널을 만드는 30~60% 구간이 가장 오래 걸립니다. |
| **빌드 (Build)** | 컴파일을 포함해, 소스코드로 내 기기에 최적화된 실행 파일(`llama-server`)을 직접 만들어 내는 전체 과정 |
| **설치 (Install)** | 이미 만들어진 완제품 프로그램을 복사해 바로 쓸 수 있게 배치하는 과정 |

---

## 6. llama.cpp CUDA 빌드 및 Nemotron 실행

### 1단계: 빌드 도구 설치 및 CUDA 빌드 (최초 1회)

```bash
sudo apt update && sudo apt install -y build-essential cmake git libcurl4-openssl-dev && \
pip install --break-system-packages -U huggingface-hub && \
git clone https://github.com/ggml-org/llama.cpp && \
cd llama.cpp && \
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="87" && \
cmake --build build --config Release -j$(nproc)
```

### 2단계: 모델 다운로드 (최초 1회)

```bash
cd ~/llama.cpp && \
export PATH="$HOME/.local/bin:$PATH" && \
hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB --include "*Q4_K_M.gguf" --local-dir models
```

### 3단계: 서버 실행 (재부팅 후에도 같은 명령, 인터넷 불필요)

```bash
cd ~/llama.cpp && \
./build/bin/llama-server -m models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf -ngl 18 -c 4096 -np 1 --port 5000 --host 0.0.0.0
```

터미널에 `server is listening` 메시지가 뜨면 웹 브라우저에서 <http://localhost:5000> 으로 접속합니다.

### 옵션 설명

| 옵션 | 의미 |
|---|---|
| `-ngl 18` | GPU에 올릴 레이어 수. 숫자가 작을수록 GPU 메모리를 덜 쓰고, 나머지는 CPU/Swap 메모리로 넘어갑니다. |
| `-c 4096` | 컨텍스트 길이(한 번에 기억하는 토큰 수) |
| `-np 1` | 동시 처리 슬롯을 1개로 제한해 메모리 사용을 줄입니다. |
| `--port 5000` | 접속 포트 |
| `--host 0.0.0.0` | 같은 네트워크의 다른 기기에서도 접속 허용 |

### 실행 성공 확인

로그 맨 아래에 다음 두 줄이 나오면 정상입니다.

```
srv  server_run_i: model loaded
srv  server_on_li: listening on http://0.0.0.0:5000
```

- 중간에 `NvMapMemAllocInternalTagged failed: error 12`가 보여도, 아래에 `model loaded`가 나왔다면 괜찮습니다. 일부 레이어를 GPU에 다 올리지 못하고 나머지를 CPU/Swap 메모리로 넘길 때 나오는 안내 로그입니다.
- 이 로그 없이 더 매끄럽게 켜고 싶다면 `-ngl` 숫자를 더 낮춰 보세요.

### 첫 대화 해 보기

1. 브라우저에서 채팅 화면 탭으로 이동 (닫았다면 <http://localhost:5000> 입력)
2. `F5`로 새로고침
3. "안녕 오린! 너는 누구니? 한국어 할 수 있어?"처럼 한국어로 질문

### 메모리 부족으로 실행이 안 될 때

용량(메모리)이 부족해 실행이 안 되면 아래 명령으로 실행합니다.

```bash
cd ~/llama.cpp && \
./build/bin/llama-server -m models/Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf -ngl 18 -c 4096 -np 1 --port 5000 --host 0.0.0.0
```

---

## 7. 로컬 AI(On-Device AI)와 OMX-AI 활용

- **로컬 실행이란?** 외부 클라우드 서버가 아니라, 내 책상 위 Jetson Orin Nano의 GPU와 SSD만으로 AI를 직접 구동하는 방식입니다.
- **인터넷 연결:** 처음 모델 파일을 내려받을 때만 필요합니다. 다운로드가 끝나면 와이파이나 랜선이 없는 오프라인 상태에서도 작동합니다.
- **ROBOTIS OMX-AI 작업 활용:** 인터넷이 없는 연구실이나 현장에서도 다음 용도로 쓸 수 있습니다.
  - 터미널 오류 해석
  - ROS 2 / 파이썬 제어 스크립트 작성
  - 매뉴얼 텍스트를 붙여 넣고 질의응답
