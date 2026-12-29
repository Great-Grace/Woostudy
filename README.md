# Woostudy

수학·머신러닝·딥러닝·추천 시스템·네트워크를 공부하며 직접 유도하고 정리한 노트입니다.

웹 블로그: <https://great-grace.github.io/Woostudy/>

## 목차

### 수학

| 분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 미적분 | [그래디언트](수학/미적분/그래디언트.md) | 국소적 선형 근사와 전미분으로 그래디언트를 유도하고, 가장 가파른 방향임을 보임 |
| | [야코비안 행렬](수학/미적분/야코비안%20행렬.md) | $\mathbb{R}^n \to \mathbb{R}^m$ 함수의 도함수, $\Delta \mathbf{y} \approx \boldsymbol{J} \Delta \mathbf{x}$ |
| | [헤시안 행렬](수학/미적분/헤시안%20행렬.md) | 그래디언트의 야코비안, 방향 이계도함수 $\mathbf{v}^T \boldsymbol{H} \mathbf{v}$ 와 볼록성 |
| | [테일러 전개](수학/미적분/테일러%20전개.md) | 한 점의 미분계수를 맞춰 다항함수로 근사하는 원리와 일반식 |
| | [젠슨 부등식](수학/미적분/젠슨%20부등식.md) | 볼록함수의 접선 부등식으로 $f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$ 증명 |
| 선형대수 | [고윳값 분해](수학/선형대수/고윳값%20분해.md) | 특성방정식, $\mathbf{A} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^{-1}$, 대칭행렬의 직교 대각화와 계산 이점 |
| | [특이값 분해](수학/선형대수/특이값%20분해.md) | $\mathbf{W}^T\mathbf{W}$, $\mathbf{W}\mathbf{W}^T$ 의 고윳값 분해로 $\mathbf{W} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ 유도 |
| | [Truncated SVD](수학/선형대수/Truncated%20SVD.md) | $\mathbf{W} = \sum \sigma_i \mathbf{u}_i \mathbf{v}_i^T$ 전개, 오차 최소 저랭크 근사 $\mathbf{U}\boldsymbol{\Sigma}_k\mathbf{V}^T$ 유도, 파라미터 $k(m+n)$ 로 경량화 |
| 최적화 | [고윳값 분해와 헤시안 행렬](수학/최적화/고윳값%20분해와%20헤시안%20행렬.md) | 이차형식 $\sum \lambda_i c_i^2$ 로 교차항 제거, 고윳값 부호로 정부호성·안장점 판별 |
| | [뉴턴-랩슨법](수학/최적화/뉴턴-랩슨법.md) | 접선으로 근을 찾는 반복법, $\boldsymbol{\theta} - \boldsymbol{H}^{-1}\nabla J$ 업데이트와 한계 |
| | [서브그래디언트](수학/최적화/서브그래디언트.md) | 미분 불가능한 볼록함수의 기울기를 집합으로 정의, $0 \in \partial f$ 면 전역 최솟값, 수렴 스텝 크기 유도 |
| | [라그랑주 승수법](수학/라그랑주%20승수법.md) | 등식 제약 하에서 목적함수와 제약함수의 그래디언트가 평행함을 이용한 최적화 |
| 통계 | [엔트로피](수학/통계/엔트로피.md) | 음의 로그로 정의한 정보량, 정보량의 기댓값 $H(P)$ 와 혼란도(Perplexity) |
| | [KL Divergence](수학/통계/KL%20Divergence.md) | 정보량 차이의 기댓값으로 $D_{\text{KL}}(P \parallel Q)$ 유도, $\ln t \le t-1$ 로 비음수성 증명, 비대칭성 |
| | [크로스 엔트로피](수학/통계/크로스%20엔트로피.md) | $D_{\text{KL}} = H(P, Q) - H(P)$ 분해로 손실함수 도출, 최솟값이 $H(P)$ 인 이유 |
| | [나이브 베이즈](수학/통계/나이브%20베이즈.md) | 베이즈 정리 기반 생성 분류기와 피처 조건부 독립 가정 |
| | [자유도에 대한 정리](수학/통계/자유도에%20대한%20정리.md) | 표본분산에서 $n-1$ 로 나누는 이유를 대수적·기하학적(공간) 관점에서 유도 |
| | [EM 알고리즘](수학/통계/EM%20알고리즘.md) | GMM에서 젠슨 부등식으로 ELBO 유도, E-Step(사후 확률)과 M-Step(파라미터 갱신) |
| | [VAE (미완)](수학/통계/VAE(미완).md) | EM과 AE의 한계에서 출발한 변분 오토인코더의 생성 가정과 ELBO 분해 |
| | [VAE 최적화 (미완)](수학/통계/VAE%20최적화(미완).md) | 가우시안 가정 하의 ELBO 재구성 항·KL 항 최적화 정리 |

### 머신러닝

| 분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 선형 회귀 | [선형 회귀](머신러닝/선형%20회귀/선형%20회귀.md) | 가설 함수, 편향 흡수, MSE 비용함수, 경사하강법 업데이트 식 |
| | [왜 제곱오차를 쓰는가](머신러닝/선형%20회귀/왜%20제곱오차를%20쓰는가.md) | 정규분포 오차의 최대우도 추정, 헤시안 $\mathbf{X}^T\mathbf{X}$ 로 볼록성 증명 |
| | [정규방정식](머신러닝/선형%20회귀/정규방정식.md) | $\boldsymbol{\theta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ 유도와 한계 |
| | [라쏘 회귀의 희소성](머신러닝/선형%20회귀/라쏘%20회귀의%20희소성.md) | L1 규제의 서브미분 최적 조건으로 $\lvert\mathbf{X}_j^T(\mathbf{y} - \mathbf{X}\mathbf{w}^*)\rvert \le \lambda$ 인 피처 가중치가 0이 됨을 보임 |
| 분류 | [왜 크로스 엔트로피를 쓰는가](머신러닝/분류/왜%20크로스%20엔트로피를%20쓰는가.md) | 소프트맥스 분류의 음의 로그 우도가 곧 크로스 엔트로피, 도함수 $q_i - y_i$ |

### 딥러닝

| 분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 역전파 | [벡터 야코비안 곱(VJP)](딥러닝/역전파/벡터%20야코비안%20곱(VJP).md) | $\mathbf{y} = \mathbf{X}\mathbf{W}$ 의 역전파를 야코비안으로 계산해 $\mathbf{X}^T \frac{\partial L}{\partial \mathbf{y}}$ 도출, 복잡도 비교 |
| 어텐션·트랜스포머 | [어텐션](딥러닝/어텐션/어텐션.md) | Seq2Seq의 한계, 내적·Softmax·가중합으로 만드는 미분 가능한 소프트 룩업 |
| | [멀티 헤드 어텐션](딥러닝/멀티%20헤드%20어텐션.md) | 단일 확률 분포의 한계와 여러 헤드로 분할·병합하는 MHA의 메모리·연산량 분석 |
| | [FFN](딥러닝/FFN.md) | 트랜스포머 FFN의 역할, 어텐션의 한계 보완과 Inverted Bottleneck 구조 |
| | [SwiGLU](딥러닝/SwiGLU.md) | ReLU의 한계, Swish와 게이팅(GLU)을 결합한 활성화 구조와 파라미터 설계 |
| 정규화·아키텍처 | [Residual Connection](딥러닝/Residual%20Connection.md) | 깊은 망의 성능 저하 문제, 항등 사상 학습과 잔차 연결의 그래디언트 흐름 |
| | [BatchNorm](딥러닝/BatchNorm.md) | 피처별 표준화와 학습 가능한 $\gamma, \beta$ 재정렬, CNN에서의 채널 단위 정규화 |
| | [BatchNorm 역전파](딥러닝/BatchNorm%20역전파.md) | 배치 평균·분산의 $x_{ij}$ 의존성을 포함한 BatchNorm 역전파 수식 직접 유도 |
| | [BatchNorm 추론](딥러닝/BatchNorm%20추론.md) | 추론 시 소규모 배치·비결정성 문제, EMA 통계량 누적과 Conv-BN Fusion |
| 파인튜닝 | [LoRA](딥러닝/파인튜닝/LoRA.md) | 동결한 $\mathbf{W}$ 옆에 저랭크 어댑터 $\mathbf{B}\mathbf{A}$ 를 학습, $\mathbf{B} = \mathbf{0}$ 초기화와 $\frac{\alpha}{r}$ 스케일링 이유 |

### 추천 시스템

| 분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 협업 필터링 | [Collaborative Filtering](추천%20시스템/협업%20필터링/Collaborative%20Filtering.md) | 평점 행렬 기반 협업 필터링의 아이디어, 이웃 기반·모델 기반 분류, 희소성·콜드 스타트·MNAR 한계 |
| | [이웃 기반 협업 필터링](추천%20시스템/협업%20필터링/이웃%20기반%20협업%20필터링.md) | 평균 중심 정규화와 코사인 유사도, 교집합 크기 패널티, 사용자 기반·아이템 기반 예측 |
| | [Neighborhood-based CF for Implicit Feedback](추천%20시스템/협업%20필터링/Neighborhood-based%20CF%20for%20Implicit%20Feedback.md) | 이진 행렬에서 자카드·이진 코사인 유사도, 역 사용자 빈도(IUF), Top-N 추천 |
| 행렬 분해 | [MF](추천%20시스템/행렬%20분해/MF.md) | 평점 행렬을 $\mathbf{U}\mathbf{V}^T$ 로 저랭크 근사, 편향 확장 $\mu + b_i + b_j + \mathbf{u}_i^T\mathbf{v}_j$, SGD와 ALS |
| | [WMF & WALS](추천%20시스템/행렬%20분해/WMF와%20WALS.md) | 미관측 값에 낮은 가중치를 주는 암묵적 피드백용 MF, 유저별 닫힌 해 WALS와 연산량 트릭 |
| | [BPR](추천%20시스템/행렬%20분해/BPR.md) | (유저, 클릭, 미클릭) Triplet의 선호 확률 $\sigma(\hat{r}_{ui} - \hat{r}_{uj})$ 를 최대우도로 학습하는 랭킹 손실 |
| 선형·오토인코더 | [SLIM](추천%20시스템/SLIM.md) | 아이템 유사도 행렬을 L1+L2 규제와 대각 0 제약으로 직접 학습하는 희소 선형 모델 |
| | [FISM](추천%20시스템/FISM.md) | SLIM의 아이템 유사도 행렬을 저랭크 $\mathbf{P}\mathbf{Q}^T$ 로 분해해 전이성·희소성을 개선 |
| | [EASE](추천%20시스템/EASE.md) | SLIM에서 L1·양수 제약을 제거해 라그랑주 승수로 닫힌 해 $\mathbf{W}_{ij} = -\hat{\mathbf{P}}_{ij}/\hat{\mathbf{P}}_{jj}$ 유도 |
| | [DAE와 CDAE](추천%20시스템/DAE와%20CDAE.md) | AutoRec의 과적합 한계, 입력 노이즈를 주는 DAE와 유저 노드를 추가한 CDAE |
| | [MultVAE (보완 필요)](추천%20시스템/MultVAE(보완%20필요).md) | 다항 분포 우도와 VAE를 결합해 협업 필터링에 적용한 생성형 추천 모델 |
| 임베딩·신경망 | [Prod2Vec](추천%20시스템/Prod2Vec.md) | Word2Vec(Skip-gram)의 맥락 철학을 아이템 시퀀스 임베딩으로 확장 |
| | [NCF](추천%20시스템/NCF.md) | 선형 내적의 한계를 보완하기 위해 GMF와 MLP를 결합한 신경망 협업 필터링 |
| 평가 | [추천 시스템의 평가 지표](추천%20시스템/평가/추천%20시스템의%20평가%20지표.md) | Recall@K·Precision@K, 순위를 반영하는 MRR·MAP·NDCG, 명시적 피드백의 Graded NDCG |

### 네트워크

| 분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 기초 | [네트워크의 기본 구조](네트워크/네트워크의%20기본%20구조.md) | 노드·간선·메시지, 호스트(서버·클라이언트), 네트워크 장비와 통신 매체 |
| | [범위에 따른 네트워크 분류](네트워크/범위에%20따른%20네트워크%20분류.md) | 지리적·관리 범위에 따른 LAN·CAN·MAN·WAN 구분 |
| | [메시지 교환 방식](네트워크/메시지%20교환%20방식.md) | 회선 교환과 패킷 교환의 차이, 패킷(헤더·페이로드·트레일러) 구성 |
| | [트래픽과 네트워크 성능 지표](네트워크/트래픽과%20네트워크%20성능%20지표.md) | 트래픽, 처리율(Throughput), 대역폭(Bandwidth), 패킷 손실 |
| 계층·프로토콜 | [프로토콜](네트워크/프로토콜.md) | 노드 간 통신 규칙인 프로토콜과 제어 정보를 담는 헤더 |
| | [네트워크 참조 모델](네트워크/네트워크%20참조%20모델.md) | OSI 7계층과 TCP/IP 4계층 모델의 역할 및 추상화 이점 |
| | [캡슐화](네트워크/캡슐화.md) | 송신 시 계층별 헤더를 붙이는 캡슐화, 수신 시 역캡슐화와 계층별 PDU 단위 |
| | [이더넷 프레임](네트워크/이더넷%20프레임.md) | IEEE 802.3 이더넷 표준과 프레임의 헤더·페이로드·트레일러 구조 |
| L2·장비 | [허브](네트워크/허브.md) | 주소 개념이 없는 물리 계층 장비의 한계, 반이중 통신·콜리전 도메인·CSMA/CD |
| | [스위치](네트워크/스위치.md) | MAC 주소 학습·포워딩·필터링을 통한 전이중 통신과 충돌 도메인 분리 |
| | [VLAN](네트워크/VLAN.md) | 단일 스위치의 논리적 LAN 분리, 포트 기반 VLAN·트렁킹과 802.1Q 태그 프레임 |

## 노트 간 흐름

### 수학 · 머신러닝 · 딥러닝 · 추천 시스템

```mermaid
flowchart LR
    subgraph 수학
        G[그래디언트] --> J[야코비안 행렬] --> H[헤시안 행렬]
        T[테일러 전개] --> H
        EVD[고윳값 분해] --> SVD[특이값 분해] --> TSVD[Truncated SVD]
        EVD --> EH[고윳값 분해와 헤시안]
        H --> EH
        T --> NR[뉴턴-랩슨법]
        H --> NR
        G --> SUB[서브그래디언트]
        G --> LAG[라그랑주 승수법]
        ENT[엔트로피] --> KL[KL Divergence] --> CE[크로스 엔트로피]
        JEN[젠슨 부등식] --> EM[EM 알고리즘] --> VAE[VAE]
        KL --> VAE
    end

    subgraph 머신러닝
        LR[선형 회귀] --> SQ[왜 제곱오차를 쓰는가] --> NE[정규방정식]
        LR --> LASSO[라쏘 회귀의 희소성]
        WCE[왜 크로스 엔트로피를 쓰는가]
    end

    subgraph 딥러닝
        VJP[VJP] --> ATT[어텐션] --> MHA[멀티 헤드 어텐션] --> FFN[FFN] --> SWI[SwiGLU]
        RES[Residual Connection]
        BN[BatchNorm] --> BNB[BatchNorm 역전파]
        BN --> BNI[BatchNorm 추론]
        LORA[LoRA]
    end

    subgraph 추천 시스템
        CF[Collaborative Filtering] --> NCF_CF[이웃 기반 CF] --> ICF[Implicit CF]
        MF[MF] --> WMF[WMF & WALS] --> BPR[BPR]
        SLIM[SLIM] --> FISM[FISM]
        SLIM --> EASE[EASE]
        SLIM --> DAE[DAE & CDAE] --> MVAE[MultVAE]
        P2V[Prod2Vec] --> NCF[NCF]
        MF --> NCF
        METRIC[평가 지표]
    end

    G --> LR
    H --> SQ
    NE --> NR
    SUB --> LASSO
    CE --> WCE
    SQ --> WCE
    J --> VJP
    J --> RES
    TSVD --> LORA
    NCF_CF --> MF
    TSVD --> MF
    NE --> MF
    ICF --> WMF
    NCF_CF --> SLIM
    LASSO --> SLIM
    LAG --> EASE
    VAE --> MVAE
    BPR --> METRIC
```

### 네트워크

```mermaid
flowchart LR
    STR[네트워크의 기본 구조] --> MSG[메시지 교환 방식] --> TRF[트래픽과 성능 지표]
    STR --> SCOPE[범위에 따른 분류]
    MSG --> PROTO[프로토콜] --> MODEL[네트워크 참조 모델] --> CAP[캡슐화] --> ETH[이더넷 프레임]
    ETH --> HUB[허브] --> SW[스위치] --> VLAN[VLAN]
```

## 작성 규칙

GitHub에서 수식이 깨지지 않도록 지키는 규칙입니다.

- 블록 수식은 `$$` 대신 ```` ```math ```` 코드 블록에 쓰고, 블록 안에 빈 줄을 두지 않는다.
- 여러 줄 수식은 `aligned` 같은 환경 안에서만 `\\` 로 줄을 바꾼다.
- 인라인 수식에 `\\` 나 `&` 가 필요하면(행렬 등) ``$`...`$`` 문법을 쓴다.
- `)` 로 끝나는 인라인 수식을 괄호로 감싸지 않는다. `($O(n)$)` 처럼 쓰면 렌더링되지 않는다.
- 한 문단에 인라인 수식이 여럿이면 아래첨자를 `_{t}` 대신 `_t` 로 쓴다. `}_{` 가 기울임 표시로 먹힐 수 있다.
- `\text{}` 안에 `$` 를 넣지 않고, `\bold`·`\space` 대신 `\mathbf`·`\ ` 를 쓴다.
- 굵은 글씨는 괄호 앞에서 닫는다. `**용어(English)**라고` 는 깨지므로 `**용어**(English)라고` 로 쓴다.

## 블로그

노트는 Quarto로 빌드해 GitHub Pages(<https://great-grace.github.io/Woostudy/>)에 올린다. `main`에 push하면 `.github/workflows/publish.yml`이 자동으로 배포한다.

- 새 노트 맨 위에 front matter를 넣는다. 카테고리는 폴더의 `_metadata.yml`에서 자동으로 붙는다. 새 폴더를 만들면 `_metadata.yml`도 함께 만든다.

  ```yaml
  ---
  title: "노트 이름"
  date: 2026-12-07
  ---
  ```

- ```` ```math ```` 블록과 ``$`...`$`` 수식은 `_filters/gfm-math.lua`가 사이트용으로 변환하므로 위 작성 규칙을 그대로 따르면 된다.
- 로컬 미리보기: `quarto preview`
