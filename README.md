# Woostudy

머신러닝·딥러닝을 공부하며 직접 유도하고 정리한 노트입니다.

노트는 `대분류/소분류/노트.md` 구조로 둡니다.

## 목차

### 수학

| 소분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 미적분 | [그래디언트](수학/미적분/그래디언트.md) | 국소적 선형 근사와 전미분으로 그래디언트를 유도하고, 가장 가파른 방향임을 보임 |
| | [야코비안 행렬](수학/미적분/야코비안%20행렬.md) | $\mathbb{R}^n \to \mathbb{R}^m$ 함수의 도함수, $\Delta \mathbf{y} \approx \boldsymbol{J} \Delta \mathbf{x}$ |
| | [헤시안 행렬](수학/미적분/헤시안%20행렬.md) | 그래디언트의 야코비안, 방향 이계도함수 $\mathbf{v}^T \boldsymbol{H} \mathbf{v}$ 와 볼록성 |
| | [테일러 전개](수학/미적분/테일러%20전개.md) | 한 점의 미분계수를 맞춰 다항함수로 근사하는 원리와 일반식 |
| 선형대수 | [고윳값 분해](수학/선형대수/고윳값%20분해.md) | 특성방정식, $\mathbf{A} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^{-1}$, 대칭행렬의 직교 대각화와 계산 이점 |
| | [특이값 분해](수학/선형대수/특이값%20분해.md) | $\mathbf{W}^T\mathbf{W}$, $\mathbf{W}\mathbf{W}^T$ 의 고윳값 분해로 $\mathbf{W} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^T$ 유도 |
| | [Truncated SVD](수학/선형대수/Truncated%20SVD.md) | $\mathbf{W} = \sum \sigma_i \mathbf{u}_i \mathbf{v}_i^T$ 전개, 오차 최소 저랭크 근사 $\mathbf{U}\boldsymbol{\Sigma}_k\mathbf{V}^T$ 유도, 파라미터 $k(m+n)$ 로 경량화 |
| 최적화 | [고윳값 분해와 헤시안 행렬](수학/최적화/고윳값%20분해와%20헤시안%20행렬.md) | 이차형식 $\sum \lambda_i c_i^2$ 로 교차항 제거, 고윳값 부호로 정부호성·안장점 판별 |
| | [뉴턴-랩슨법](수학/최적화/뉴턴-랩슨법.md) | 접선으로 근을 찾는 반복법, $\boldsymbol{\theta} - \boldsymbol{H}^{-1}\nabla J$ 업데이트와 한계 |
| 통계 | [엔트로피](수학/통계/엔트로피.md) | 음의 로그로 정의한 정보량, 정보량의 기댓값 $H(P)$ 와 혼란도(Perplexity) |
| | [KL Divergence](수학/통계/KL%20Divergence.md) | 정보량 차이의 기댓값으로 $D_{\text{KL}}(P \parallel Q)$ 유도, $\ln t \le t-1$ 로 비음수성 증명, 비대칭성 |
| | [크로스 엔트로피](수학/통계/크로스%20엔트로피.md) | $D_{\text{KL}} = H(P, Q) - H(P)$ 분해로 손실함수 도출, 최솟값이 $H(P)$ 인 이유 |

### 머신러닝

| 소분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 선형 회귀 | [선형 회귀](머신러닝/선형%20회귀/선형%20회귀.md) | 가설 함수, 편향 흡수, MSE 비용함수, 경사하강법 업데이트 식 |
| | [왜 제곱오차를 쓰는가](머신러닝/선형%20회귀/왜%20제곱오차를%20쓰는가.md) | 정규분포 오차의 최대우도 추정, 헤시안 $\mathbf{X}^T\mathbf{X}$ 로 볼록성 증명 |
| | [왜 크로스 엔트로피를 쓰는가](머신러닝/선형%20회귀/왜%20크로스%20엔트로피를%20쓰는가.md) | 소프트맥스 분류의 음의 로그 우도가 곧 크로스 엔트로피, 도함수 $q_i - y_i$ |
| | [정규방정식](머신러닝/선형%20회귀/정규방정식.md) | $\boldsymbol{\theta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ 유도와 한계 |

### 딥러닝

| 소분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 역전파 | [벡터 야코비안 곱(VJP)](딥러닝/벡터%20야코비안%20곱(VJP).md) | $\mathbf{y} = \mathbf{X}\mathbf{W}$ 의 역전파를 야코비안으로 계산해 $\mathbf{X}^T \frac{\partial L}{\partial \mathbf{y}}$ 도출, 복잡도 비교 |
| 어텐션 | [어텐션](딥러닝/어텐션.md) | Seq2Seq의 한계, 내적·Softmax·가중합으로 만드는 미분 가능한 소프트 룩업 |
| 파인튜닝 | [LoRA](딥러닝/LoRA.md) | 동결한 $\mathbf{W}$ 옆에 저랭크 어댑터 $\mathbf{B}\mathbf{A}$ 를 학습, $\mathbf{B} = \mathbf{0}$ 초기화와 $\frac{\alpha}{r}$ 스케일링 이유 |

### 추천 시스템

| 소분류 | 노트 | 핵심 내용 |
| --- | --- | --- |
| 협업 필터링 | [Collaborative Filtering](추천%20시스템/Collaborative%20Filtering.md) | 평점 행렬 기반 협업 필터링의 아이디어, 이웃 기반과 모델 기반 분류, 희소성·콜드 스타트·인기 편향(MNAR) 한계 |
| | [이웃 기반 협업 필터링](추천%20시스템/이웃%20기반%20협업%20필터링.md) | 평균 중심 정규화와 코사인 유사도, 교집합 크기 패널티, 사용자 기반·아이템 기반 가중평균 예측과 아이템 기반의 강점 |

## 노트 간 흐름

```mermaid
flowchart LR
    subgraph 미적분
        G[그래디언트] --> J[야코비안 행렬]
        J --> H[헤시안 행렬]
        T[테일러 전개] --> H
    end
    subgraph 선형대수
        EVD[고윳값 분해] --> SVD[특이값 분해]
        SVD --> TSVD[Truncated SVD]
    end
    subgraph 통계
        ENT[엔트로피] --> KL[KL Divergence]
        KL --> CE[크로스 엔트로피]
    end
    subgraph 최적화
        EH[고윳값 분해와 헤시안 행렬]
        NR[뉴턴-랩슨법]
    end
    subgraph 선형 회귀
        LR[선형 회귀] --> SQ[왜 제곱오차를 쓰는가]
        SQ --> NE[정규방정식]
        SQ --> WCE[왜 크로스 엔트로피를 쓰는가]
    end
    subgraph 딥러닝
        VJP[벡터 야코비안 곱] --> ATT[어텐션]
        LORA[LoRA]
    end
    subgraph 추천 시스템
        CF[Collaborative Filtering] --> NCF[이웃 기반 협업 필터링]
    end
    CE --> WCE
    TSVD --> LORA
    G --> LR
    H --> SQ
    J --> VJP
    EVD --> EH
    H --> EH
    T --> NR
    H --> NR
    NE --> NR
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
