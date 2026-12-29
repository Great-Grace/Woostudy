---
title: "BatchNorm 추론" 
date: 2026-12-26
---

# BatchNorm in Eval

[BatchNorm](BatchNorm.md) 레이어를 학습시킬 때는, 배치 단위로 평균과 분산을 계산해서 정규화한 뒤, 가중치를 통해 재정렬하는 과정을 거친다. 그런데, 추론 과정에서도 같은 방식을 써도 괜찮을까?

만약 학습 방식과 동일하게 추론 과정에서도 BatchNorm을 사용하면, 두 가지 문제가 발생할 수 있다. 소규모 배치와 비결정성의 문제이다.

먼저, 학습 시에는 배치 사이즈를 맞추는 작업이 진행된다. 따라서 매번 배치 크기가 바뀌는 일이 크게 발생하지 않는다. 그런데, 추론 시에는 입력 데이터가 딱 한 가지인 경우가 비일비재하다. 즉, 배치 사이즈가 일정하지 않고 매우 작은 경우가 많다. 따라서, 이대로 BatchNorm 레이어를 통과시키게 되면 배치 내의 평균과 분산을 계산하고 표준화하는 과정에서 문제가 생길 수 있다. 만약 배치 사이즈가 1이라면, 스스로를 표준화하기 때문에 결과는 반드시 $\beta$가 되어버린다. 평균을 빼는 연산이 데이터가 1개이기 때문에 반드시 0으로 계산되기 때문이다. 데이터가 1개가 아니더라도 배치 사이즈가 작다면 노이즈에 취약해지는 등의 문제가 생긴다.

또한 비결정성의 문제도 발생하는데, 학습과 같이 배치 단위로 평균과 분산을 계산해 표준화를 해준다면, 입력 데이터가 어떤 배치에 포함되었는지에 따라 결과가 바뀌어버리는 일이 발생한다.

두 가지 문제는 결국 배치 단위로 평균과 분산을 계산해서 표준화하는데서 생기는 문제이므로, 추론에서 BatchNorm은 평균과 분산을 계산하지 않는다. 그렇다고 표준화를 하지 않을 수도 없으니, 학습 때 이를 미리 계산해두고 추론 때는 모든 미니 배치에 동일한 값을 적용한다.

# 평균과 분산 누적

그런데 그렇다고 해서 학습이 모두 끝나고 나서 모든 데이터를 대상으로 피쳐마다 평균과 분산을 또 계산하기는 비효율적이다. 데이터셋이 매우 크다면, 이 자체가 부담이 될 수 있다. 따라서, 학습이 끝나면 전체 데이터셋에 대한 평균과 분산이 계산되도록 구성하는 것이 효율적이다.

하지만 학습은 미니배치 단위로 진행되므로, 학습 과정에서 각 미니배치들의 평균과 분산을 가지고 전체 데이터셋의 평균과 분산을 근사시킬 방법이 필요하다. 이 방법으로 지수이동평균(EMA)이 사용된다.

# EMA (Exponential Moving Average)

지수이동평균의 개념은 간단하다. 여러 데이터를 거치면서, 과거 누적 데이터에 최근 데이터를 적절히 섞어가는 기법이다. 수식은 매우 간단하다.

```math
\mu_{t} \leftarrow (1-m)\mu_{t-1} + m \mu_{t}
```

$\mu_{t-1}$은 직전 배치까지 누적된 평균이고, 우변의 $\mu_{t}$는 현재 미니 배치에서 계산된 평균이다. $m$의 값은 보통 0.1, 0.01과 같이 매우 작은 값으로 설정되어 직전까지의 누적 평균을 대부분 포함시키되, 현재 미니 배치의 평균값을 조금씩 섞는 방식이다. 분산도 같은 방식으로 계산한다.

위와 같이 EMA를 사용하면 학습 종료와 동시에 추론에 사용할 평균과 분산값을 얻을 수 있다.

# Conv-BN Fusion (BatchNorm Folding)

그런데 미리 피쳐마다 평균과 분산을 계산해둔다면, BatchNorm에서 평균과 분산은 더 이상 레이어를 거칠 때마다 계산해야하는 변수가 아니다. 오히려, **상수**가 된다. 다음과 같다.

```math
\hat{y}_{ij} = \gamma_{i} \frac{x_{ij} - \mu_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} + \beta_{i} \\[1em]

= \frac{\gamma_{i} x_{ij}}{\sqrt{\sigma_{i}^{2} + \epsilon}}

- \frac{\gamma_{i} \mu_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}}

+ \beta_{i} \\[1em]

= \left(\frac{\gamma_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \right) x_{ij}

+ \left( \beta_{i} - \frac{\gamma_{i} \mu_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \right)
```

즉, 위와 같이 정리하면 추론 시에는 한 번의 선형 변환으로 바라볼 수 있게 된다.

이게 효율성 측면에서 중요한 이유는 앞의 레이어와의 연계에 있다. 직전의 층이 Conv 레이어와 같이 아핀 변환, 선형 변환으로 표현이 가능한 경우 한 번의 선형 변환으로써 깔끔하게 계산이 가능하기 때문이다. 즉, 표면적으로 볼 때 BatchNorm 레이어를 두지 않고도 이를 한 번에 계산에 녹여낼 수 있게 된다.

```math
\mathbf{z} = \mathbf{W} \mathbf{x} + \mathbf{b}\\

\text{BatchNorm}:

\left(\frac{\gamma_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \right) (\mathbf{W} \mathbf{x} + \mathbf{b})

+ \left( \beta_{i} - \frac{\gamma_{i} \mu_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \right) \\[1em]

= \left(\frac{\gamma_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \mathbf{W} \right) \mathbf{x}

+ \left(\frac{\gamma_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \mathbf{b} \right)

+ \left( \beta_{i} - \frac{\gamma_{i} \mu_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \right) \\[1em]

= \left(\frac{\gamma_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} \mathbf{W} \right) \mathbf{x}

+ \left(\frac{\gamma_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}} (\mathbf{b} - \mu_{i})

+ \beta_{i} \right) \\[1em]
```

스칼라와 행렬이 섞여있으므로 차원을 맞춰주면 다음과 같은 아핀 변환으로 깔끔하게 정리된다.

```math
\mathbf{s} = \frac{\boldsymbol{\gamma}}{\sqrt{\boldsymbol{\sigma}^{2} + \epsilon}}, \quad \mathbf{S} = \operatorname{diag}(\mathbf{s}) \\[0.8em]
\mathbf{y} = \mathbf{S}(\mathbf{W}\mathbf{x} + \mathbf{b} - \boldsymbol{\mu}) + \boldsymbol{\beta}
= (\mathbf{S}\mathbf{W})\mathbf{x} + \left(\mathbf{S}(\mathbf{b} - \boldsymbol{\mu}) + \boldsymbol{\beta}\right)

```

단, 당연히 이는 아핀 변환 레이어 직후에 BatchNorm 레이어가 배치될 경우에만 가능하며, 비선형 활성화 함수가 포함되어 아핀 변환으로 나타낼 수 없는 경우 불가능하다.