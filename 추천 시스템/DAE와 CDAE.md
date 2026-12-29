---
title: "DAE와 CDAE"
date: 2026-12-13
---

# 추천시스템과 AE

[SLIM](SLIM.md)부터 시작해 [FISM](FISM.md) 등 추천시스템에 AE(Autoencoder)는 활발히 사용된다. 그런데 앞의 세 모델들은, 사실 제대로된 오토인코더라고 부르기엔 1층짜리 선형 오토인코더일 뿐이었다.

그래서 제대로 오토인코더의 강점을 살리기 위해 병목(Bottleneck) 구조부터 비선형 활성화 함수, 드롭아웃까지 붙여보기 시작한다.

# AutoRec

AutoRec은 유저 베이스가 있고 아이템 베이스가 있는데, 원리는 완전히 같다. 기준 벡터를 뭘로 잡을지만 차이가 난다. 기본적인 계산 방식은 다음과 같다.

```math
\hat{\mathbf{r}}_{i} = f(\mathbf{W'} \cdot g(\mathbf{W} \mathbf{r}_{i} + \mathbf{b}) + \mathbf{b}')
```

기본적으로 명시적 피드백 행렬에 적용할 수 있는 모델이며, 먼저 인코딩을 통해 저차원으로 압축 후, 활성화 함수를 통과시킨 후에 다시 원래 차원으로 복구한다. 이러한 구조를 병목 구조라고 한다. 목적 함수는 다음과 같다.

```math
\underset{\mathbf{W}, \mathbf{W}', \mathbf{b}, \mathbf{b'}}{\min} \sum_{i} (\mathbf{r}_{i} - \mathbf{r})^{2}
+ \frac{\lambda}{2}
(\Vert \mathbf{W} \Vert_{F}^{2}
+ \Vert \mathbf{W'} \Vert_{F}^{2}
+ \Vert \mathbf{b} \Vert_{F}^{2}
+ \Vert \mathbf{b'} \Vert_{F}^{2})
```

# 과적합 문제

하지만 AutoRec은 과적합 문제가 있고, 하이퍼파라미터에 민감하다. 오토인코더의 경우 과적합에 더 민감한데, 원본 행렬 자체를 외워버릴 수 있기 때문이다. 물론 AutoRec은 관련 조치를 취하고 있다. 우선 병목 구조 자체가 자가 복제를 막는 수단 중 하나이고, 저차원 레이어 이후에 비선형 활성화 함수를 배치했으며, 최적화하는 모든 변수에 강한 릿지 규제를 결었다. 다만, 그럼에도 과적합 문제에는 민감하다.

암묵적 피드백 행렬에는 더욱 민감하다. 애초에 대부분의 데이터가 0이고 나머지는 모두 1인 희소 행렬이어서 오토인코더가 과적합되기 매우 좋은 구조이다.

# DAE(Denosing Autoencoder)

DAE는 학습 방식을 건드는 것이 아닌, 데이터 자체를 건드는 방식을 선택한다. 원본 데이터를 외워버리는 것이 문제라면, 원본 데이터를 조금씩 오염시키며 학습을 진행하고 패널티는 원본 데이터를 기준으로 줘버린다. 즉, 쉽게 말해 데이터를 바꿔서 가르쳐놓고 원래 데이터를 못맞추면 벌을 주는 것이다. 이 방식은 과적합을 막는데 효과적이었다.

# CDAE(Collaborative Denosing Autoencoder)

이러한 DAE는 모든 유저가 동일한 환경에서 학습된다는 한계가 있다. 그래서 CDAE는 학습과 추론 과정에서 유저 벡터를 추가한다. 구조는 다음과 같다.

```math
\hat{\mathbf{r}}_{i} = f(\mathbf{W'} \cdot g(\mathbf{W} \tilde{\mathbf{r}}_{i} + \mathbf{v}_{u} + \mathbf{b}) + \mathbf{b}') \\

\underset{\mathbf{W}, \mathbf{W}', \mathbf{V}, \mathbf{b}, \mathbf{b'}}{\min} \sum_{i} (\mathbf{r}_{i} - \mathbf{r})^{2}
+ \frac{\lambda}{2}
(\Vert \mathbf{W} \Vert_{F}^{2}
+ \Vert \mathbf{W'} \Vert_{F}^{2}
+ \Vert \mathbf{V} \Vert_{F}^{2}
+ \Vert \mathbf{b} \Vert_{F}^{2}
+ \Vert \mathbf{b'} \Vert_{F}^{2})
```

이를 통해 유저의 잠재적인 벡터를 학습할 수 있고, 인코더와 디코더의 가중치 또한 Denosing과 유저 벡터, 규제까지 다양한 제약 상황 속에서 단순 자가 복제에서 멀어지게 만들 수 있다.

# 추천

추천은 일반적인 AE 추천시스템 모델과 똑같이 제공된다. 레이어를 모두 통과시킨 뒤, **유저가 아직 클릭하지 않은 아이템** 들을 높은 점수부터 제공한다.