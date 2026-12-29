---
title: "BPR"
date: 2026-12-09
---

# WMF & WALS

기존에 암묵적 피드백 이진 행렬은 명시적 피드백과 유사하게 다뤄졌다. 가중치를 이용해 행렬을 분해하고, 번갈아 최적화하는 방식을 사용했다. 하지만 암묵적 피드백이 예측하는 것을 생각해보자. 정확한 평점을 예측하는 구조가 아닌 랭킹을 통해 추천을 제공하는 구조이다.

랭킹이라면 순서 정보가 중요하다. 똑같이 점수가 높더라도, 1위로 추천할 것인지 2위로 추천할 것인지는 추천 시스템에서 중요한 차이이다. 하지만 [WMF](WMF와%20WALS.md)는 단순히 RMSE를 통해 점수를 하나씩 예측하고, 그 상태에서 점수를 비교한다. 이러한 방식이 순위 정보를 담아낼 수 있을까?

# BPR (Bayesian Personalized Ranking)

기존에 암묵적 피드백을 다루는 방식은 분명히 한계점이 존재했다. 앞서 말했듯이 제곱 오차를 줄이는 방식은 상위권의 순위를 정확히 맞추는 것과 괴리가 있다.

또한 랭킹 지표, Hit Rate와 같은 순위 지표는 계단식 함수이다. 값이 변화해도 상대적 개념이기 때문에 순위는 변하지 않을 수 있고, 따라서 기울기는 0이다. 그러다가 순위가 바뀌면 갑자기 값이 툭하고 바뀌어버린다. 즉, 미분이 불가능한 계단식 불연속 함수이다.

이를 해결하기 위해, BPR을 이해해보자.

BPR은 상대적인 정보를 학습하길 시도한다. 따라서 다음을 가정한다.

```math
i \in \mathcal{J}_{u}, \; j \in \mathcal{J} \backslash \mathcal{J}_{u} \\

\hat{r}_{ui} \gt \hat{r}_{uj}
```

즉, 사용자가 클릭한 아이템에 대한 선호도가 클릭하지 않은 아이템에 대한 선호도보다 높을 것을 가정한다. 그리고 이를 그대로 손실 함수로 이용한다.

학습 단위는 Triplet으로, (유저, 클릭한 아이템, 클릭하지 않은 아이템)으로 이루어진 튜플이다. 따라서 전체 데이터셋으로 보면, 매우 많은 양의 Triplet이 생성되며 학습한다.

시그모이드 함수를 이용해 유저가 클릭한 아이템을 클릭하지 않은 아이템보다 선호할 확률을 모델링하자.

```math
P(i \gt_{u} j) = \sigma(\hat{r}_{uij})
= \frac{1}{1 + e^{-(\hat{r}_{ui} - \hat{r}_{uj})}}
```

확률로 모델링했으므로, 우도를 사용할 수 있다. 모든 Triplet의 우도를 최대화하기 위해, NLL을 최소화하자.

```math
\underset{U, V, \mathbf{b}}{\min}
-\sum_{u \in \mathcal{U}} \sum_{i \in \mathcal{J}_{u}} \sum_{j \in \mathcal{J} \backslash \mathcal{J}_{u}} \ln \sigma(\hat{r}_{uij})
+ \frac{\lambda}{2} \left(
\sum_{u=1}^{m} \Vert \mathbf{u}_{u} \Vert_{2}^{2}
+ \sum_{v=1}^{n} \Vert \mathbf{v}_{v} \Vert_{2}^{2}
+ \sum_{i=1}^{n} \Vert \mathbf{b}_{i} \Vert_{2}^{2}
\right)
```

위에서 편향에 대한 규제가 아이템 편향밖에 없는 이유가 뭘까? 확률이 계산될 때를 생각해보면 다음과 같다.

```math
\hat{r}_{uij} = \hat{r}_{ui} - \hat{r}_{uj} \\
= (\mu + b_{u} + b_{i} + \mathbf{u}_{u} \mathbf{v}_{i}^{T})
- (\mu + b_{u} + b_{j} + \mathbf{u}_{u} \mathbf{v}_{j}^{T}) \\

= (\mathbf{u}_{u} \mathbf{v}_{i}^{T} + b_{i}) - (\mathbf{u}_{u} \mathbf{v}_{j}^{T} + b_{j})
```

동일한 유저에 대해 두 예측값을 빼주는 구조이기 때문에, 전체 편향과 유저 편향은 소거된다. 따라서 필요한 것은 각 아이템에 대한 편향에 대한 규제 뿐이다.

# 학습

BPR의 손실함수는 $-\ln \sigma(\cdot)$ 형태이기 때문에, 닫힌 해가 존재하지 않는다. 따라서 유저 행렬과 아이템 행렬을 번갈아 최적화하는 ALS가 아닌 단순 SGD를 사용한다.

[그래디언트](../../수학/미적분/그래디언트.md)는 다음과 같다.

```math
\nabla \mathbf{u}_{u} = \frac{\partial}{\partial \mathbf{u}_{u}}
-\left(\ln \sigma (\hat{r}_{uij}) +
\frac{\lambda}{2} \left(
\Vert \mathbf{u}_{u} \Vert_{2}^{2}
+ \sum_{i=1}^{n} \Vert \mathbf{b}_{i} \Vert_{2}^{2}
\right)\right) \\

= - \frac{1}{\sigma (\hat{r}_{uij})} \cdot \sigma (\hat{r}_{uij}) \cdot (1-\sigma (\hat{r}_{uij})) \cdot \frac{\partial}{\partial \mathbf{u}_{u}} ((\mathbf{u}_{u} \mathbf{v}_{i}^{T} + b_{i}) - (\mathbf{u}_{u} \mathbf{v}_{j}^{T} + b_{j})) + \lambda \mathbf{u}_{u} \\

= -\sigma (-\hat{r}_{uij}) \cdot (\mathbf{v}_{i} - \mathbf{v}_{j}) + \lambda \mathbf{u}_{u} \\[1em]

\nabla \mathbf{v}_{i} = -\sigma (-\hat{r}_{uij}) \cdot \mathbf{u}_{u} + \lambda \mathbf{v}_{i} \\[1em]

\nabla \mathbf{v}_{j} = \sigma (-\hat{r}_{uij}) \cdot \mathbf{u}_{u} + \lambda \mathbf{v}_{j} \\[1em]

\nabla \mathbf{b}_{i} = -\sigma (-\hat{r}_{uij}) + \lambda \mathbf{b}_{i} \\[1em]

\nabla \mathbf{b}_{j} = \sigma (-\hat{r}_{uij}) + \lambda \mathbf{b}_{j} \\[1em]
```

그래디언트를 직관적으로 이해해보자. 우선 시그모이드 내부에 점수가 음수로 들어가있다. 즉, 예측을 잘해 점수가 양수라면 입력값이 음수가 되어 가중치가 작아지고, 에측을 못해 점수가 음수라면 입력값이 양수가 되어 가중치가 커진다.

또한 업데이트 방식이 그래디언트를 빼주는 것이기 때문에, 선호하는 아이템은 유저 벡터를 더해주고 선호하지 않는 아이템에는 유저 벡터를 빼주게 된다. 벡터의 연산을 생각해볼 때, 이 연산 방식은 선호하는 아이템을 유저 벡터 방향으로 당기고, 비선호 아이템은 유저 벡터로부터 밀어내는 효과를 주는 것을 알 수 있다.

# 정리

결론적으로 BPR은 암묵적 피드백 행렬을 RMSE로 다루는 부자연스러움을 해결한다. 목적인 랭킹에 맞게 상대적인 점수 자체를 학습 대상으로 삼음으로써 성능을 높인다.
