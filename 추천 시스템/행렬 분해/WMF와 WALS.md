---
title: "WMF & WALS"
date: 2026-12-09
---

# 암묵적 피드백의 MF

명시적 피드백에 대한 [MF](MF.md)는 꽤나 성공적으로 평점을 예측할 수 있다. 애초에 '평점'이라는 데이터가 있기 때문에, 선호와 비선호에 대한 힌트가 확실하기 때문이다. 희소행렬이더라도 존재하는 데이터들을 활용하면 비교적 괜찮은 결과를 얻을 수 있었다.

하지만 [암묵적 피드백](../협업%20필터링/Neighborhood-based%20CF%20for%20Implicit%20Feedback.md)에 대해서는 이를 그대로 적용하기 어렵다. 이진행렬이기 때문에 유효 값만 계산한다면, 모든 값이 1이므로 변별력이 사라진다. 그렇다고 모든 값을 대상으로 계산하기에는, 결측치까지 모두 확실한 비선호(0)으로 간주하기 때문에 추천 품질이 망가질 수 있다.

이를 해결하기 위해, 0인 값에 낮은 가중치를 부여할 수 있다.

# Weighted Matrix Factorization(WMF)

아이디어는 단순하다. 기존에 존재하던 MF의 목적 함수는 다음과 같다.

```math
\min_{U, V} \sum_{i=1}^{m} \sum_{j=1}^{n}
\left(r_{ij} - \mathbf{u}_{i}^{T} \mathbf{v}_{j}\right)^{2}
+ \lambda \left(
\sum_{i} \left\Vert \mathbf{u}_{i} \right\Vert_{2}^{2}
+ \sum_{j} \left\Vert \mathbf{v}_{j} \right\Vert_{2}^{2}
\right)
```

여기서 비선호에 대한 가중치를 줄이고 선호에 대한 가중치를 높게 가져가기 위해 우선 목적 함수에 가중치를 적용한다.

```math
\min_{U, V} \sum_{i=1}^{m} \sum_{j=1}^{n}
w_{ij}\left(r_{ij} - \mathbf{u}_{i}^{T} \mathbf{v}_{j}\right)^{2}
+ \lambda \left(
\sum_{i} \left\Vert \mathbf{u}_{i} \right\Vert_{2}^{2}
+ \sum_{j} \left\Vert \mathbf{v}_{j} \right\Vert_{2}^{2}
\right)
```

가중치는 다음과 같이 설정한다.

```math
w_{ij} = \begin{cases}
1, & \text{$r_{ij}$가 관측된 경우 } (r_{ij}=1) \\[0.4em]
\alpha, & \text{$r_{ij}$가 관측되지 않은 경우 } (r_{ij}=0, \; 0 < \alpha < 1)
\end{cases}
```

# Weighted ALS (WALS)
명시적 피드백의 MF와는 다르게 행렬의 모든 원소를 계산해야하기 때문에 SGD보다 행렬 연산이 더 빠르고 정확하다.

유저 $i$의 벡터를 최적화 대상으로 상황을 축소시켜 관찰해보자. 그럼 목적 함수는 다음과 같다.

```math
L(\mathbf{u}_{i}) = \sum_{j=1}^{n}
w_{ij}\left(r_{ij} - \mathbf{v}_{j} \mathbf{u}_{i}^{T}\right)^{2}
+ \lambda \sum_{i} \left\Vert \mathbf{u}_{i} \right\Vert_{2}^{2}
```

시그마를 제거하기 위해 행렬과 벡터 곱 형태로 바꿔보자.

* $\mathbf{u}_{i}$: 유저 $i$의 행 벡터이다. $\mathbf{u}_{i} \in \mathbb{R}^{1 \times k}$
* $\mathbf{r}_{i}$: 유저 $i$의 평점 행 벡터이다. $\mathbf{r}_{i} \in \mathbb{R}^{1 \times n}$
* $\mathbf{V}$: 아이템 행렬이다. $\mathbf{V} \in \mathbb{R}^{n \times k}$, 행벡터 기준이다.
* $\mathbf{V} \mathbf{u}_{i}^{T}$: 사용자 $i$의 예측값 벡터이다. $\mathbf{V} \mathbf{u}_{i}^{T} \in \mathbb{R}^{n \times 1}$
* $\mathbf{W}_{i}$: 유저 $i$의 가중치 대각행렬이다. $\mathbf{W}_{i} \in \mathbb{R}^{n \times n}$

```math
\begin{aligned}
L(\mathbf{u}_{i}) 
&= \left(\mathbf{r}_{i}^{T} - \mathbf{V} \mathbf{u}_{i}^{T}\right)^{T} \mathbf{W}_{i} \left(\mathbf{r}_{i}^{T} - \mathbf{V} \mathbf{u}_{i}^{T}\right) + \lambda \mathbf{u}_{i} \mathbf{u}_{i}^{T} \\[0.6em]
&= \left(\mathbf{r}_{i} - \mathbf{u}_{i} \mathbf{V}^{T}\right) \mathbf{W}_{i} \left(\mathbf{r}_{i} - \mathbf{V} \mathbf{u}_{i}^{T}\right) + \lambda \mathbf{u}_{i} \mathbf{u}_{i}^{T} \\[0.6em]
&= \mathbf{r}_{i} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
- \mathbf{r}_{i} \mathbf{W}_{i} \mathbf{V} \mathbf{u}_{i}^{T} 
- \mathbf{u}_{i} \mathbf{V}^{T} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
+ \mathbf{u}_{i} \mathbf{V}_{i}^{T} \mathbf{W}_{i} \mathbf{V}_{i} \mathbf{u}_{i}^{T}
+ \lambda \mathbf{u}_{i} \mathbf{u}_{i}^{T} \\[0.6em]
&= \mathbf{r}_{i} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
- 2 \mathbf{u}_{i} \mathbf{V}^{T} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
+ \mathbf{u}_{i} \mathbf{V}_{i}^{T} \mathbf{W}_{i} \mathbf{V}_{i} \mathbf{u}_{i}^{T}
+ \lambda \mathbf{u}_{i} \mathbf{u}_{i}^{T} \\[0.6em]
&= \mathbf{r}_{i} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
- 2 \mathbf{u}_{i} \mathbf{V}^{T} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
+ \mathbf{u}_{i} \left(\mathbf{V}_{i}^{T} \mathbf{W}_{i} \mathbf{V}_{i} + \lambda \mathbf{I}\right) \mathbf{u}_{i}^{T} \\[0.8em]
\frac{\partial}{\partial \mathbf{u}_{i}^{T}} L(\mathbf{u}_{i}) 
&= 0 - 2 \mathbf{V}^{T} \mathbf{W}_{i} \mathbf{r}_{i}^{T} + 2 \left(\mathbf{V}_{i}^{T} \mathbf{W}_{i} \mathbf{V}_{i} + \lambda \mathbf{I}\right) \mathbf{u}_{i}^{T} \\[0.8em]
\frac{\partial}{\partial \mathbf{u}_{i}^{T}} L(\mathbf{u}_{i}) = 0 
&\implies \left(\mathbf{V}_{i}^{T} \mathbf{W}_{i} \mathbf{V}_{i} + \lambda \mathbf{I}\right) \mathbf{u}_{i}^{T}
= \mathbf{V}^{T} \mathbf{W}_{i} \mathbf{r}_{i}^{T} \\[0.8em]
&\implies \mathbf{u}_{i}^{T} =
\left(\mathbf{V}_{i}^{T} \mathbf{W}_{i} \mathbf{V}_{i} + \lambda \mathbf{I}\right)^{-1}
\mathbf{V}^{T} \mathbf{W}_{i} \mathbf{r}_{i}^{T}
\end{aligned}
```

완전히 같은 논리로 아이템 벡터에 대한 손실함수를 구할 수 있다. 다만 일반적인 OLS의 [정규방정식](../../머신러닝/선형%20회귀/정규방정식.md)과는 다르게, 벡터마다 가중치 행렬이 다르게 곱해지기 때문에 한 번에 행렬곱으로 해결할 순 없다. 따라서 모든 유저, 그리고 모든 아이템에 대해 병렬 처리가 필요하다.

# 연산량과 계산 트릭

기존의 정규방정식은 거대한 행렬에 대해서는 일반적으로 적용하지 못했다. 정규방정식 자체에 역행렬이 포함되어 이 자체가 큰 병목이기 때문이다. 하지만 WALS에서 구하는 역행렬은 $(k \times k)$ 행렬의 역행렬이기 때문에 충분히 가능하다.

오히려 병목이 되는 것은 $\mathbf{V}^{T} \mathbf{W}_{i} \mathbf{V}$이다. 모든 유저마다 $n$개의 전체 아이템을 다 곱하는 것은, 인당 $O(nk^{2})$의 연산량이 필요하므로, 모든 유저에 대해서는 $O(mnk^{2})$의 연산량이 걸리기 때문이다.

따라서 WALS에서는 이를 파훼하기 위해 트릭을 사용한다. 미관측 데이터에 대해서는 모든 가중치가 $\alpha$로 동일하다는 점을 이용해, 행렬을 다음과 같이 쪼갠다.

```math
\mathbf{W}_{i} = \alpha \mathbf{I} + \left(\mathbf{W}_{i} - \alpha \mathbf{I}\right)
```

위와 같이 쪼개면 행렬곱이 다음과 같이 바뀐다.

```math
\begin{aligned}
\mathbf{V}^{T} \mathbf{W}_{i} \mathbf{V} 
&= \mathbf{V}^{T} \left(\alpha \mathbf{I} + \left(\mathbf{W}_{i} - \alpha \mathbf{I}\right)\right) \mathbf{V} \\[0.6em]
&= \mathbf{V}^{T} \left(\alpha \mathbf{I} \mathbf{V} + \left(\mathbf{W}_{i} - \alpha \mathbf{I}\right) \mathbf{V}\right) \\[0.6em]
&= \alpha \mathbf{V}^{T} \mathbf{V} + \mathbf{V}^{T}\left(\mathbf{W}_{i} - \alpha \mathbf{I}\right) \mathbf{V} \\[0.6em]
&= \alpha \mathbf{V}^{T} \mathbf{V} + \mathbf{V}_{\mathcal{J}_{i}}^{T} (1 - \alpha) \mathbf{V}_{\mathcal{J}_{i}}
\end{aligned}
```

$\mathbf{W}_{i} - \alpha \mathbf{I}$를 관찰해보면, 미관측 데이터에 대해서는 가중치가 0으로 사라지고, 관측된 데이터(기존 가중치가 1이었던)는 가중치가 $1-\alpha$로 바뀌기 때문에, 행렬곱의 범위를 관측된 아이템으로 크게 줄여버릴 수 있다.

즉, 위의 트릭을 이용하면 모든 유저에 대해 $\alpha \mathbf{V}^{T} \mathbf{V}$가 공통으로 들어가기 때문에, 이를 미리 계산해둘 수 있다. 따라서 연산량 병목이 해결된다.