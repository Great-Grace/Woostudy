---
title: "Neighborhood-based CF for Implicit Feedback"
date: 2026-12-08
---

# 암묵적 피드백(Implicit Feedback)

피드백에는 크게 두 가지가 존재한다. 사용자가 명시적으로 평점을 매기는 피드백(Explicit Feedback), 그리고 사용자가 암묵적으로 남기는 피드백이 있다. 후자는 클릭, 방문 등의 지표를 활용하고 Do or Not 구조이기 때문에 Binary Matrix이다.

암묵적 피드백은 여러모로 다루기가 어렵다. 0이라는 값이 불호의 신호인지, 아이템 자체를 몰랐을 경우도 배제하기 어렵기 때문이다.

# 이웃 기반 CF

가장 단순한 접근으로 결측치를 모두 부정(0)으로 채우고 CF를 적용하는 방법이 있다.

먼저 유사도를 계산할 방법을 살펴보자. 세 가지를 생각해볼 수 있다.

## 자카드 계수(Jaccard)

이진 행렬이므로, 사실상 각 벡터는 집합과 같다. 따라서 자카드 계수를 활용할 수 있다.

```math
sim_{jaccard}(u, v) = \frac{|\mathcal{J}_{u} \cap \mathcal{J}_{v}|}{|\mathcal{J}_{u} \cup \mathcal{J}_{v}|}
```

## 이진 코사인 유사도(Binary Cosine Similarity)

이진 행렬은 코사인을 계산할 때 더 간단하게 할 수 있다.

```math
c(i) = n(i) \\

sim_{cosine}(u, v) = \frac{|\mathcal{J}_{u} \cap \mathcal{J}_{v}|}{\sqrt{c(u)} \sqrt{c(v)}}
```

내적의 결과가 어차피 $1+1+ \cdots +1$ 이기 때문에 집합의 크기를 이용하면 쉽게 계산이 가능하다.

## 역 사용자 빈도(Inverse User Frequency)

이진 행렬이기 때문에 크기는 전적으로 유저가 클릭한(반응한) 양으로 결정된다. 따라서 단순히 많이 반응하는 헤비 유저와 인기 아이템의 값이 커질 수 밖에 없으므로, 이에 대한 패널티가 필요하다.

```math
sim_{IUF}(u, v) = \frac{\sum_{j \in \mathcal{J}_{u} \cap \mathcal{J}_{v}} \frac{1}{\log{1 + c(j)}}}
{\sqrt{c(u)} \sqrt{c(v)}}
```

분자의 패널티를 통해, 두 유저가 동시에 반응한 아이템에 대해서 인기 아이템이라면 오히려 가중치를 줄이고 인기가 적은 아이템에 대해서는 더 높은 가중치를 부여한다. 인기 아이템이 아닌데도 두 유저가 동시에 클릭했다면, 이는 유사도에 대한 높은 힌트이기 때문이다.

# 추천

위의 방식으로 유사도를 계산해 이웃을 선택할 수 있다. 그렇다면 이제 무엇을 예측해야할까? 명시적 피드백은 평점을 예측할 수 있었지만, 암묵적 피드백의 경우 이러한 예측이 부자연스럽다. 따라서 암묵적 피드백은 값을 예측해서 상위 아이템을 추천해주는 Top-N Recommendation, Ranking을 한다.

```math
\hat{r}_{ij} = \sum_{k \in \mathcal{N}_{i} \cap \mathcal{U}_{j}} sim(i, k) \; (\text{User-based})
```