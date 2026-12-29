---
title: "NCF"
date: 2026-12-14
---

# 내적의 단순함?

[Prod2Vec](Prod2Vec.md), [MF](행렬%20분해/MF.md)와 같은 임베딩 모델은 원 핫 벡터를 가지고 더 풍부한 의미를 학습가능하도록 하며 잠재공간위에 올리도록 해주지만, 단순히 내적을 통해 선형적으로 계산되기 때문에 비선형적인 상호작용을 포착하기 어렵다는 한계가 지적되었다.

따라서, 단순하게 내적연산으로 끝내는 것이 아닌 신경망, FFNN을 통과시키는 것이 연구되었다.

# MLP-based MF

기존 MF의 방식은 이렇다. 모델과 아이템을 각각 차원 축소를 통해 저차원 행렬로 임베딩시킨다. 그 후 다음의 목적 함수를 최적화한다.

```math
\underset{\mathbf{U}, \mathbf{V}}{\min}
\frac{1}{2} \sum_{(u, i) \in \mathcal{S}}(r_{ui} - \mathbf{u}_{u} \mathbf{v}_{i}^{T})^{2} \\

\mathcal{S}: \text{Observed user-item pairs in} \mathbf{R}
```

예측값이 단순히 내적으로만 계산된다는 것이 지적되었고, 이 내적 연산을 더 복잡한 비선형 연산으로 대체하는 과정이 있었다.

MLP-based MF는 이 과정에 FFNN을 도입한다. 우선 학습 시 아이템 룩업 벡터와 유저 룩업 벡터를 Concatination한다. 그 후 통째로 FFNN 블록을 통과시킨다. $k$차원의 벡터가 나오면, 이를 노드 1개짜리 FC 레이어에 통과시켜 예측값을 얻어낸다. 마지막 연산은 사실상 피쳐마다 가중치가 존재하는 내적이라고 생각할 수 있다.

```math
\begin{bmatrix} \mathbf{u}_{u} & \mathbf{v}_{i} \end{bmatrix}

\rightarrow \text{FFNN} \rightarrow \text{FC w/o bias} \rightarrow \hat{r}_{ui}
```

하지만 이렇게 비선형 모델을 통해서만 관계를 학습하면, 단순한 내적 연산이 주는 직관적인 관계성을 놓칠 수 있다. 따라서 내적 연산을 조금 더 일반화한 모델을 붙인다.

# GMF (Generalized Matrix Factorization)

GMF의 아이디어는 단순하다. 내적 연산을 할 때, 피처마다 중요도 또한 학습되어야 한다. 따라서 다음과 같다.

```math
\hat{r}_{ui} = \sum_{j=1}^{k} w_{ij} \mathbf{u}_{uj} \mathbf{v}_{ij}^{T}
```

가중치가 1로 이루어진 벡터라면 단순 내적과 같다.

가중치를 반영한 내적을 계산하기 위해, 다음과 같이 진행한다.

```math
\hat{r}_{ui} = \sigma(\mathbf{h}^{T}(\mathbf{u}_{u} \odot \mathbf{v}_{i}))
```

마지막에 시그모이드 함수를 통해 0과 1사이의 값을 뽑아낸다. 즉, 아이템을 클릭할 확률을 계산한다.

# NCF (Neural Collaborative Filtering)

NCF 모델은 위의 두 가지 모델을 융합한다. MLP-based MF를 통해 복잡한 비선형 관계를 학습하되, GMF를 이용해 기본적인 내적을 통한 관계도 이용한다.

구조는 다음과 같다.

```math
\begin{cases}
\text{MF user, item vector} \rightarrow \text{GMF Layer} \rightarrow (\mathbf{h} \odot \mathbf{u}_{u} \odot \mathbf{v}_{i}) \\

\text{MLP user, item vector} \rightarrow \text{Concat} \rightarrow \text{MLP Layer} \rightarrow \text{Latent Vector} \in \mathbb{R}^{(k \times 1)}
\end{cases} \\

\rightarrow \text{Concat(NeuMF Layer)} \rightarrow \text{FFN} \rightarrow \hat{r}
```

# 학습 방식

암묵적 피드백 행렬에서 고민거리는 0이라는 값을 어떻게 다룰까이다. 단순히 관측되지 않은걸 dislike라고 놓고 학습해도 되는 것인지에 대한 문제이다. NCF는 이를 활용하지 않는 방향을 선택한다. 1인 값들만 사용하고, 분류 문제처럼 다룬다. 시그모이드 함수를 통해 확률값을 뽑아내고, 이를 클릭할 확률로 다룬다.

그런데 그렇다고 1인 데이터들만 활용할 수는 없다. 이럴 경우 모델에 편향이 생길 수 있다. 관측되지 않은 데이터를 샘플링해서 다루고, 이항 분류 문제로 다룬다. 목적함수는 BCE(Binary [Cross Entropy](../수학/통계/크로스%20엔트로피.md))를 사용하며, 식은 다음과 같다.

```math
L(y, \hat{y}) = -[y \log{\hat{y}} + (1-y) \log{(1-\hat{y})}] \\

= -y \log{\hat{y}} - (1-y) \log{(1-\hat{y})}
```

이를 모든 데이터에 대해 계산할텐데, 정답인 y는 어차피 0 혹은 1임을 알 수 있다. 즉, 항상 두 항 중에서 하나는 소거된다. 따라서 다음과 같이 식을 쓸 수 있다.

```math
L = -\sum_{(u, i) \in \mathcal{Y}^{+}} \log{\hat{y}_{ui}}
-\sum_{(u, i) \in \mathcal{Y}^{-}} (1-\log{\hat{y}_{ui}})
```

다만 0인 데이터를 샘플링할 때, 전부 가져오게 되면 희소 행렬 특성상 Negative 데이터가 과하게 많아지게 된다. 따라서 다음과 같은 방법을 사용한다.

학습 시 Positive 데이터셋은 고정시킨다. Negative 데이터셋은 Positive 데이터셋의 3~6배를 샘플링한다. 그리고 Negative 데이터셋은 에포크마다 다시 뽑는다.

위 방법을 사용하면 Negative까지 적절히 학습하면서도 과적합을 피할 수 있다.