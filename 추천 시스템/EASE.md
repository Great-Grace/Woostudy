---
title: "EASE"
date: 2026-12-12
---

# SLIM, FISM의 한계

[SLIM](SLIM.md)과 [FISM](FISM.md)은 학습을 통해 높은 정확도를 보여주긴 했지만, 문제는 학습 속도가 상당히 오래걸린다. 특히 SLIM의 경우, L1 규제와 가중치 양수 제약까지 가지고 있어 최적화를 하는데 시간이 꽤 소모된다. 이 시간을 줄일 수 없을까?

# EASE

$\text{EASE}^{R}$(Embarrassingly Shallow Autoencoders)는 SLIM의 복잡한 제약을 걷어낸다.

우선, 희소성을 위해 존재하던 L1 규제를 제거한다. 그리고, 가중치 양수 조건도 제거한다. 그럼 이제 SLIM은 다음과 같이 단순화된다.

```math
\underset{\mathbf{W}}{\min} \Vert \mathbf{R} - \mathbf{R} \mathbf{W} \Vert_{F}^{2} + \alpha \Vert \mathbf{W} \Vert_{F}^{2} \\
\text{s.t.} \space \text{diag}(\mathbf{W}) = 0
```

그러면, 문제가 대각 원소 제약을 가진 릿지 회귀 문제로 굉장히 단순화 된다. 따라서 라그랑지안 함수를 작성해보자. 각 대각원소가 모두 0이어야하므로, 제약 조건이 여러 개인 셈이다. 따라서 [라그랑주 승수](../수학/라그랑주%20승수법.md)는 벡터가 된다.

```math
\mathcal{L} (\mathbf{W}, \mathbf{\lambda}) = \Vert \mathbf{R} - \mathbf{R} \mathbf{W} \Vert_{F}^{2} + \alpha \Vert \mathbf{W} \Vert_{F}^{2} + 2 \mathbf{\lambda}^{T} \cdot \text{diag}(\mathbf{W}) \\[1em]

\partial \mathcal{L} = \begin{bmatrix}
-2\mathbf{R}^{T} (\mathbf{R} - \mathbf{R} \mathbf{W}) + 2\alpha \mathbf{W} + 2\text {diag}(\mathbf{\lambda}) \\

2\text{diag}(\mathbf{W})
\end{bmatrix} \\[1em]

-2\mathbf{R}^{T} (\mathbf{R} - \mathbf{R} \mathbf{W}) + 2\alpha \mathbf{W} + 2\text{diag}(\mathbf{\lambda}) = 0 \\
-2\mathbf{R}^{T} \mathbf{R} + 2\mathbf{R}^{T} \mathbf{R} \mathbf{W} + 2 \alpha \mathbf{W} + 2\text{diag} (\mathbf{\lambda}) = 0 \\

(\mathbf{R}^{T} \mathbf{R} + \alpha \mathbf{I}) \mathbf{W} = \mathbf{R}^{T} \mathbf{R} - \text{diag}(\mathbf{\lambda}) \\[1em]

\therefore \mathbf{W} = (\mathbf{R}^{T} \mathbf{R} + \alpha \mathbf{I})^{-1} (\mathbf{R}^{T} \mathbf{R} - \text{diag}(\mathbf{\lambda})) \\
\text{diag}(\mathbf{W}) = 0
```

이제 식을 간단하게 하기 위해 치환을 해보자.

```math
\hat{\mathbf{P}} = (\mathbf{R}^{T} \mathbf{R} + \alpha \mathbf{I})^{-1} \\

\rightarrow
\mathbf{W} = \hat{\mathbf{P}} (\hat{\mathbf{P}}^{-1} - \alpha \mathbf{I} - \text{diag}{\mathbf{\lambda}}) \\

= \mathbf{I} - \hat{\mathbf{P}}(\alpha \mathbf{I} + \text{diag}(\mathbf{\lambda})) \\

= \mathbf{I} - \hat{\mathbf{P}} \cdot \text{diag}(\alpha + \mathbf{\lambda})
```

$\mathbf{W}$의 대각원소가 0인 것이 제약 조건이므로, 이를 통해 우변의 대각원소 방정식을 세울 수 있다.

```math
0 = 1 - \hat{\mathbf{P}}_{jj} (\alpha + \mathbf{\lambda}_{j}) \\[0.6em]

(\alpha + \mathbf{\lambda}_{j}) = \frac{1}{\hat{\mathbf{P}}_{jj}}
```

위의 식을 $\hat{\mathbf{P}} \cdot \text{diag}(\alpha + \mathbf{\lambda})$에 다시 대입해주면, 비대각 성분을 다음과 같이 구할 수 있다.

```math
\mathbf{W}_{ij} = -\frac{\hat{\mathbf{P}}_{ij}}{\hat{\mathbf{P}}_{jj}}
```

위의 과정을 통해, 결국 제약을 만족하는 최적해 $\mathbf{W}$의 모든 원소를 표현하는데 성공했다. $\hat{\mathbf{P}}$는 원본 행렬과 하이퍼파라미터로 이루어진 행렬이기 때문에, 경사하강법 없이 닫힌 해를 곧바로 계산할 수 있다. 간단하게 정리해보자.

SLIM에서 가중치의 양수 제약과 [라쏘](../머신러닝/선형%20회귀/라쏘%20회귀의%20희소성.md) 규제를 제거한 EASE의 최적해는 다음과 같다.

```math
\mathbf{W}_{ij} = \begin{cases}
0 \; (i = j) \\
-\frac{\hat{\mathbf{P}}_{ij}}{\hat{\mathbf{P}}_{jj}} \; (i \ne j)
\end{cases}
```

EASE는 최적 해가 명확하기 때문에 빠르고 정확하게 계산이 가능하다는 큰 장점이 있다. 동시에 비대칭 행렬이기 때문에, 추천 시스템의 비대칭성을 반영한 것으로 볼 수 있다.

다만, 기본적으로 item-item 행렬의 역행렬을 계산해야하기 때문에 램에 올리는 것이 크게 부담이 될 수 있다.