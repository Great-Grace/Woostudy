---
title: "Truncated SVD"
date: 2026-12-06
---

# SVD

[특이값 분해](특이값%20분해.md)를 이용하면, 일반적인 행렬을 직교행렬과 직사각 대각행렬로 분해할 수 있다.

```math
\mathbf{W} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^{T}
```

하지만 이 과정에서 문제가 발생한다. 만약 행렬 $\mathbf{W}$가 $m \times n$ 행렬이었다면 파라미터 수는 $mn$이다. 하지만 특이값 분해를 적용하고 나면, $m^{2} + mn + n^{2}$개로 약 3배 불어나버린다. 이는 딥러닝과 같이 파라미터 수가 굉장히 큰 분야에서 큰 손해이다.

SVD를 이용하면서도 오히려 파라미터 규모를 축소시킬 수는 없을까? Truncated SVD(절단 특이값 분해)를 이용해보자.

# 특이값 분해 전개

특이값 분해를 통해 분해된 상태에서, 다시 한 번 전개를 해보자.

```math
\begin{aligned}
\mathbf{W} &= \mathbf{U} \mathbf{\Sigma} \mathbf{V}^{T} \\[1em]
\mathbf{U}_{(4 \times 4)} &=
\begin{bmatrix}
u_{11} & u_{12} & u_{13} & u_{14} \\
u_{21} & u_{22} & u_{23} & u_{24} \\
u_{31} & u_{32} & u_{33} & u_{34} \\
u_{41} & u_{42} & u_{43} & u_{44} 
\end{bmatrix}, \quad
\mathbf{\Sigma}_{(4 \times 3)} = 
\begin{bmatrix}
\sigma_{1} & 0 & 0 \\
0 & \sigma_{2} & 0 \\
0 & 0 & \sigma_{3} \\
0 & 0 & 0
\end{bmatrix}, \quad
\mathbf{V}^{T}_{(3 \times 3)} =
\begin{bmatrix}
v_{11} & v_{12} & v_{13} \\
v_{21} & v_{22} & v_{23} \\
v_{31} & v_{32} & v_{33}
\end{bmatrix} \\[1.2em]
\mathbf{W} &=
\begin{bmatrix}
u_{11} & u_{12} & u_{13} & u_{14} \\
u_{21} & u_{22} & u_{23} & u_{24} \\
u_{31} & u_{32} & u_{33} & u_{34} \\
u_{41} & u_{42} & u_{43} & u_{44} 
\end{bmatrix}
\begin{bmatrix}
\sigma_{1}v_{11} & \sigma_{1}v_{12} & \sigma_{1}v_{13} \\
\sigma_{2}v_{21} & \sigma_{2}v_{22} & \sigma_{2}v_{23} \\
\sigma_{3}v_{31} & \sigma_{3}v_{32} & \sigma_{3}v_{33} \\
0 & 0 & 0
\end{bmatrix} \\[1.2em]
&= \begin{bmatrix}
u_{11}\sigma_{1}v_{11} + u_{12}\sigma_{2}v_{21} + u_{13}\sigma_{3}v_{31} & \quad
u_{11}\sigma_{1}v_{12} + u_{12}\sigma_{2}v_{22} + u_{13}\sigma_{3}v_{32} & \quad
u_{11}\sigma_{1}v_{13} + u_{12}\sigma_{2}v_{23} + u_{13}\sigma_{3}v_{33} \\[0.4em]
u_{21}\sigma_{1}v_{11} + u_{22}\sigma_{2}v_{21} + u_{23}\sigma_{3}v_{31} & \quad
u_{21}\sigma_{1}v_{12} + u_{22}\sigma_{2}v_{22} + u_{23}\sigma_{3}v_{32} & \quad
u_{21}\sigma_{1}v_{13} + u_{22}\sigma_{2}v_{23} + u_{23}\sigma_{3}v_{33} \\[0.4em]
u_{31}\sigma_{1}v_{11} + u_{32}\sigma_{2}v_{21} + u_{33}\sigma_{3}v_{31} & \quad
u_{31}\sigma_{1}v_{12} + u_{32}\sigma_{2}v_{22} + u_{33}\sigma_{3}v_{32} & \quad
u_{31}\sigma_{1}v_{13} + u_{32}\sigma_{2}v_{23} + u_{33}\sigma_{3}v_{33} \\[0.4em]
u_{41}\sigma_{1}v_{11} + u_{42}\sigma_{2}v_{21} + u_{43}\sigma_{3}v_{31} & \quad
u_{41}\sigma_{1}v_{12} + u_{42}\sigma_{2}v_{22} + u_{43}\sigma_{3}v_{32} & \quad
u_{41}\sigma_{1}v_{13} + u_{42}\sigma_{2}v_{23} + u_{43}\sigma_{3}v_{33}
\end{bmatrix} \\[1.2em]
&= \sigma_{1} \begin{bmatrix}
u_{11}v_{11} & u_{11}v_{12} & u_{11}v_{13} \\
u_{21}v_{11} & u_{21}v_{12} & u_{21}v_{13} \\
u_{31}v_{11} & u_{31}v_{12} & u_{31}v_{13} \\
u_{41}v_{11} & u_{41}v_{12} & u_{41}v_{13}
\end{bmatrix} + 
\sigma_{2} \begin{bmatrix}
u_{12}v_{21} & u_{12}v_{22} & u_{12}v_{23} \\
u_{22}v_{21} & u_{22}v_{22} & u_{22}v_{23} \\
u_{32}v_{21} & u_{32}v_{22} & u_{32}v_{23} \\
u_{42}v_{21} & u_{42}v_{22} & u_{42}v_{23}
\end{bmatrix} + 
\sigma_{3} \begin{bmatrix}
u_{13}v_{31} & u_{13}v_{32} & u_{13}v_{33} \\
u_{23}v_{31} & u_{23}v_{32} & u_{23}v_{33} \\
u_{33}v_{31} & u_{33}v_{32} & u_{33}v_{33} \\
u_{43}v_{31} & u_{43}v_{32} & u_{43}v_{33}
\end{bmatrix} \\[1.2em]
&= \sigma_{1}
\begin{bmatrix}
u_{11} \\ u_{21} \\ u_{31} \\ u_{41}
\end{bmatrix}
\begin{bmatrix}
v_{11} & v_{12} & v_{13}
\end{bmatrix} +
\sigma_{2}
\begin{bmatrix}
u_{12} \\ u_{22} \\ u_{32} \\ u_{42}
\end{bmatrix}
\begin{bmatrix}
v_{21} & v_{22} & v_{23}
\end{bmatrix} +
\sigma_{3}
\begin{bmatrix}
u_{13} \\ u_{23} \\ u_{33} \\ u_{43}
\end{bmatrix}
\begin{bmatrix}
v_{31} & v_{32} & v_{33}
\end{bmatrix} \\[1.2em]
&= \sigma_{1} \mathbf{u}_{1} \mathbf{v}_{1}^{T} + \sigma_{2} \mathbf{u}_{2} \mathbf{v}_{2}^{T} + \sigma_{3} \mathbf{u}_{3} \mathbf{v}_{3}^{T}
\end{aligned}
```

# Truncated SVD

결국, 행렬 $\mathbf{W}$에 대해 다음의 식이 성립한다.

```math
\mathbf{W} = \sum_{i=1}^{r} \sigma_{i} \mathbf{u}_{i} \mathbf{v}_{i}^{T}
```

위에서 $r$은 0이 아닌 특이값의 개수로, $\text{rank}(\mathbf{W})$와 같다.

위의 식대로 행렬이 결국 여러 행렬의 합으로 표현된다면, 일부를 제거해도 괜찮을까? 그렇다면, 행렬의 의미를 유지하면서 파라미터 크기를 크게 줄일 수 있지 않을까?

행렬의 오차를 측정하기 위해 MSE(프로베니우스 노름 제곱 $\left\| \mathbf{W} - \mathbf{B} \right\|_F^2$과 상수배 차이로 최적해가 동일)를 사용해보자. 임의의 행렬 $\mathbf{B}$를 두고, 행렬 $\mathbf{W}$와의 오차가 최소화되려면 어떤 행렬이어야 하는지 유도한다.

```math
\begin{aligned}
&\min_{\text{rank}(\mathbf{B}) \le k} \left\| \mathbf{W} - \mathbf{B} \right\|_F^2 \\[0.8em]
&= \min_{\text{rank}(\mathbf{B}) \le k} \left\| \mathbf{U} \mathbf{\Sigma} \mathbf{V}^{T} - \mathbf{B} \right\|_F^2
\end{aligned}
```

행렬 $\mathbf{U}$, $\mathbf{V}$는 직교행렬이므로 회전 변환을 하더라도 오차에 영향을 주지 않는다. 따라서 다음과 같이 진행한다.

```math
\begin{aligned}
&\min_{\text{rank}(\mathbf{B}) \le k} \left\| \mathbf{U}^{T} \left( \mathbf{U} \mathbf{\Sigma} \mathbf{V}^{T} - \mathbf{B} \right) \mathbf{V} \right\|_F^2 \\[0.8em]
&= \min_{\text{rank}(\mathbf{B}) \le k} \left\| \mathbf{\Sigma} - \mathbf{U}^{T} \mathbf{B} \mathbf{V} \right\|_F^2
\end{aligned}
```

여기서 $\mathbf{M} = \mathbf{U}^{T} \mathbf{B} \mathbf{V}$와 같이 치환해주자. $\mathbf{U}$, $\mathbf{V}$는 가역 행렬이기 때문에 랭크(rank)를 바꾸지 않는다. 따라서 문제는 다음과 같이 바뀐다.

```math
\min_{\text{rank}(\mathbf{M}) \le k} \left\| \mathbf{\Sigma} - \mathbf{M} \right\|_F^2
```

$\mathbf{\Sigma}$는 특이값 r개를 가진 직사각 대각행렬이므로 다음과 같이 전개할 수 있다.

```math
\min_{\text{rank}(\mathbf{M}) \le k} \left( \sum_{i=1}^{r} (\sigma_{i} - m_{ii})^{2} + \sum_{i \ne j} m_{ij}^{2} \right)
```

오차가 최소이려면, 우선 행렬 $\mathbf{M}$의 비대각성분은 0이어야 한다. 따라서 $\mathbf{\Sigma}$와 같은 직사각 대각행렬임을 알 수 있다. 첫 번째 항 또한 최소가 되려면, 최대한 $\mathbf{\Sigma}$와 대각성분이 같으면 되는데, 랭크에 제한이 있으므로 k개만 같을 수 있다.

결국 오차가 최소화되기 위해서는 간단하다. k개가 허용하는 만큼, $\mathbf{\Sigma}$의 가장 큰 특이값들을 $\mathbf{M}$이 같은 위치에 가지면 된다.

```math
\begin{aligned}
\mathbf{M}^{*} &= \text{diag}(\sigma_{1}, \sigma_{2}, \sigma_{3}, \cdots, \sigma_{k}, 0, \cdots, 0) = \mathbf{\Sigma}_{k} \\[0.8em]
\mathbf{U}^{T} \mathbf{B}^{*} \mathbf{V} &= \mathbf{\Sigma}_{k} \\[0.8em]
\mathbf{B}^{*} &= \mathbf{U} \mathbf{\Sigma}_{k} \mathbf{V}^{T}
\end{aligned}
```

위의 과정을 통해, 결국 오차를 최소화하면서 저랭크 행렬로 근사시킬 때 최적해는 특이값 행렬을 $\mathbf{\Sigma}_{k}$로 축소시킨 $\mathbf{W}_{k}$임을 알 수 있다. 이를 **Truncated SVD**라 한다.

만약 $4000 \times 6000$ 크기의 행렬 $\mathbf{W}$가 있다고 해보자. Truncated SVD를 이용하면 다음과 같이 변환할 수 있다.

```math
\mathbf{W} \approx \left( \mathbf{U}_{(4000 \times k)} \mathbf{\Sigma}_{k} \right) \mathbf{V}^{T}_{(k \times 6000)} = \mathbf{B}_{(4000 \times k)} \mathbf{A}_{(k \times 6000)}
```

위처럼 변환할 시 파라미터 수는 $k(4000+6000)$이 된다. 기존 행렬의 파라미터 수가 $4000 \times 6000$ 이었으므로 매우 크게 경량화되는 셈이다.

결국 Truncated SVD는 거대한 직사각형 행렬을 분해하고 경량화하는데 중요한 역할을 한다.
