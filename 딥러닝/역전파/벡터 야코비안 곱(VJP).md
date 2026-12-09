---
title: "벡터 야코비안 곱(VJP)"
date: 2026-11-29
---

# 벡터 야코비안 곱(Vector-Jacobian Product)

딥러닝의 레이어는 행렬로 구성되어 있고, 사실 행렬곱의 연속이다. 행렬은 벡터로 쭉 펴면 결국 $\mathbb{R}^{n} \to \mathbb{R}^{m}$ 로 바라볼 수 있는데, 따라서 도함수는 [야코비안 행렬](../../수학/미적분/야코비안%20행렬.md)로 구할 수 있다.

다음과 같은 레이어가 있다고 생각해보자.

```math
\mathbf{X}(\text{input}) \to \mathbf{W}(\text{layer}) \to \mathbf{y}=\mathbf{X} \cdot \mathbf{W} \to \cdots \to L
```

그렇다면 $\mathbf{W}$ 의 역전파는 상류 역전파 $\frac{\partial L}{\partial \mathbf{y}}$ 에 $\mathbf{W}$ 에 대한 야코비안 행렬 $\frac{\partial \mathbf{y}}{\partial \mathbf{W}}$ 를 곱하는 구조일 것이다.

적당한 사이즈의 인풋과 가중치 행렬을 만들어서 실제 흐름을 지켜보자.

```math
\begin{aligned}
\mathbf{X} &=
\begin{bmatrix}
x_{11} & x_{12} \\ x_{21} & x_{22}
\end{bmatrix}
, \quad \mathbf{W} = \begin{bmatrix}
w_{11} & w_{12} \\ w_{21} & w_{22}
\end{bmatrix}
, \quad \mathbf{y} = \begin{bmatrix}
y_{11} & y_{12} \\ y_{21} & y_{22}
\end{bmatrix} \\[1em]
\mathbf{y} &= \begin{bmatrix}
x_{11} w_{11}+x_{12} w_{21} & x_{11} w_{12}+x_{12} w_{22} \\
x_{21} w_{11}+x_{22} w_{21} & x_{21} w_{12}+x_{22} w_{22}
\end{bmatrix}
\end{aligned}
```

야코비안을 만들기 위해 $\mathbf{W}$와 $\mathbf{y}$를 각각 행 기준으로 벡터로 펴보자.

```math
\mathbf{w} = \begin{bmatrix}
w_{11} \\ w_{12} \\ w_{21} \\ w_{22}
\end{bmatrix} , \qquad
\mathbf{y} = \begin{bmatrix}
y_{11} \\ y_{12} \\ y_{21} \\ y_{22}
\end{bmatrix} = \begin{bmatrix}
x_{11} w_{11}+x_{12} w_{21} \\
x_{11} w_{12}+x_{12} w_{22} \\
x_{21} w_{11}+x_{22} w_{21} \\
x_{21} w_{12}+x_{22} w_{22}
\end{bmatrix}
```

이 상태에서 야코비안 행렬을 작성해보면, 신기한 구조를 볼 수 있다.

```math
\boldsymbol{J} = \begin{bmatrix}
\dfrac{\partial y_{11}}{\partial w_{11}} &
\dfrac{\partial y_{11}}{\partial w_{12}} &
\dfrac{\partial y_{11}}{\partial w_{21}} &
\dfrac{\partial y_{11}}{\partial w_{22}} \\[1.2em]
\dfrac{\partial y_{12}}{\partial w_{11}} &
\dfrac{\partial y_{12}}{\partial w_{12}} &
\dfrac{\partial y_{12}}{\partial w_{21}} &
\dfrac{\partial y_{12}}{\partial w_{22}} \\[1.2em]
\dfrac{\partial y_{21}}{\partial w_{11}} &
\dfrac{\partial y_{21}}{\partial w_{12}} &
\dfrac{\partial y_{21}}{\partial w_{21}} &
\dfrac{\partial y_{21}}{\partial w_{22}} \\[1.2em]
\dfrac{\partial y_{22}}{\partial w_{11}} &
\dfrac{\partial y_{22}}{\partial w_{12}} &
\dfrac{\partial y_{22}}{\partial w_{21}} &
\dfrac{\partial y_{22}}{\partial w_{22}}
\end{bmatrix}
= \begin{bmatrix}
x_{11} & 0 & x_{12} & 0 \\
0 & x_{11} & 0 & x_{12} \\
x_{21} & 0 & x_{22} & 0 \\
0 & x_{21} & 0 & x_{22}
\end{bmatrix}
```

상류층에서 내려온 역전파인 $\frac{\partial L}{\partial \mathbf{y}}$는 스칼라값인 loss를 $\mathbf{y}$로 미분한 결과이므로 사이즈가 4인 가로 또는 세로 벡터이다. 이를 $\mathbf{G}$로 놓고 행렬로 정의하자.

```math
\begin{aligned}
\mathbf{G} &= \frac{\partial L}{\partial \mathbf{y}} =
\begin{bmatrix}
g_{11} & g_{12} \\ g_{21} & g_{22}
\end{bmatrix} \\[1.2em]
\mathbf{g}^{T} &= \begin{bmatrix}
g_{11} & g_{12} & g_{21} & g_{22}
\end{bmatrix}
\end{aligned}
```

VJP는 벡터를 왼쪽에 곱해주므로, 가로 벡터로 편다. 이제 역전파 계산을 위해 위의 야코비안 행렬과 곱해주자.

```math
\begin{aligned}
\frac{\partial L}{\partial \mathbf{y}} \cdot
\frac{\partial \mathbf{y}}{\partial \mathbf{W}} &=
\mathbf{g}^{T} \boldsymbol{J} =
\begin{bmatrix}
g_{11} & g_{12} & g_{21} & g_{22}
\end{bmatrix}
\begin{bmatrix}
x_{11} & 0 & x_{12} & 0 \\
0 & x_{11} & 0 & x_{12} \\
x_{21} & 0 & x_{22} & 0 \\
0 & x_{21} & 0 & x_{22}
\end{bmatrix} \\[1.2em]
&= \begin{bmatrix}
g_{11} x_{11} + g_{21} x_{21} &
g_{12} x_{11} + g_{22} x_{21} &
g_{11} x_{12} + g_{21} x_{22} &
g_{12} x_{12} + g_{22} x_{22}
\end{bmatrix}
\end{aligned}
```

계산이 끝났으므로 다시 원래 형태 행렬로 되돌린다.

```math
\frac{\partial L}{\partial \mathbf{y}} \cdot 
\frac{\partial \mathbf{y}}{\partial \mathbf{W}} =
\begin{bmatrix}
g_{11} x_{11} + g_{21} x_{21} &
g_{12} x_{11} + g_{22} x_{21} \\
g_{11} x_{12} + g_{21} x_{22} &
g_{12} x_{12} + g_{22} x_{22}
\end{bmatrix}
```

이제 이 행렬을 행렬곱으로 분해 해보자.

```math
\frac{\partial L}{\partial \mathbf{y}} \cdot 
\frac{\partial \mathbf{y}}{\partial \mathbf{W}} =
\begin{bmatrix}
x_{11} & x_{21} \\
x_{12} & x_{22}
\end{bmatrix}
\begin{bmatrix}
g_{11} & g_{12} \\
g_{21} & g_{22}
\end{bmatrix}
= \mathbf{X}^{T} \frac{\partial L}{\partial \mathbf{y}}
```

# 복잡도

레이어의 입력 크기가 $n$이고, 출력 크기가 $m$이라면 가중치 행렬의 크기는 $(n, m)$이다. 따라서, 야코비안 행렬의 크기는 $(m, nm)$이 된다. 야코비안 행렬을 메모리에 올리는 것만으로 $O(nm^2)$의 공간 복잡도가 필요하고, 야코비안을 그대로 활용해 역전파를 계산한다면 계산 복잡도도 $O(nm^2)$이다.

반면 VJP를 이용하면 야코비안을 만들지 않고 $\mathbf{X}^{T} \frac{\partial L}{\partial \mathbf{y}}$ 를 바로 계산하므로, 계산 복잡도는 $O(nm)$이다.
