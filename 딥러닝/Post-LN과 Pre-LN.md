---
title: "Post-LN과 Pre-LN" 
date: 2026-12-29
---

# Residual Connection

Residual Connection은 입력 신호를 몇 개의 선형/비선형 레이어를 거친 결과물에 그대로 다시 더해주는 방식으로, 층이 깊어질 때 신호가 소실되는 것을 막아줌으로써 더 깊은 층을 효과적으로 학습시킬 수 있도록 해주는 구조이다.

Residual Connection의 원리는 역전파 과정을 곱의 구조에서 합의 구조로 바꿔줌으로써, 상류 신호를 그대로 흘려보내주는 통로가 생기도록 하는 것이다.

# 레이어의 순서

Conv, MLP와 같은 메인 연산 레이어가 존재할 때는, 보통 이후에 BN(BatchNorm), LN(LayerNorm), ReLU 등의 정규화 레이어와 활성화 함수가 따라온다. 이들은 신호값들을 안정적으로 유지시켜 주고, 필요한 신호를 선별해주는 역할을 한다.

그런데 문제는, Residual Connection과 함께 사용할 때 순서에 따라 결과가 바뀔 수 있다는 점이다. 결론적으로, Residual Connection을 각종 정규화 레이어 혹은 활성화 함수보다 앞에 넣게 되면, 그 본래 의미가 퇴색된다. 즉, Residual Connection의 덧셈 연산은 하나의 블록이 끝날 때 들어가는 것이 효과적이다.

# Post LN

Residual Connection 이후에 LN을 통과하면 어떻게 달라질까?

```math
\mathbf{x} \rightarrow

\text{Layer} \rightarrow

F(\mathbf{x}) \rightarrow

\text{Residual} \rightarrow

\mathbf{x} + F(\mathbf{x}) \rightarrow

\text{LN}(\mathbf{x} + F(\mathbf{x}))
```

상류에서 역전파 신호 $g$가 흘러왔다고 가정하고, 역전파 계산을 해보자.

```math
\mathbf{z} = \mathbf{x} + F(\mathbf{x}) \\[0.6em]

\mathbf{y} = \text{LN}(\mathbf{z}) \\[0.6em]

\mathbf{g} = \frac{\partial L}{\partial y} \\[0.6em]

\frac{\partial L}{\partial \mathbf{z}} = \mathbf{g} \frac{\partial \mathbf{y}}{\partial \mathbf{z}} \\[0.6em]

\frac{\partial L}{\partial \mathbf{x}} = \mathbf{g} \cdot \frac{\partial \mathbf{y}}{\partial \mathbf{z}} \cdot \frac{\partial \mathbf{z}}{\partial \mathbf{x}} \\[0.6em]
```

야코비안으로 표현해보자.

```math
\frac{\partial L}{\partial \mathbf{x}}

= (\mathbf{I} + \mathbf{J}_{\text{F}}^{T}) \cdot \mathbf{J}_{LN}^{T} \cdot \mathbf{g}
```

LayerNorm 레이어의 대한 역전파는 이에 대한 야코비안을 곱하고, Residual Connection에 대한 역전파는 분기의 합이므로 항등 행렬과 $F(x)$ 레이어의 역전파의 합이 된다.

이러한 역전파 수식은 Residual Connection의 본래 의도를 완전히 망가뜨리는데, 입력값을 그대로 더해주는 역할을 하던 $\mathbf{I}$가 LayerNorm 야코비안에 곱해지는 구조이기 때문이다.

LayerNorm을 미분해보자.

```math
\text{LN}(\mathbf{X})
= \boldsymbol{\gamma} \left(
\frac{\mathbf{X} - \boldsymbol{\mu}}{\sqrt{\boldsymbol{\sigma}^{2} + \epsilon}}
\right)
+ \boldsymbol{\beta}
\\[1em]

\mathbf{J}_{\text{LN}}
= \frac{\boldsymbol{\gamma}}{\sqrt{\boldsymbol{\sigma}^{2} + \epsilon}}
\left(
\mathbf{I} - \frac{1}{D} \mathbf{1} \mathbf{1}^{T} - \frac{1}{D} \hat{\mathbf{X}} \hat{\mathbf{X}}^{T}
\right)
```

이제 다시 전체의 역전파를 보자.

```math
\frac{\partial L}{\partial \mathbf{x}}

= (\mathbf{I} + \mathbf{J}_{\text{F}}^{T}) \cdot \mathbf{J}_{LN}^{T} \cdot \mathbf{g}
```

여러 층이 있을 것이므로, 간단하게 층 번호를 놓아보자.

```math
\mathbf{g}^{(l)}

= (\mathbf{I} + (\mathbf{J}_{\text{F}}^{(l)})^{T} )\cdot (\mathbf{J}_{LN}^{(l)})^{T} \cdot \mathbf{g}^{(l+1)} \\[0.6em]

= (\mathbf{I} + (\mathbf{J}_{\text{F}}^{(l)})^{T} )\cdot (\mathbf{J}_{LN}^{(l)})^{T} \cdot

(\mathbf{I} + (\mathbf{J}_{\text{F}}^{(l+1)})^{T} )\cdot (\mathbf{J}_{LN}^{(l+1)})^{T} \cdot \mathbf{g}^{(l+2)} \cdots\\[0.6em]
```

전개를 하되, $\mathbf{I}$만 뽑으며 곱한다고 생각해보자.

```math
\mathbf{g}^{(l)} \approx
(\mathbf{J}_{LN}^{(l)})^{T} \cdot
(\mathbf{J}_{LN}^{(l+1)})^{T} \cdot
(\mathbf{J}_{LN}^{(l+2)})^{T} \cdots
(\mathbf{J}_{LN}^{(L-1)})^{T} \cdot
\mathbf{g}^{(L)}
```

위와 같이 LayerNorm의 역전파가 계속 곱해지는 형식으로 가장 깨끗해야 할 Residual Connection의 역전파조차 오염된다.

LayerNorm의 야코비안 행렬을 보면 계수로 표준편차의 역수가 곱해져있는데, 층이 깊어질수록 역전파는 이 값이 계속 곱해질 것이다. 그런데 Post-LN에서 LayerNorm의 입력값은 $x+F(x)$이다. $x$는 직전 출력층에서 LayerNorm을 통과한 값이므로 분산이 약 1로 정돈되어 있다. 거기에 $F(x)$를 더하게 되므로 일반적으로 분산은 1보다 크게 된다.

따라서 표준편차의 역수는 1보다 작은 것이 일반적이고, 이러한 값이 계속 곱해지게 되면 층이 깊은 상황에서 하류층이 받는 신호는 매우 작아진다. 반면 출력층에 가까운 상류층은 정상적인 신호를 얻는다. 이 상태에서 하류층도 학습이 되도록 학습률을 조금만 높이더라도, 상류층의 보폭이 커지는 Overshoot이 발생한다. 이에 대한 연쇄반응으로 loss가 동시에 매우 커져버리고, 발산으로 이어질 수 있다.

이를 막기 위해 Post-LN을 사용한 Transformer(2017)는 하류층까지 학습이 되도록 학습률을 천천히 높여가는 Learning Rate Warmup 기법을 사용했으나, 안정적인 학습이 매우 힘들었다. 이 문제는 BN에서도 크게 다르지 않다.

# Pre-LN

이를 해결하려면, 방법은 단순하다. Residual Connection 이전에 LN 혹은 기타 활성화함수를 거치면 된다. 즉, Residual Connection의 역전파에서 항등 행렬이 그대로 흐르도록 두고 방해해선 안된다.

다음과 같은 구조가 바람직하다.

```math
\mathbf{x_{l+1}} = \mathbf{x}_{l} + F(\text{LN}(\mathbf{x}_{l}))
```

역전파 신호는 다음과 같이 전달된다.

```math
\mathbf{g}^{(l)} =
\left(\mathbf{I} + \mathbf{J}_{\text{LN}}^{(l)T}\mathbf{J}_{F}^{(l)T}\right)\mathbf{g}^{(l+1)}
```

항등 행렬이 상류층의 신호를 그대로 가져옴으로써 보존된다.