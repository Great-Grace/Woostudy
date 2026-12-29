---
title: "SwiGLU" 
date: 2026-12-22
---

# ReLU의 한계

ReLU 활성화 함수는 음수 신호는 0으로 만들고 양수 가중치는 그대로 흘려보내며 빠르고 단순하다는 장점이 있지만, 그만큼 투박하다. 특히 음수 신호는 크기에 상관없이 모두 0으로 죽어버리는 한계가 있다.

# Swish

Swish는 이를 다음과 같이 해결한다. 결국 문제는 음수 신호는 모두 0으로 보내버리는 것이었는데, 조금씩 살리는 방향을 선택한다.

```math
\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1+e^{-x}}
```

자기자신의 시그모이드 함숫값에 다시 자기 자신을 곱함으로써, 양수인 가중치에 기본적으로 집중하되 음수 신호는 미세하게 살리는 방식이다. 이를 통해 미분이 가능한 부드러운 곡선을 그리며 역전파 기울기가 훨씬 매끄럽게 흐르도록 한다.

# Up projection

기존 트랜스포머의 [FFN](FFN.md)에는 또 하나의 한계가 있다. 우선 FFN은 이런 구조이다.

```math
x \rightarrow \mathbf{W}_{\text{up}}
\rightarrow \text{ReLU}
\rightarrow \mathbf{W}_{\text{down}}
\rightarrow \text{Output}
```

이 구조에서 $\mathbf{W}_{\text{up}}$은 두 가지 책임이 있다. 먼저, [어텐션](어텐션/어텐션.md) 레이어를 통과해 많은 정보가 압축된 행렬을 고차원으로 뿌려주는 역할을 한다. 그런데 동시에, 바로 뒤에 ReLU 활성화 함수가 있으므로 버릴 정보를 판단하는 역할도 해야 한다.

즉, up projection 가중치 행렬 하나가 차원을 확대하면서 가중치를 선택하는 두 가지 역할을 다 하고 있는 것이다. 이는 분리하는 것이 가중치 행렬을 학습하는데 더 바람직할 것이다.

# GLU

GLU(Gated Linear Unit)은 이 역할을 분리한다. $x$가 들어오면 분기를 시키는데, 당연히 각각 차원을 확대하고, 가중치를 선택하는 역할일 것이다. 구조를 보자.

```math
x \rightarrow
\begin{cases}
x \mathbf{W}_{\text{gate}} \rightarrow \text{SiLU} \\
x \mathbf{W}_{\text{up}}
\end{cases}

\rightarrow \text{SiLU}(x \mathbf{W}_{\text{gate}}) \odot (x \mathbf{W}_{\text{up}})

\rightarrow \mathbf{W}_{\text{down}}

\rightarrow \text{Output}
```

흐름은 이렇다. 처음 인풋을 받으면, 분기되어 각각 gate 가중치 행렬과 up 가중치 행렬과 곱해진다. gate 가중치 행렬은 정보를 선택하기 위함이고, up은 차원을 확대하기 위함이다. gate 가중치 행렬과 곱해진 이후로는 SiLU 함수를 통과해 정보를 선택하는 과정이 이루어진다.

그 후 정보 강도의 설정이 완료된 $\text{SiLU}(x \mathbf{W}_{\text{gate}})$와 $x \mathbf{W}_{\text{up}}$을 **원소곱** 한다. 원소곱을 하게되면, 사이즈가 같은 두 행렬의 국소 미분값이 정확히 서로의 값을 갖게 된다.

이후 다시 down 가중치 행렬을 통해 원래 차원으로 압축된 후 아웃풋이 되어 나간다.

위의 구조가 바로 Swish와 GLU 방식을 합친 **SwiGLU** 레이어의 구조이다. 조금 의문이 들 수 있는 부분은, 결국 gate 또한 차원 확대와 정보 선택을 동시에 하고 있다는 점이다. 이에 대해서는, 중간의 원소곱이 학습이 되면서, 결국 up 가중치 행렬에 맞게 gate 행렬이 차원 확대를 할 것이라 기대하는 듯 하다.

# 파라미터

기존 FFN의 파라미터는 up projection과 down projection의 합으로 $8D^{2}$이었다. SwiGLU의 경우, 가중치 행렬이 총 3개이다. 그렇기에 똑같이 4배만큼 차원을 확대해버리면 $12D^{2}$의 파라미터 크기를 가지게 된다. 따라서, 기존 FFN과의 크기를 맞춰주기 위해 차원 확대를 $\frac{8}{3}$배 한다.