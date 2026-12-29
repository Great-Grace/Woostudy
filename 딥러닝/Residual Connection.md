---
title: "Residual Connection" 
date: 2026-12-22
---

# 모델의 층이 깊어진다면

일반적으로 딥러닝 모델의 층이 깊어진다면, 더 깊고 풍부한 특징을 학습해 더 좋은 성능을 낼 것이라 기대한다. 하지만, 실제로 그렇지 않았다. 20층 모델보다 50층 모델이 오히려 나쁜 성능을 낸 것이다. 이론적으로 맞지 않다. 20층 이후의 층들은 사실 항등 사상만 학습하더라도 추가적인 30층으로 인해 성능이 나빠지는 일은 일어나선 안 된다.

# 딥러닝과 항등 사상

층이 깊어질수록 각 은닉층의 역할이 무엇일까를 생각해보면, 사실 그리 복잡하지 않다. 매 층마다 새로운 것을 만들어내는 것이 아닌, 직전 층에서 아주 미세한 변화만을 가할 것이다. 층이 깊어질수록 표현이 깊어지는 이유는, 이러한 미세한 변화를 층마다 쌓아가기 때문이다.

즉, 매 층마다 학습해야 하는 최적의 변환은 아주 미세한 변화로, 사실상 항등 사상에 가깝다.

그런데, 사실 층이 깊을수록 항등 사상은 학습하기 매우 어렵다. 행렬곱이라는 선형 변환과 활성화 함수의 비선형 변환이 쌓여있기 때문에, 입력값을 받아 출력값을 그대로 내놓도록 학습하는 것은 오히려 더 어려운 최적화이다.

그렇기에 모델의 층이 깊어질수록 성능이 오히려 나빠지는 상황이 발생했다. 이를 Residual Connection이 해결한다.

# Residual Connection

아이디어는 매우 단순하다. 만약 모델이 학습해야 하는 것이 사실은 아주 미세한 변화라면, 그 **잔차**만 학습하도록 할 수는 없을까? Residual Connection은 그 방법으로, 결과에 입력값을 그냥 더해줘버린다.

```math
x \rightarrow f(x) \rightarrow x + f(x) \rightarrow \text{Output}
```

이러면 무슨일이 생길까? 자세히 관찰하기 위해 역전파를 뜯어보자. 상류층에서 흘러온 역전파를 $g$라 하자.

```math
g \rightarrow x + f(x)
```

먼저 상류층 기울기가 결과값인 $x+f(x)$로 흘러온다. 덧셈의 역전파이기 때문에, 각각으로 미분해보면 상류층 기울기가 양쪽으로 다음과 같이 흘러감을 볼 수 있다.

```math
\frac{\partial}{\partial x} (x+f(x)) = \frac{\partial f(x)}{\partial x}, \; \frac{\partial}{\partial f(x)}(x+f(x)) = 1
```

다시 순전파 구조를 보자.

```math
x \rightarrow

\begin{cases}
\text{Residual Connection} \rightarrow x \\
\text{Layer} \rightarrow f(x)
\end{cases}

\rightarrow x + f(x)
```

따라서 역전파 흐름은 이렇다.

```math
g \rightarrow

\begin{cases}
\text{Residual Connection} \rightarrow g \\
\text{Layer} \rightarrow g \frac{\partial f(x)}{\partial x}
\end{cases}

\rightarrow g + g \frac{\partial f(x)}{\partial x}
```

Residual Connection이 없었다면, 흘러온 역전파는 단순히 $g \frac{\partial f(x)}{\partial x}$였을 것이다. 단순히 $g$를 하나 더해준게 큰 차이를 만들까? 먼저 Residual Connection이 없을때의 역전파를 더 관찰해보자. 층이 50층이라고 가정한다.

```math
\frac{\partial L}{\partial x_{1}} = g
\cdot \frac{\partial f_{50}}{\partial x_{50}}
\cdot \frac{\partial f_{49}}{\partial x_{49}}
\; \cdots \;
\frac{\partial f_{1}}{\partial x_{1}}
```

쉽게 각 층의 국소미분으로, 즉 야코비안으로 생각해보자.

```math
\frac{\partial L}{\partial x_{1}} = g
\cdot \mathbf{J}_{50}
\cdot \mathbf{J}_{49}
\; \cdots \;
\cdot \mathbf{J}_{1}
```

[야코비안 행렬](../수학/미적분/야코비안%20행렬.md)을 50번 연속으로 곱해야하는데, 각 층의 야코비안 행렬의 특이값이 1보다 조금만 낮더라도 기울기 소실이 발생하고, 반대로 크더라도 기울기 폭발이 발생한다. 즉, 야코비안 행렬들을 계속 곱해나가는 구조는 층이 쌓일수록 매우 불안정하다.

그렇다면 Residual Connection을 적용했을 때는 어떻게 다를까? 아까 보았듯이 다음과 같다.

```math
g + g \frac{\partial f(x)}{\partial x}
```

이를 $g$로 묶어보자.

```math
g(\mathbf{I} + \frac{\partial f(x)}{\partial x})
```

따라서, 다음과 같다.

```math
\frac{\partial L}{\partial x_{1}} = g
\cdot \left( \mathbf{I}+\frac{\partial f_{50}}{\partial x_{50}} \right)
\cdot \left( \mathbf{I}+\frac{\partial f_{49}}{\partial x_{49}} \right)
\; \cdots \;
\left( \mathbf{I}+\frac{\partial f_{1}}{\partial x_{1}} \right)
```

이를 야코비안으로 표현하면 다음과 같다.

```math
\frac{\partial L}{\partial x_{1}} = g
\cdot (\mathbf{I}+\mathbf{J}_{50})
\cdot (\mathbf{I}+\mathbf{J}_{49})
\; \cdots \;
(\mathbf{I}+\mathbf{J}_{1}) \\

= g + g \sum_{i} \mathbf{J}_{i} + g(\text{두 개 이상의 곱})
```

Residual Connection으로 인해 두 가지의 변화가 생긴다. 먼저, 역전파의 곱 구조가 합의 구조로 바뀐다. 따라서 기울기가 Vanishing, 즉 소실될 가능성을 매우 크게 줄인다. 기본적으로 상류 역전파인 g가 그대로 더해지기 때문이다. 다만, 반대로 기울기 폭발을 막아주진 못한다.

두 번째로, 역전파에 상류 국소 미분(야코비안)을 두 개 이상 곱한 항들을 더해준다. 이는 매우 많은 경우의 수를 가지기 때문에, 자연스레 특정 레이어들만 골라서 역전파를 곱하는, 일종의 **앙상블(Ensemble)** 효과를 내주어 성능을 높인다.

이러한 Residual Connection 덕분에 층을 높이면서도 안정적으로 성능을 높일 수 있게 되었다. 다만, 문제점이 하나 남는데 역전파 값이 너무 커지는 현상은 여전히 발생한다.