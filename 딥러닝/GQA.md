---
title: "GQA" 
date: 2026-12-30
---

# KV Cache의 한계

KV Cache는 입력값의 K, V 벡터를 캐시 메모리에 저장함으로써 추론시 연산 속도를 높이는 방식이다. 이 방식은 성능을 올려주지만 치명적인 문제가 있는데, 캐시 메모리가 토큰 당 수 KB ~ MB씩 쌓이다보니 유저가 많은 토큰을 사용하고 여러 유저가 사용할수록 메모리 부담이 매우 커진다는 점이다.

그렇다면 KV Cache를 사용하면서 메모리를 줄일 순 없을까? 우선 메모리 계산식을 보자.

```math
(4 \times D \times L \times \text{SeqLen} \times \text{Batch}) \text{Bytes}
```

가장 앞에 곱해진 4는 K, V 벡터 두 개와 반정밀도에서 오는 숫자당 2 bytes가 반영된 값이다. 이 값을 낮추려면 숫자당 바이트 수를 줄여야한다. 숫자 표현력을 희생하면 2까지 낮출 순 있지만, 그래도 절반에 불과하다.

그외의 층 깊이, 시퀀스 길이, 배치 사이즈는 모델 성능에 큰 영향을 주거나 동시 사용자 수를 제한하기 때문에 쉽게 줄일 수 없다.

# K, V 벡터의 역할

K, V 벡터의 정확한 역할을 생각해보자. 셀프 어텐션을 기준으로 입력값은 예측된 $t$ 번째 토큰을 Q 행렬에 투영한 벡터이다. 그리고 K, V 벡터들은 t 번째 토큰을 K, V 행렬에 투영하고 그 이전까지의 토큰들은 캐시에서 읽어온 벡터들이다. 이후 쿼리 벡터와 키 벡터들을 내적, 소프트맥스 연산하여 스코어 행렬을 얻고, 이를 통해 밸류 벡터를 선형 결합하여 어텐션 블록의 출력값을 얻는다.

여기서 우리가 생각해볼만한 지점이 있다. 왜 $D$를 쉽게 줄이지 못할까? $D$를 줄이는 것은 곧 쿼리, 키, 밸류 벡터의 차원을 줄이는 것이므로 이는 곧 표현력의 감소라고 생각할 수 있다. 하지만 MHA의 아이디어처럼 결과 벡터를 쪼개서 얻은 뒤 병합하는 방식도 분명히 가능하다.

그렇다면 이를 K, V 벡터의 크기를 줄이면서 동시에 성능은 최대한 지키는 방향으로 이용할 수 없을까?

우리는 KV Cache를 최적화하는 것이 목표이므로, 사실 Q 벡터는 충분해도 괜찮다. 그러니 입력 토큰마다 Q 벡터를 모두 계산했다고 생각해보자. 이 Q 벡터가 K 벡터들과 내적하는 과정을 통해 점수를 계산하는데, K와 V를 그룹 단위로 공유할 수 있다.

# GQA

GQA(Grouped-Query Attention) 구조를 살펴보자. 우선 쿼리 가중치 행렬은 그대로 사용하고, 멀티 헤드 구조를 사용한다.

```math
\text{Input}_{(N \times 4096)} \rightarrow
\mathbf{W}_{Q(4096 \times 4096)} \rightarrow

\begin{cases}
\mathbf{q}_{(N \times 128)}^{(1)}: \text{head 1} \\[0.5em]
\mathbf{q}_{(N \times 128)}^{(2)}: \text{head 2} \\[0.5em]
\mathbf{q}_{(N \times 128)}^{(3)}: \text{head 3} \\[0.5em]
\vdots \\[0.5em]
\mathbf{q}_{(N \times 128)}^{(32)}: \text{head 32} \\[0.5em]
\end{cases}
```

키와 밸류 가중치 행렬은 $\frac{1}{4}$로 줄인다. 이는 곧 쿼리 4개가 하나의 키와 밸류를 그룹으로 공유하도록 한다는 의미이다.

```math
\text{Input}_{(N \times 4096)} \rightarrow
\mathbf{W}_{K(4096 \times 1024)} \rightarrow

\begin{cases}
\mathbf{k}_{(N \times 128)}^{(1)}: \text{head 1} \\[0.5em]
\mathbf{k}_{(N \times 128)}^{(2)}: \text{head 2} \\[0.5em]
\mathbf{k}_{(N \times 128)}^{(3)}: \text{head 3} \\[0.5em]
\vdots \\[0.5em]
\mathbf{k}_{(N \times 128)}^{(8)}: \text{head 8} \\[0.5em]
\end{cases}
```

```math
\text{Input}_{(N \times 4096)} \rightarrow
\mathbf{W}_{V(4096 \times 1024)} \rightarrow

\begin{cases}
\mathbf{v}_{(N \times 128)}^{(1)}: \text{head 1} \\[0.5em]
\mathbf{v}_{(N \times 128)}^{(2)}: \text{head 2} \\[0.5em]
\mathbf{v}_{(N \times 128)}^{(3)}: \text{head 3} \\[0.5em]
\vdots \\[0.5em]
\mathbf{v}_{(N \times 128)}^{(8)}: \text{head 8} \\[0.5em]
\end{cases}
```

여기서 주의할 점은, K, V 벡터의 차원을 쿼리 벡터의 차원과 맞춰줘야만 내적 연산이 가능하므로 헤드 당 차원을 건들여서는 안된다. 우리가 줄일 수 있는 것은 헤드의 개수로, 헤드를 줄여 그룹 단위로 키와 밸류를 공유하게 하는 방향으로 $D$를 줄이는 것이다.

이후 연산은 다음과 같다.

```math
\text{Attention} \left(
\begin{bmatrix}
\mathbf{q^{(1)}} \\[0.3em]
\mathbf{q^{(2)}} \\[0.3em]
\mathbf{q^{(3)}} \\[0.3em]
\mathbf{q^{(4)}} \\[0.3em]
\end{bmatrix}

, \mathbf{k}^{(1)}

, \mathbf{v}^{(1)}
\right)


= \begin{bmatrix}
\text{head}_{(N \times 128)}^{(1)} \\[0.5em]
\text{head}_{(N \times 128)}^{(2)} \\[0.5em]
\text{head}_{(N \times 128)}^{(3)} \\[0.5em]
\text{head}_{(N \times 128)}^{(4)} \\[0.5em]
\end{bmatrix}
\\

\vdots \\

\text{Attention} \left(
\begin{bmatrix}
\mathbf{q^{(29)}} \\[0.3em]
\mathbf{q^{(30)}} \\[0.3em]
\mathbf{q^{(31)}} \\[0.3em]
\mathbf{q^{(32)}} \\[0.3em]
\end{bmatrix}

, \mathbf{k}^{(8)}

, \mathbf{v}^{(8)}
\right)

= \begin{bmatrix}
\text{head}_{(N \times 128)}^{(29)} \\[0.5em]
\text{head}_{(N \times 128)}^{(30)} \\[0.5em]
\text{head}_{(N \times 128)}^{(31)} \\[0.5em]
\text{head}_{(N \times 128)}^{(32)} \\[0.5em]
\end{bmatrix}
```

헤드들을 Concat 한 후 $\mathbf{W}_{o}$ 가중치와 행렬곱을 통해 정리해주면 GQA 연산을 마무리할 수 있다.

핵심은, 어차피 KV Cache에 포함되지 못하고 매번 연산해야 하는 쿼리 벡터는 하나씩 계산하되, 키와 밸류 벡터는 작게 투영시켜 여러 개의 쿼리를 상대하도록 하는 구조이다.

보통 쿼리 헤드 수가 늘어나더라도 키와 밸류의 헤드 수는 8개로 고정시키는 것이 표준이며, 성능이 MHA 대비 거의 줄어들지 않으면서 MQA(KV 헤드 1개)에 준하는 속도를 낸다. 그렇다고 연산 자체가 빨라진 것은 아니고, 캐시를 읽어오는 규모를 줄여 추론 속도를 높이는 것이다.

성능이 거의 떨어지지 않는 이유로는 기존에 MHA에서도 헤드 간의 중복이 많았기 때문도 있고, GQA를 통해 파라미터를 크게 압축시키면서 그 이득 중 일부를 FFN에 투자하기 때문도 있다.

그러나 냉정한 한계로는, 당연히 헤드를 줄인만큼 미세하게 정밀도가 무너질 수 있다는 점이다.