---
title: "KL Divergence"
date: 2026-12-07
---

# KL Divergence

실제 확률 분포 $P$가 존재할 때, 보통 이를 정확하게 알고 있기는 어렵다. 따라서 이를 근사하는 것이 일반적이다. 확률 분포 $P$를 모델링한 분포를 $Q$라고 하자. 

성공적으로 확률 분포를 근사하려면, 두 분포의 정보량이 같아야 한다. 분포 $Q$를 사용하면서 근사가 잘못되었다면 **정보량의 손실**이 발생할 것이다. 그렇다면, 이 손실을 어떻게 표현할까?

기본적으로 정보량은 다음과 같이 표현한다.

```math
I(x) = \log {\frac{1}{P(x)}} = -\log {P(x)}
```

위의 수식에 따라, 두 분포의 정보량의 차이의 기댓값을 계산하면, 이를 근사 과정에서 발생하는 정보량의 손실로 이용할 수 있을 것이다. 따라서 다음과 같다.

```math
\begin{aligned}
&\sum\limits_{x} P(x) \Big(-\log{Q(x)} - (-\log{P(x)})\Big) \\[0.6em]
&= \sum\limits_{x} P(x) \big(\log{P(x)} - \log{Q(x)}\big) \\[0.6em]
&= \sum\limits_{x} P(x) \log{\frac{P(x)}{Q(x)}} \\[0.6em]
&= \mathbb{E}_{x \sim P} \big[I_{Q}(x) - I_{P}(x)\big]
\end{aligned}
```

기댓값 계산 과정에서 곱해지는 확률을 $P(x)$를 사용함으로써, 현실에서 자주 발생하면 손실 패널티를 높게 주고 덜 발생하면 손실 패널티를 낮게 주는 가중평균을 계산할 수 있다.

위의 KL Divergence 기호는 다음과 같이 표현한다.

```math
D_{\text{KL}} (P \parallel Q) = \sum\limits_{x} P(x) \log{\frac{P(x)}{Q(x)}}
```

# 성질

먼저, KL Divergence 값은 항상 0 이상이다. 이유는 다음과 같다.

```math
\begin{aligned}
D_{\text{KL}} (P \parallel Q) &\ge 0 \\[0.6em]
\rightarrow -D_{\text{KL}} (P \parallel Q) &\le 0 \\[0.6em]
-\sum\limits_{x} P(x) \log{\frac{P(x)}{Q(x)}} &\le 0 \\[0.6em]
\sum\limits_{x} P(x) \log{\frac{Q(x)}{P(x)}} &\le 0
\end{aligned}
```

위의 부등식을 증명하면 된다. 이를 위해 로그 함수의 간단한 성질을 이용하자.

```math
\ln{t} \le t-1 \quad (t > 0)
```

따라서 다음과 같이 쓸 수 있다.

```math
\begin{aligned}
\sum\limits_{x} P(x) \log{\frac{Q(x)}{P(x)}} 
&\le \sum\limits_{x} P(x) \left(\frac{Q(x)}{P(x)} - 1 \right) \\[0.6em]
&= \sum\limits_{x} \big(Q(x) - P(x)\big) \\[0.6em]
&= \sum\limits_{x} Q(x) - \sum\limits_{x} P(x) \\[0.6em]
&= 1 - 1 = 0 \\[0.8em]
\therefore \sum\limits_{x} P(x) \log{\frac{P(x)}{Q(x)}} &\ge 0
\end{aligned}
```

또한, $D_{\text{KL}} (P \parallel Q) = D_{\text{KL}} (Q \parallel P)$는 성립하지 않는다.
