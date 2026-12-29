---
title: "RMSNorm" 
date: 2026-12-29
---

# LayerNorm

LayerNorm은 BatchNorm의 안정성을 RNN과 Transformer 등 입력 데이터의 길이가 가변적인 모델에도 적용할 수 있도록하는 정규화 레이어이다.

그런데 LayerNorm에도 아쉬운 점이 있는데, BatchNorm을 변형하는 과정에서 어쩔 수 없이 평균과 분산을 추론 시에도 직접 계산해야하도록 구성되어있다는 점이다. 평균과 분산은 각 토큰에 대해 전부 계산되기 때문에 연산량에 대한 부담이 있다.

# 굳이 평균을?

LayerNorm은 BatchNorm과 유사하게 토큰 단위로 표준화한 뒤, 피쳐 단위로 파라미터를 적용한다. 여기서 의문이 제기된 것은, 과연 평균을 빼는 과정이 필요한가에 대한 의문이다. LayerNorm이 하는 일을 기하적으로 생각해보면, D차원에 뿌려진 벡터들을 표준화하여 반지름이 $\sqrt{D}$인 구에 가두고, 피쳐 별로 가중치를 곱해 타원으로 바꾸는 일이다. 여기서 평균을 빼는 과정은 벡터 구(Sphere)를 원점으로 가져오는 일인데, 이게 꼭 필요하냐는 것이다.

그래서 시도된 것이 RMSNorm이다.

# RMSNorm

RMSNorm(Root Mean Square Norm)은 가설을 다음과 같이 세운다. LayerNorm이 학습을 안정화하는 힘은 평균을 빼주는데 있지 않고 노름을 눌러주는 것에 있다는 것이다. 이를 고려해, 수식을 다음과 같이 간결화한다.

```math
\text{RMS}(\mathbf{x})
= s = \sqrt{\frac{1}{D} \sum_{i}^{D} x_{i}^{2} + \epsilon} \\[1em]

\hat{\mathbf{x}} = \frac{\mathbf{x}}{s}\\[1em]

\text{RMSNorm}(\mathbf{x}) = \mathbf{y}
= \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \gamma = \hat{\mathbf{x}} \odot \gamma
```

평균을 빼주는 Re-centering 없이 Re-scaling만 진행한다. 표준편차는 기본적으로 평균과의 떨어진 정도를 재는데, Re-centering을 적용하지 않는 것은 사실 평균을 0으로 둔 것이라고 볼 수 있다. 따라서 단순히 제곱의 평균을 계산하는 것이 표준편차를 계산하는 것이라고 생각해볼 수 있을 듯 하다. 물론 표준편차를 계산하는 것 자체가 RMSNorm의 철학에 어긋나게 평균을 계산해야 하는 것이라고도 생각할 수 있다.

기존에 존재하던 $\beta$도 제거한다. 정규화 레이어 이후에는 또 다른 선형 레이어가 오기 때문에, 굳이 Norm 레이어에서 편향 계수가 있을 필요가 없다.

결국 RMSNorm에서 진행되는 계산은 제곱의 합 뿐이고, 학습되는 파라미터도 $\gamma$로 하나 뿐이다.

업계는 Pre-LN 과 RMSNorm을 결합함으로써 성능 저하 없이도 연산량과 메모리 병목을 해결해 지금까지도 표준으로 쓰이고 있다.

# 역전파

역전파도 살펴보자.

```math
\frac{\partial s}{\partial x_{i}}
= \frac{1}{2 s} \cdot
\frac{2 x_{i}}{D}

= \frac{x_{i}}{D s} \\[1em]

\frac{\partial y_{j}}{\partial x_{i}}
=\gamma \cdot \frac{\partial \hat{x}_{j}}{\partial x_{i}}
\\[1em]

=\gamma \left(
\frac{\delta_{ji} s - x_{j} \frac{x_{i}}{D s}}
{s^{2}}
\right)

= \gamma \left(
\frac{\delta_{ji}}{s} - \frac{x_{j} x_{i}}{D s^{3}}
\right) \\[1em]

= \frac{\gamma}{\text{RMS}(\mathbf{x})} \left(
\delta_{ji} - \frac{x_{j} x_{i}}{D s^{2}}
\right) \\[1em]

\frac{\partial \mathbf{y}}{\partial \mathbf{x}}
= \frac{\text{diag}(\gamma)}{\text{RMS}(\mathbf{x})}
\left(
\mathbf{I} - \frac{1}{D} \hat{\mathbf{x}} \hat{\mathbf{x}}^{T}
\right)
```

역전파 수식에서 가져갈 수 있는 것은, LayerNorm과 비슷하게 분모에 RMS가 존재하기 때문에 Post-RMSNorm 구조에서는 하류층의 역전파 소실이 발생할 수 있다는 점이다. 따라서 RMSNorm에서도 Pre-RMSNorm 구조가 바람직하다.

또한 순전파 뿐 아니라 역전파 계산시에도 평균에 대한 연산이 빠졌기 때문에, 동일하게 연산상의 이득을 보고 있음을 알 수 있다.