---
title: "BatchNorm 역전파" 
date: 2026-12-26
---

# BatchNorm

[BatchNorm](BatchNorm.md)은 여러 선형, 비선형 변환을 지나더라도 피쳐마다 데이터의 분포가 크게 뒤틀리거나 튀지 않도록 잡아줌으로써 안정적인 학습을 하도록 하는 장치이다. 수식은 다음과 같다.

```math
\hat{y}_{ij} = \gamma_{i} \left( 
\frac{x_{ij} - \mu_{i}}{\sqrt{\sigma_{i}^{2} + \epsilon}}
\right)
+ \beta_{i}
```

변환을 통과한 값이 BatchNorm에 입력되면, 우선 피쳐별로 표준화한 뒤 평균과 표준편차를 학습되는 가중치를 통해 재정렬한다. 이들은 모두 학습됨으로써 피쳐마다 최적의 분포를 가지도록 한다.

# 역전파

BatchNorm의 역전파를 뜯어보자. 조금 복잡한 점은, 먼저 평균과 표준편차도 마찬가지로 $x_{ij}$에 대한 함수라는 점이다. 따라서, 단순히 상수 취급을 해선 안된다.

또한, 그렇기에 단순히 $\hat{y}_{ij}$ 뿐 아니라 같은 피쳐 내부의 모든 $x$값은 결국 서로에게 영향을 주고 받는다. 평균과 표준편차가 서로 얽혀있기 때문이다. 따라서 역전파를 계산하기 위해서는, 같은 피쳐의 모든 출력값에 대한 편미분값을 계산해야 한다.

그렇다면 딱 두 가지 케이스만 보면 될 듯하다. 자기 자신의 출력값에 대한 편미분, 그리고 다른 출력값에 대한 편미분만 하나씩 계산해보면 된다. 쉬울 듯한 자기 자신에 대한 편미분을 먼저 시도해보자.

우선 위의 식을 다시 보면, 말했듯이 평균과 표준편차 또한 모두 각 $x_{ij}$에 대한 식이다. 따라서, 이들을 먼저 미분해놓는 것이 편할 것이다.

```math
\frac{\partial \mu_{i}}{\partial x_{ij}} = \frac{\partial}{\partial x_{ij}}
\left(
\frac{1}{N} \sum_{m}^{N} x_{im}
\right)
= \frac{1}{N} \\[0.6em]

\frac{\partial \sigma_{i}^{2}}{\partial x_{ij}} =
\frac{\partial}{\partial x_{ij}}
\left(
\frac{1}{N} \sum_{m}^{N} (x_{im} - \mu_{i})^{2}
\right) \\[0.6em]

= \frac{\partial}{\partial x_{ij}}
\left[
\frac{1}{N} \{(x_{i1}-\mu_{i})^{2} + (x_{i2}-\mu_{i})^{2} + \cdots + (x_{iN}-\mu_{i})^{2}\} 
\right] \\[0.6em]

= \frac{2}{N} (x_{ij} - \mu_{i})(1-\frac{1}{N})
+ \sum_{j \ne m} \frac{2}{N} (x_{im}-\mu_{i})(0 - \frac{1}{N}) \\[0.6em]

= \frac{2}{N} (x_{ij} - \mu_{i}) - \sum_{m} \frac{2}{N^{2}} (x_{im} - \mu_{i}) \\[0.6em]

= \frac{2}{N} (x_{ij} - \mu_{i}) \; (\because \sum_{m} (x_{im} - \mu_{i}) = 0)
```

위와 같이 평균과 분산의 미분 결과는 생각보다 간단하다. 이제 표준편차까지 계산해 BatchNorm의 수식을 간단하게 재표현해보자.

```math
s_{i} = \sqrt{\sigma_{i}^{2} + \epsilon} \\[0.6em]

\frac{\partial s_{i}}{\partial x_{ij}}
= \frac{\partial s_{i}}{\partial \sigma_{i}^{2}} \cdot \frac{\partial \sigma_{i}^{2}}{\partial x_{ij}}

= \frac{1}{2s_{i}} \cdot \frac{2}{N} (x_{ij} - \mu_{i}) \\[0.6em]

= \frac{x_{ij} - \mu_{i}}{Ns_{i}} = \frac{\hat{x}_{ij}}{N} \\[0.6em]

\therefore \; \hat{y}_{ij} = \gamma_{i} \cdot
\left(\frac{x_{ij}-\mu_{i}}{s_{i}}
\right)
+ \beta_{i}
```

이제 $x_{ij}$에 대해 미분해보자.$g$는 상류층에서 흘러온 역전파 신호로 놓고, 국소 미분에 집중한다.

```math
\frac{\partial L}{\partial x_{ij}} = \sum_{m}^{N} g_{im} \cdot \frac{\partial \hat{y}_{im}}{\partial x_{ij}}
```

위와 같이 되는 이유는, 앞서 말했듯이 피쳐 내부의 모든 원소가 해당 피쳐의 평균과 표준편차에 영향을 주기 때문에, 결국 같은 피쳐의 모든 출력값에 대해 역전파 신호를 받는다.

```math
\frac{\partial \hat{y}_{im}}{\partial x_{ij}}

= \frac{\partial}{\partial x_{ij}} \left[ \gamma_{i} \cdot
\left(\frac{x_{im}-\mu_{i}}{s_{i}} \right) + \beta_{i}
\right] \\[1em]

= \gamma_{i} \cdot \frac{\partial}{\partial x_{ij}} \left(\frac{x_{im}-\mu_{i}}{s_{i}} \right)

= \gamma_{i} \left(
\frac{s_{i} \cdot \frac{\partial}{\partial x_{ij}} (x_{im} - \mu_{i}) - 
(x_{im} - \mu_{i}) \cdot \frac{\partial s_{i}}{\partial x_{ij}}
}{s_{i}^{2}}
\right) \\[1em]

= \gamma_{i} \left(
\frac{s_{i} (\frac{\partial x_{im}}{\partial x_{ij}} - \frac{1}{N}) - (x_{im} - \mu_{i}) \cdot \frac{\hat{x}_{ij}}{N}}{s_{i}^{2}}
\right) \\[1em]

= \gamma_{i} \left(
\frac{(\frac{\partial x_{im}}{\partial x_{ij}} - \frac{1}{N})}{s_{i}} -
\frac{\hat{x}_{im} \cdot \hat{x}_{ij}}{Ns_{i}}
\right)
```

이제 케이스를 나눠보자. 분자의 $\frac{\partial x_{im}}{\partial x_{ij}}$가 명확하게 0 혹은 1로 정해질 것이다.

먼저, $m=j$라면, 즉 자기 자신 출력에 대한 편미분이라면 다음과 같다.
```math
\frac{\partial \hat{y}_{im}}{\partial x_{ij}}

= \gamma_{i} \left(
\frac{(1 - \frac{1}{N})}{s_{i}} -
\frac{\hat{x}_{ij}^{2}}{Ns_{i}}
\right) \\[1em]

= \gamma_{i} \cdot \frac{1}{s_{i}} \left(
1 - \frac{1}{N} -
\frac{\hat{x}_{ij}^{2}}{N}
\right)
```

자기 자신의 출력이 아닌 값에 대한 편미분은 다음과 같다.

```math
\frac{\partial \hat{y}_{im}}{\partial x_{ij}}

= \gamma_{i} \left(
 \frac{(0 - \frac{1}{N})}{s_{i}} - \frac{\hat{x}_{im} \cdot \hat{x}_{ij}}{Ns_{i}}
\right) \\[1em]

= \gamma_{i} \cdot \frac{1}{s_{i}} \left(
- \frac{1}{N} -
\frac{\hat{x}_{im} \cdot \hat{x}_{ij}}{N}
\right)
```

이제 상류 신호와 곱해서 최종 값을 계산해보자.

```math
\frac{\partial L}{\partial x_{ij}} = \sum_{m}^{N} g_{im} \cdot \frac{\partial \hat{y}_{im}}{\partial x_{ij}}
```

자기 자신의 출력값에 대한 미분과 다른 출력에 대한 미분은 식이 매우 유사하므로, 다음과 같이 합쳐버릴 수 있다. 한 줄로 정리해보자.

```math
\frac{\partial L}{\partial x_{ij}} = \sum_{m=1}^{N} g_{im} \cdot \frac{\partial \hat{y}_{im}}{\partial x_{ij}} \\[1em]

= \gamma_{i} \cdot \frac{1}{s_{i}} \left(
\frac{\partial L}{\partial \hat{y}_{ij}}
- \frac{1}{N} \cdot \frac{\partial L}{\partial \hat{y}_{ij}}
- \frac{\hat{x}_{ij}^{2}}{N} \cdot \frac{\partial L}{\partial \hat{y}_{ij}}
\right)
+ \gamma_{i} \cdot \frac{1}{s_{i}} \sum_{m \neq j} \left(
- \frac{1}{N} \cdot \frac{\partial L}{\partial \hat{y}_{im}} 
- \frac{\hat{x}_{im} \cdot \hat{x}_{ij}}{N} \cdot \frac{\partial L}{\partial \hat{y}_{im}}
\right) \\[1em]

= \gamma_{i} \cdot \frac{1}{s_{i}}
\left(
\frac{\partial L}{\partial \hat{y}_{ij}}
- \frac{1}{N} \sum_{m=1}^{N} \frac{\partial L}{\partial \hat{y}_{im}}
- \frac{\hat{x}_{ij}}{N} \sum_{m=1}^{N} \hat{x}_{im} \cdot \frac{\partial L}{\partial \hat{y}_{im}}
\right)

```

복잡한 과정에 비해서, 생각보다 깔끔하게 한 줄로 정리됨을 알 수 있다!