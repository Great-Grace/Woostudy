# 분포가 여러 개

데이터가 여러 개 있을 때, 항상 이게 하나의 분포에서 나왔을까? 우리가 관측한 데이터가, 사실은 하나의 분포가 아닌 여러 분포에서 나와서 섞였을 수 있다. 예를 들어, K개의 가우시안에서 나온 데이터가 섞여있을 수 있다. 이 경우, 데이터의 출처(잠재 변수)를 파악하고, 각각의 가우시안 분포를 알아낼 수 있을까?

# EM 알고리즘

**EM 알고리즘(Expectation-Maximization Algorithm)** 은 이 문제를 다음과 같이 접근한다. 분포를 대충 찍어보고, 그 분포를 바탕으로 관측된 데이터들이 각 가우시안 분포에서 나왔을 확률을 계산한다. 그리고 이 확률을 이용해 파라미터를 수정한다.

데이터에 기록되지 않았다고 판단되는 변수, 즉 어떤 가우시안 분포에서 나온 데이터인지를 **잠재 변수**라 한다.

우선 변수를 정리해보자.

```math
\begin{aligned}
P(\mathbf{x}^{(i)}, z^{(i)}) &= P(\mathbf{x}^{(i)} \mid z^{(i)})\, P(z^{(i)}) \\[0.4em]
z^{(i)} &\sim \text{Multinomial}(\boldsymbol{\phi}), \quad z^{(i)} \in \{1, \dots, k\} \\[0.4em]
\mathbf{x}^{(i)} \mid z^{(i)}=j &\sim \mathcal{N}(\boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)
\end{aligned}
```

여기서 multinomial은 한 번만 뽑는 경우(categorical)로, $\phi_j = P(z^{(i)}=j)$이고 $\sum_j \phi_j = 1$이다.

즉, 관측된 데이터 $\mathbf{x}^{(i)}$는 먼저 $z^{(i)}$에 의해 어느 가우시안에서 나올지가 정해지고, 그 $j$번째 가우시안 $\mathcal{N}(\boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)$에서 뽑힌 값이다. 그런데 우리는 $z^{(i)}$를 모르므로, $\mathbf{x}^{(i)}$는 하나의 가우시안이 아니라 $k$개의 가우시안이 섞인 **가우시안 혼합 분포**를 따른다.

```math
P(\mathbf{x}^{(i)}) = \sum_{j=1}^{k} \phi_j\, \mathcal{N}(\mathbf{x}^{(i)};\ \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)
```

결국 우리가 EM 알고리즘을 통해 원하는 것은 $P(\mathbf{x}^{(i)}; \boldsymbol{\phi}, \boldsymbol{\mu}, \boldsymbol{\Sigma})$를 최대화하는 $\boldsymbol{\phi}, \boldsymbol{\mu}, \boldsymbol{\Sigma}$를 찾는 것이다. 즉, 최대우도법을 사용하는 방향이다. 그런데 문제는 $z^{(i)}$를 모르기 때문에 로그 안에 합이 생기고, MLE를 닫힌 해로 직접 풀 수 없다.

```math
\begin{aligned}
\boldsymbol{\theta} &= (\boldsymbol{\phi}, \boldsymbol{\mu}, \boldsymbol{\Sigma}) \\[0.4em]
l(\boldsymbol{\theta}) &= \sum_{i=1}^{m} \log P(\mathbf{x}^{(i)}; \boldsymbol{\theta}) = \sum_{i=1}^{m} \log \sum_{j=1}^{k} P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})
\end{aligned}
```

## 초기화

EM을 시작하려면 파라미터의 초기값이 필요하다. 간단하게 $\mathbf{X}$에 잠재변수들을 랜덤으로 할당하자. 물론 K-means 등의 방법을 통해 더 좋은 시작을 하는 초기화 방식도 존재한다.

잠재변수를 할당했다면, 다음과 같이 파라미터들을 계산할 수 있다.

```math
\begin{aligned}
\phi_j &= \frac{1}{m} \sum_{i=1}^{m} \mathbb{1}\{ z^{(i)}=j \} \\[0.6em]
\boldsymbol{\mu}_j &= \frac{\sum_{i=1}^{m} \mathbb{1}\{ z^{(i)}=j \}\, \mathbf{x}^{(i)}}{\sum_{i=1}^{m} \mathbb{1}\{ z^{(i)}=j \}} \\[0.6em]
\boldsymbol{\Sigma}_j &= \frac{\sum_{i=1}^{m} \mathbb{1}\{ z^{(i)}=j \}\, (\mathbf{x}^{(i)} - \boldsymbol{\mu}_j)(\mathbf{x}^{(i)} - \boldsymbol{\mu}_j)^\top}{\sum_{i=1}^{m} \mathbb{1}\{ z^{(i)}=j \}}
\end{aligned}
```

즉, 잠재변수를 (임시로) 할당했으니, $\boldsymbol{\phi}$와 각 가우시안의 $\boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j$를 모두 계산할 수 있게 된 것이다. 단, 이 $z$는 정답이 아니라 출발을 위해 찍은 값이므로, 여기서 얻은 $\boldsymbol{\theta}$도 임시값이다. 그럼 다시 앞서 살펴본 로그우도 함수를 최적화해보자.

## E-Step (Expectation Step)

```math
l(\boldsymbol{\theta}) = \sum_{i=1}^{m} \log P(\mathbf{x}^{(i)}; \boldsymbol{\theta}) = \sum_{i=1}^{m} \log \sum_{j=1}^{k} P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})
```

파라미터의 초기값은 확보했지만, 이제 계산의 문제가 있다. 위의 함수는 미분을 하더라도 변수가 복잡하게 얽혀 풀기가 어렵다. 문제는 로그가 시그마 바깥에 있다는 것인데, 이를 해결하기 위해 [젠슨 부등식](../미적분/젠슨%20부등식.md)(Jensen's inequality)을 이용하자.

```math
\mathbb{E}[f(X)] \le f(\mathbb{E}[X]) \quad (f\text{는 오목함수})
```

젠슨 부등식에 의해 오목함수에 대해 위의 부등식을 만족한다. 로그 함수는 오목함수이므로 적용이 가능하다. 문제는 기댓값 꼴이 필요하다는 것이므로 형태를 조금 변형해주자. 분모와 분자에 모두, 데이터마다 존재하는 잠재변수 $z^{(i)}$에 대한 임의의 확률 분포 $Q_i$를 곱해줄 것이다. ($Q_i(z^{(i)}=j) \ge 0$, $\sum_j Q_i(z^{(i)}=j) = 1$)

```math
\begin{aligned}
l(\boldsymbol{\theta})
&= \sum_{i} \log \sum_{j} P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta}) \\[0.4em]
&= \sum_{i} \log \sum_{j} Q_i(z^{(i)}=j)\, \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{Q_i(z^{(i)}=j)} \\[0.4em]
&\ge \sum_{i} \sum_{j} Q_i(z^{(i)}=j) \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{Q_i(z^{(i)}=j)}
\end{aligned}
```

로그 우도의 복잡성으로 인해 최대화를 하기 어려운 상황이므로, 젠슨 부등식을 이용해 로그 우도 그래프보다 반드시 작거나 같은 함수를 우선 찾아냈다. 이 함수는 로그가 가장 안쪽에 있으므로, 결국 로그의 합 꼴이다. 즉, 최적화가 쉽다. 그럼 이런 논리가 가능하다. 어차피 목적 함수보다 작거나 같다는 것이 보장되었으니, 차라리 이 함수를 최대화하면 어떨까? 이 함수를 우리는 **ELBO(Evidence Lower BOund)** 라 부른다.

주어진 $\boldsymbol{\theta}$에서 새롭게 얻은 식을 최대화한다. 최대화된 점의 $\boldsymbol{\theta}$를 통해 다시 식을 계산한다. 다시 젠슨 부등식을 통해 작거나 같음이 보장된 함수를 얻는다. 이 함수를 최대화한다.

위를 반복하다 보면 목적함수의 (국소) 최댓값으로 수렴할 수 있지 않을까? 다만 이 방식을 사용하기 전에 전제가 필요하다. 목적함수와 젠슨 부등식을 통해 도출한 함수는 현재 $\boldsymbol{\theta}$에서 같은 값을 가져야(맞닿아 있어야) 한다. 그래야 ELBO를 올리면 목적함수도 반드시 올라간다. 젠슨 부등식이 보장되므로, 두 함수가 맞닿으려면 등호가 성립하면 된다. 데이터 하나($i$)에 대해 보면 다음과 같다.

```math
\log \sum_{j} Q_i(z^{(i)}=j)\, \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{Q_i(z^{(i)}=j)}
= \sum_{j} Q_i(z^{(i)}=j) \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{Q_i(z^{(i)}=j)}
```

기댓값으로 정리해보자. $\sum_j Q_i(z^{(i)}=j)\,[\,\cdot\,]$은 $z^{(i)} \sim Q_i$에 대한 기댓값이므로 다음과 같다.

```math
\log \mathbb{E}_{z^{(i)} \sim Q_i} \left[ \frac{P(\mathbf{x}^{(i)}, z^{(i)}; \boldsymbol{\theta})}{Q_i(z^{(i)})} \right]
= \mathbb{E}_{z^{(i)} \sim Q_i} \left[ \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}; \boldsymbol{\theta})}{Q_i(z^{(i)})} \right]
```

로그는 순오목함수이므로, 젠슨 부등식에서 등호가 성립하려면 기댓값 안의 확률변수가 상수여야 한다. 즉, $z^{(i)}$가 어떤 값($j$)이든 비율이 같아야 한다.

```math
\frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{Q_i(z^{(i)}=j)} = c_i \quad (j\text{와 무관한 상수})
```

따라서 다음과 같다.

```math
\begin{aligned}
Q_i(z^{(i)}=j) &= \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{c_i} \\[0.4em]
\therefore\ Q_i(z^{(i)}=j) &\propto P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})
\end{aligned}
```

$Q_i$는 확률 분포이므로 합은 1이어야 한다. 따라서 정규화해주자.

```math
Q_i(z^{(i)}=j) = \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{\sum_{l=1}^{k} P(\mathbf{x}^{(i)}, z^{(i)}=l; \boldsymbol{\theta})}
```

위의 식에서 분모는 다음과 같다.

```math
\sum_{l=1}^{k} P(\mathbf{x}^{(i)}, z^{(i)}=l; \boldsymbol{\theta}) = P(\mathbf{x}^{(i)}; \boldsymbol{\theta})
```

따라서 다음과 같이 정리된다.

```math
Q_i(z^{(i)}=j)
= \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{P(\mathbf{x}^{(i)}; \boldsymbol{\theta})}
= \frac{P(\mathbf{x}^{(i)} \mid z^{(i)}=j; \boldsymbol{\theta})\, P(z^{(i)}=j; \boldsymbol{\theta})}{P(\mathbf{x}^{(i)}; \boldsymbol{\theta})}
```

따라서 베이즈 정리에 의해 다음과 같다.

```math
Q_i(z^{(i)}=j) = P(z^{(i)}=j \mid \mathbf{x}^{(i)}; \boldsymbol{\theta})
```

지금까지 흐름을 정리하면 다음과 같다. E-Step은 현재 $\boldsymbol{\theta}$에서 ELBO가 목적함수와 맞닿도록 $Q_i$를 정한다. 그 답이 사후 확률이다. 이제, $Q_i$를 고정한 ELBO 함수에서 $\boldsymbol{\theta}$의 최적값을 찾고, 이를 다시 E-Step에 넘겨주는 M-Step이 필요하다.

## M-Step (Maximization Step)

ELBO 함수에 우리가 구한 $Q_i$ 분포를 넣어보자. 이때 $Q_i$는 현재 파라미터 $\boldsymbol{\theta}^{(t)}$로 계산해 **고정한 값**이고, 최적화할 변수는 로그 안의 $\boldsymbol{\theta}$뿐이다.

```math
\begin{aligned}
\text{ELBO}(Q, \boldsymbol{\theta})
&= \sum_{i} \sum_{j} Q_i(z^{(i)}=j) \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{Q_i(z^{(i)}=j)} \\[0.4em]
&= \sum_{i} \sum_{j} P(z^{(i)}=j \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}^{(t)}) \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{P(z^{(i)}=j \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}^{(t)})}
\end{aligned}
```

$P(z^{(i)}=j \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}^{(t)})$를 해석해보면, 현재 파라미터를 믿는다는 조건 아래, 관측된 데이터 $\mathbf{x}^{(i)}$를 보고 난 뒤 그 출처가 $j$번째 가우시안이라고 판단하는 사후 확률이다. 초기에 무작위로 설정한 $z$는 첫 $\boldsymbol{\theta}$를 만드는 데만 쓰이고, 이후에는 이 사후 확률이 $z$에 대한 판단을 매번 처음부터 다시 내린다. 물론 $\boldsymbol{\theta}$ 또한 초기에는 완전히 엉뚱한 가우시안 분포를 그릴 수 있지만, 사후 확률과 M-Step 모두 고정된 원본 데이터를 기준으로 계산되므로, 반복할수록 모델이 데이터를 더 잘 설명하는 방향(로그우도 증가)으로 수렴한다.

사후 확률을 일종의 가중치로 보고, $w_j^{(i)}$로 간단히 하자. 즉, 현재 계산된 파라미터와 관측된 데이터를 기준으로 바라볼 때, $\mathbf{x}^{(i)}$의 잠재변수가 $z^{(i)}=j$일 확률을 말해준다. 가우시안 혼합 모델에서는 다음과 같이 계산된다.

```math
w_j^{(i)} := P(z^{(i)}=j \mid \mathbf{x}^{(i)}; \boldsymbol{\theta}^{(t)})
= \frac{\phi_j\, \mathcal{N}(\mathbf{x}^{(i)};\ \boldsymbol{\mu}_j, \boldsymbol{\Sigma}_j)}{\sum_{l=1}^{k} \phi_l\, \mathcal{N}(\mathbf{x}^{(i)};\ \boldsymbol{\mu}_l, \boldsymbol{\Sigma}_l)}
```

따라서 ELBO는 다음과 같다.

```math
\text{ELBO}(\boldsymbol{\theta}) = \sum_{i} \sum_{j} w_j^{(i)} \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{w_j^{(i)}}
```

최적화해보자.

```math
\max_{\boldsymbol{\theta}} \sum_{i=1}^{m} \sum_{j=1}^{k} w_j^{(i)} \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{w_j^{(i)}}
```

결합 확률은 GMM 가정에 의해 다음과 같다.

```math
\begin{aligned}
P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})
&= P(\mathbf{x}^{(i)} \mid z^{(i)}=j; \boldsymbol{\mu}, \boldsymbol{\Sigma})\, P(z^{(i)}=j; \boldsymbol{\phi}) \\[0.4em]
&= \frac{1}{(2\pi)^{d/2} |\boldsymbol{\Sigma}_j|^{1/2}} \exp\!\left( -\frac{1}{2} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j)^\top \boldsymbol{\Sigma}_j^{-1} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) \right) \cdot \phi_j
\end{aligned}
```

```math
\therefore\ \log \frac{P(\mathbf{x}^{(i)}, z^{(i)}=j; \boldsymbol{\theta})}{w_j^{(i)}}
= -\frac{1}{2} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j)^\top \boldsymbol{\Sigma}_j^{-1} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) + \log \phi_j - \frac{d}{2} \log 2\pi - \frac{1}{2} \log |\boldsymbol{\Sigma}_j| - \log w_j^{(i)}
```

$\boldsymbol{\theta}$에 대한 미분을 할 것이니, $\boldsymbol{\theta}$와 무관한 상수($-\frac{d}{2}\log 2\pi$, $-\log w_j^{(i)}$)는 미리 제거하자.

```math
\begin{aligned}
&\sum_{i} \sum_{j} w_j^{(i)} \left( -\frac{1}{2} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j)^\top \boldsymbol{\Sigma}_j^{-1} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) + \log \phi_j - \frac{d}{2} \log 2\pi - \frac{1}{2} \log |\boldsymbol{\Sigma}_j| - \log w_j^{(i)} \right) \\[0.6em]
\rightarrow\ &\sum_{i} \sum_{j} w_j^{(i)} \left( -\frac{1}{2} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j)^\top \boldsymbol{\Sigma}_j^{-1} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) + \log \phi_j - \frac{1}{2} \log |\boldsymbol{\Sigma}_j| \right)
\end{aligned}
```

각각에 대해 미분해보자. $\boldsymbol{\phi}$ 항과 $(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 항이 분리되었으므로 미분이 매우 편리하다.

### $\boldsymbol{\mu}_j$에 대한 미분

이차형식의 미분 $\frac{\partial}{\partial \mathbf{a}} \mathbf{a}^\top A \mathbf{a} = 2A\mathbf{a}$ ($A$ 대칭)를 사용한다.

```math
\begin{aligned}
\frac{\partial}{\partial \boldsymbol{\mu}_j} \text{ELBO}
&= \sum_{i} w_j^{(i)} \frac{\partial}{\partial \boldsymbol{\mu}_j} \left( -\frac{1}{2} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j)^\top \boldsymbol{\Sigma}_j^{-1} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) \right) \\[0.4em]
&= \sum_{i} w_j^{(i)}\, \boldsymbol{\Sigma}_j^{-1} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) = 0
\end{aligned}
```

$\boldsymbol{\Sigma}_j^{-1}$는 $i$와 무관하므로 양변 왼쪽에 $\boldsymbol{\Sigma}_j$를 곱해 소거한다.

```math
\begin{aligned}
\sum_{i} w_j^{(i)} (\mathbf{x}^{(i)}-\boldsymbol{\mu}_j) &= 0 \\[0.4em]
\sum_{i} w_j^{(i)}\, \mathbf{x}^{(i)} &= \boldsymbol{\mu}_j \sum_{i} w_j^{(i)} \\[0.4em]
\therefore\ \boldsymbol{\mu}_j &:= \frac{\sum_{i} w_j^{(i)}\, \mathbf{x}^{(i)}}{\sum_{i} w_j^{(i)}}
\end{aligned}
```

### $\boldsymbol{\Sigma}_j$에 대한 미분

$\boldsymbol{\Sigma}$가 대칭일 때의 행렬 미분 공식 두 개를 사용한다.

```math
\frac{\partial}{\partial \boldsymbol{\Sigma}} \log |\boldsymbol{\Sigma}| = \boldsymbol{\Sigma}^{-1},
\qquad
\frac{\partial}{\partial \boldsymbol{\Sigma}}\, \mathbf{a}^\top \boldsymbol{\Sigma}^{-1} \mathbf{a} = -\boldsymbol{\Sigma}^{-1} \mathbf{a}\mathbf{a}^\top \boldsymbol{\Sigma}^{-1}
```

$\mathbf{d}_{ij} = \mathbf{x}^{(i)} - \boldsymbol{\mu}_j$라 하면 다음과 같다.

```math
\begin{aligned}
\frac{\partial}{\partial \boldsymbol{\Sigma}_j} \text{ELBO}
&= \sum_{i} w_j^{(i)} \left( -\frac{1}{2} \boldsymbol{\Sigma}_j^{-1} + \frac{1}{2} \boldsymbol{\Sigma}_j^{-1} \mathbf{d}_{ij}\mathbf{d}_{ij}^\top \boldsymbol{\Sigma}_j^{-1} \right) = 0
\end{aligned}
```

양변의 왼쪽과 오른쪽에 $\boldsymbol{\Sigma}_j$를 곱하면 역행렬이 소거된다.

```math
\begin{aligned}
\sum_{i} w_j^{(i)} \left( -\boldsymbol{\Sigma}_j + \mathbf{d}_{ij}\mathbf{d}_{ij}^\top \right) &= 0 \\[0.4em]
\boldsymbol{\Sigma}_j \sum_{i} w_j^{(i)} &= \sum_{i} w_j^{(i)}\, \mathbf{d}_{ij}\mathbf{d}_{ij}^\top \\[0.4em]
\therefore\ \boldsymbol{\Sigma}_j &:= \frac{\sum_{i=1}^{m} w_j^{(i)} (\mathbf{x}^{(i)} - \boldsymbol{\mu}_j)(\mathbf{x}^{(i)} - \boldsymbol{\mu}_j)^\top}{\sum_{i=1}^{m} w_j^{(i)}}
\end{aligned}
```

### $\phi_j$에 대한 미분

$\boldsymbol{\phi}$에는 $\sum_j \phi_j = 1$이라는 제약이 있으므로 [라그랑주 승수법](../라그랑주%20승수법.md)을 사용한다.

```math
\mathcal{L}(\boldsymbol{\phi}, \beta) = \sum_{i=1}^{m} \sum_{j=1}^{k} w_j^{(i)} \log \phi_j + \beta \left( \sum_{j=1}^{k} \phi_j - 1 \right)
```

```math
\frac{\partial \mathcal{L}}{\partial \phi_j} = \sum_{i=1}^{m} \frac{w_j^{(i)}}{\phi_j} + \beta = 0
\;\Rightarrow\;
\phi_j = -\frac{1}{\beta} \sum_{i=1}^{m} w_j^{(i)}
```

제약식에 대입하고, $\sum_j w_j^{(i)} = 1$임을 이용한다.

```math
1 = \sum_{j} \phi_j = -\frac{1}{\beta} \sum_{i=1}^{m} \sum_{j=1}^{k} w_j^{(i)} = -\frac{m}{\beta}
\;\Rightarrow\;
\beta = -m
```

```math
\therefore\ \phi_j := \frac{1}{m} \sum_{i=1}^{m} w_j^{(i)}
```

### 정리

```math
\begin{aligned}
\phi_j &:= \frac{1}{m} \sum_{i=1}^{m} w_j^{(i)} \\[0.6em]
\boldsymbol{\mu}_j &:= \frac{\sum_{i=1}^{m} w_j^{(i)}\, \mathbf{x}^{(i)}}{\sum_{i=1}^{m} w_j^{(i)}} \\[0.6em]
\boldsymbol{\Sigma}_j &:= \frac{\sum_{i=1}^{m} w_j^{(i)} (\mathbf{x}^{(i)} - \boldsymbol{\mu}_j)(\mathbf{x}^{(i)} - \boldsymbol{\mu}_j)^\top}{\sum_{i=1}^{m} w_j^{(i)}}
\end{aligned}
```

초기화 식에서 $\mathbb{1}\{z^{(i)}=j\}$를 $w_j^{(i)}$로 바꾼 것과 같은 형태다. 초기화는 $z$를 확실히 안다고 치고(0 또는 1) 계산한 것이고, M-Step은 $z$를 확률로만 안다고 치고(0~1) 같은 계산을 한 것이다.

이로써 모든 최적해까지 도출하는 데 성공했다. 위에서 찾은 최적해로 다시 E-Step을 진행하고, 다시 M-Step을 진행하며 반복하면 로그우도는 매 반복마다 감소하지 않고 수렴한다. 다만, 로그우도는 볼록 함수가 아니므로 국소 최적해에 갇힐 수 있다. 따라서 초기값을 다양하게 설정해 여러 번 실행한 뒤 로그우도 값을 비교해 가장 높은 결과를 고르는 방법을 사용할 수 있다.