---
title: "VAE"
date: 2026-12-14
---

# EM 알고리즘의 한계

[EM 알고리즘](EM%20알고리즘.md)은 여러 분포에서 나온 데이터가 섞여 있을 때, 데이터의 출처(잠재 변수)와 각 분포를 함께 찾아내는 알고리즘이다. E-Step에서 사후 확률을 정확히 계산해 [젠슨 부등식](../미적분/젠슨%20부등식.md)의 등호를 맞추고, M-Step에서 닫힌 해로 파라미터를 갱신하며 반복 최적화한다.

이 절차가 깔끔하게 돌아가는 이유는 잠재 변수가 $k$개 중 하나를 고르는 카테고리컬 변수이기 때문이다. 사후 확률의 분모가 $k$개 항의 합이므로 계산할 수 있다. 그런데 잠재 변수가 **연속형 벡터**이고, 잠재 변수와 데이터의 관계가 신경망처럼 복잡하다면 합이 적분이 되어 사후 확률을 계산할 수 없다. E-Step부터 막히는 것이다.

# AE의 한계

오토인코더는 원래 데이터를 복구하는 과정에서 학습하는 모델이다. 그런데 오토인코더는 데이터를 잠재 공간의 **하나의 점**으로 다루다 보니, 잠재 공간 전체로 보면 빈 구멍이 많이 생긴다. 구멍에 해당하는 잠재 벡터를 디코더에 넣으면 쓰레기 결과물이 나올 수밖에 없다. 즉, 새로운 데이터를 생성할 수 없다.

점으로 다루는 데서 오는 문제가 하나 더 있다. 클릭이 2개뿐인 유저와 200개인 유저가 똑같이 점 하나로 표현된다. 근거가 부족한 유저의 취향도 "정확히 여기"라고 확신해 버리므로 과적합되기 쉽다.

# 둘을 섞는다면?

AE의 두 한계는 같은 해결책으로 수렴한다. 데이터를 점으로 찍는 대신, **그 데이터를 만들었을 법한 잠재 변수의 분포**에 관심을 가지면 된다. 분포는 구멍 없이 공간을 채울 수 있으니 생성이 가능해지고, 분포의 폭으로 "얼마나 확신하는지"까지 표현할 수 있다.

EM 알고리즘의 한계는 반대 방향에서 풀린다. 계산할 수 없는 사후 확률을 AE의 인코더 신경망으로 **근사**하면 된다. 데이터마다 사후 확률을 따로 구하는 대신, 하나의 신경망이 어떤 데이터든 받아서 곧바로 근사 사후 분포를 출력한다.

AE와 EM 알고리즘의 관계는 다음 표로 정리된다.

| | 잠재 변수를 점으로 확정 | 잠재 변수를 분포로 다룸 |
| --- | --- | --- |
| 카테고리컬 잠재 변수 | K-means | GMM (EM 알고리즘) |
| 연속형 잠재 변수 | AE | VAE |

AE에서 VAE로 가는 것은 K-means에서 GMM으로 가는 것과 같은 방향의 확장이다.

# VAE (Variational Autoencoder)

## 생성 과정의 가정

VAE는 데이터가 다음 두 단계를 거쳐 만들어졌다고 가정한다. 추천 시스템으로 생각하면 $\mathbf{z}$는 유저의 취향, $\mathbf{x}$는 그 유저의 클릭 벡터이다.

```math
\begin{aligned}
\mathbf{z} &\sim P(\mathbf{z}) = \mathcal{N}(\mathbf{0}, \mathbf{I}) \\[0.4em]
\mathbf{x} &\sim P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})
\end{aligned}
```

먼저 취향이 정해지고, 그 취향에 따라 클릭이 생긴다. 유저마다 자기 $\mathbf{z}$가 하나씩 있고, 모든 유저의 $\mathbf{z}$는 같은 $k$차원 공간 안에서 서로 다른 위치를 차지한다.

취향을 카테고리컬로 두지 않는 이유는, 취향이 "액션파 / 로맨스파"처럼 딱 나뉘지 않고 여러 축의 **정도**가 섞여 있기 때문이다. 공포와 로맨스를 둘 다 좋아하는 유저를 카테고리컬로 표현하려면 조합마다 유형이 필요하지만, 연속형 벡터라면 두 축의 값만 높이면 된다. MF의 유저 벡터가 연속형인 것과 같은 발상이다.

사전 분포를 표준정규분포로 두는 이유는 다음과 같다.

- 복잡한 구조는 비선형 디코더가 떠안으므로, 사전 분포는 단순해도 표현력을 잃지 않는다.
- 평균과 분산을 다른 값으로 두어도 디코더의 첫 선형층이 흡수하므로, 평균 $\mathbf{0}$과 공분산 $\mathbf{I}$면 충분하다.
- 인코더가 만드는 분포도 가우시안이면 KL Divergence가 닫힌 형태로 계산된다.

디코더는 신경망이다. 신경망 자체는 결정론적이지만, 데이터를 직접 뱉는 것이 아니라 데이터가 따를 **분포의 파라미터**를 뱉는다. GMM에서 $z = j$이면 표에서 $j$번째 평균과 공분산을 찾던 것을, 잠재 변수가 연속형이 되면서 표 대신 함수로 바꾼 것이다. 확률성은 그 분포에서 샘플링할 때 생긴다.

## 흐름

인코더는 $\mathbf{x}$를 받아 가우시안을 정하는 평균 벡터 $\boldsymbol{\mu}$와 표준편차 벡터 $\boldsymbol{\sigma}$를 출력한다. 축끼리 독립이라고 가정하므로 공분산은 대각 행렬이다. 이 분포는 **이 클릭을 봤을 때 추측할 수 있는 취향의 범위**, 즉 근사 사후 분포이다.

```math
\mathbf{x} \rightarrow \text{Encoder}_{\phi} \rightarrow (\boldsymbol{\mu}, \boldsymbol{\sigma}) \rightarrow q_{\phi}(\mathbf{z} \mid \mathbf{x}) = \mathcal{N}\big(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)\big)
```

인코더 자체는 결정론적이다. 같은 $\mathbf{x}$를 넣으면 항상 같은 평균과 표준편차가 나온다. 랜덤성은 그다음, 이 분포에서 $\mathbf{z}$를 하나 뽑을 때만 생긴다. $\mathbf{z}$는 진짜 취향이 아니라 **가능한 취향 후보 중 하나**이다. 평균 $\boldsymbol{\mu}$도 $\mathbf{z}$와 같은 공간의 점이므로, 가장 대표적인 취향이라고 볼 수 있다.

```math
\mathbf{x} \rightarrow \text{Encoder}_{\phi} \rightarrow (\boldsymbol{\mu}, \boldsymbol{\sigma}) \rightarrow \mathbf{z} \sim q_{\phi}(\mathbf{z} \mid \mathbf{x}) \rightarrow \text{Decoder}_{\theta} \rightarrow f_{\theta}(\mathbf{z}) \rightarrow \text{Error}
```

뽑은 $\mathbf{z}$를 디코더에 통과시켜 원래 $\mathbf{x}$를 복구하고, 실제 데이터와의 오차를 계산한다. 매 스텝 다른 $\mathbf{z}$가 뽑히므로, 디코더는 분포 안의 어떤 취향 후보에서도 $\mathbf{x}$를 잘 복구하도록 학습된다.

| | 의미 | 같은 $\mathbf{x}$에 대해 |
| --- | --- | --- |
| $\boldsymbol{\mu}$ | 취향 분포의 중심 | 고정 |
| $\boldsymbol{\sigma}$ | 취향 분포의 폭, 축별 불확실성 | 고정 |
| $\mathbf{z}$ | 분포에서 뽑은 취향 후보 하나 | 매번 다름 |

# ELBO

## 목적 함수

흐름을 봤으니 무엇을 최적화하는지 보자. 생성 모델의 목표는 관측된 데이터가 나올 확률을 최대화하는 것이다. EM 알고리즘과 같은 목적 함수에서 출발한다.

```math
l(\boldsymbol{\theta}) = \sum_{i=1}^{m} \log P(\mathbf{x}^{(i)}; \boldsymbol{\theta})
```

$P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})$는 취향을 안다고 칠 때의 확률이라 디코더로 바로 계산된다. 하지만 우리는 데이터가 어떤 취향에서 나왔는지 모르므로, 가능한 모든 $\mathbf{z}$에 대해 주변화해야 한다. 잠재 변수가 연속형이므로 EM 알고리즘의 시그마가 적분으로 바뀐다.

```math
\begin{aligned}
\text{GMM:}\quad l(\boldsymbol{\theta}) &= \sum_{i=1}^{m} \log \sum_{j=1}^{k} P(\mathbf{x}^{(i)} \mid z^{(i)}=j; \boldsymbol{\theta})\, P(z^{(i)}=j; \boldsymbol{\theta}) \\[0.6em]
\text{VAE:}\quad l(\boldsymbol{\theta}) &= \sum_{i=1}^{m} \log \int P(\mathbf{x}^{(i)} \mid \mathbf{z}^{(i)}; \boldsymbol{\theta})\, P(\mathbf{z}^{(i)})\, d\mathbf{z}^{(i)}
\end{aligned}
```

VAE의 사전 분포는 $\mathcal{N}(\mathbf{0}, \mathbf{I})$로 고정이므로 학습 파라미터가 없다. GMM에서는 각 분포의 비율이 학습되므로 파라미터에 포함되었던 것과 다르다.

모든 $\mathbf{z}$에 대해 신경망을 돌려야 하므로 이 적분은 계산할 수 없다. 랜덤하게 $\mathbf{z}$를 몇 개 뽑아 평균 내는 방법도 있지만, 공포 영화만 본 유저에게 로맨스 취향을 뽑으면 우도가 거의 0이 되어 샘플 대부분이 낭비된다. 데이터에 맞는 $\mathbf{z}$만 골라 뽑아야 한다.

## EM 알고리즘을 따라가면

EM 알고리즘과 똑같이 임의의 분포 $Q_i$를 곱하고 나눈 뒤 젠슨 부등식을 적용하자. 젠슨 부등식은 적분에서도 그대로 성립한다.

```math
\begin{aligned}
\log P(\mathbf{x}^{(i)}; \boldsymbol{\theta})
&= \log \int Q_i(\mathbf{z}) \frac{P(\mathbf{x}^{(i)} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{Q_i(\mathbf{z})}\, d\mathbf{z} \\[0.6em]
&= \log \mathbb{E}_{\mathbf{z} \sim Q_i} \left[ \frac{P(\mathbf{x}^{(i)} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{Q_i(\mathbf{z})} \right] \\[0.6em]
&\ge \mathbb{E}_{\mathbf{z} \sim Q_i} \left[ \log \frac{P(\mathbf{x}^{(i)} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{Q_i(\mathbf{z})} \right] = \text{ELBO}
\end{aligned}
```

[EM 알고리즘](EM%20알고리즘.md)에서 보였듯이 등호는 $Q_i$가 사후 분포일 때 성립한다.

```math
Q_i(\mathbf{z}) = \frac{P(\mathbf{x}^{(i)} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{\int P(\mathbf{x}^{(i)} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})\, d\mathbf{z}} = \frac{P(\mathbf{x}^{(i)} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{P(\mathbf{x}^{(i)}; \boldsymbol{\theta})} = P(\mathbf{z} \mid \mathbf{x}^{(i)}; \boldsymbol{\theta})
```

그런데 분모가 바로 계산할 수 없다던 $P(\mathbf{x}^{(i)}; \boldsymbol{\theta})$이다. 처음 문제로 되돌아온 것이다. 연속형 잠재 변수에서는 E-Step의 정답을 계산할 수 없다.

## 사후 분포를 근사하자

VAE는 여기서 AE의 방식을 가져온다. 계산할 수 없다면 근사하면 된다. 인코더 신경망이 출력하는 가우시안으로 사후 분포를 근사한다.

```math
q_{\phi}(\mathbf{z} \mid \mathbf{x}) \approx P(\mathbf{z} \mid \mathbf{x}; \boldsymbol{\theta})
```

인코더가 분포 자체가 아니라 파라미터를 뱉는 이유는 단순하다. 근사하려는 대상이 분포인데, 연속 공간 위의 분포는 모든 점마다 밀도가 붙은 함수라서 신경망이 그대로 출력할 수 없다. 그래서 분포의 모양(가우시안)은 미리 정해 두고, 모양을 결정하는 평균과 표준편차만 출력한다. 대가도 있다. 실제 사후 분포가 가우시안이 아니라면 근사 분포는 완벽하게 따라갈 수 없다.

근사 분포를 쓰면 젠슨 부등식의 차이(gap)가 남는다. 사후 분포를 이용해 로그 우도를 다시 쓰면, 이 차이가 정확히 근사 분포와 실제 사후 분포의 KL Divergence임을 알 수 있다.

```math
\begin{aligned}
\log P(\mathbf{x}; \boldsymbol{\theta})
&= \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log P(\mathbf{x}; \boldsymbol{\theta}) \right] \\[0.6em]
&= \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log \frac{P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{P(\mathbf{z} \mid \mathbf{x}; \boldsymbol{\theta})} \right] \\[0.6em]
&= \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log \frac{P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{q_{\phi}(\mathbf{z} \mid \mathbf{x})} \right] + \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log \frac{q_{\phi}(\mathbf{z} \mid \mathbf{x})}{P(\mathbf{z} \mid \mathbf{x}; \boldsymbol{\theta})} \right] \\[0.6em]
&= \text{ELBO}(\boldsymbol{\theta}, \boldsymbol{\phi}) + D_{KL}\big(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \,\Vert\, P(\mathbf{z} \mid \mathbf{x}; \boldsymbol{\theta})\big)
\end{aligned}
```

첫 줄은 로그 우도가 $\mathbf{z}$와 무관해서 성립하고, 둘째 줄은 베이즈 정리, 셋째 줄은 $q_{\phi}$를 곱하고 나눈 것이다. gap은 계산할 수 없지만 [KL Divergence](KL%20Divergence.md)이므로 항상 0 이상이다. 그래서 ELBO는 근사 분포를 어떻게 잡든 언제나 하한이고, ELBO를 올리는 것은 안전하다.

근사 분포를 기준으로 볼 때 로그 우도는 고정된 값이므로, ELBO를 $\boldsymbol{\phi}$에 대해 최대화하는 것만으로 gap을 줄일 수 있다. 사후 분포를 한 번도 계산하지 않고도 근사 분포가 사후 분포를 닮아 가는 것이다. 한편 ELBO를 $\boldsymbol{\theta}$에 대해 최대화하면 하한이 올라가므로 로그 우도도 간접적으로 커진다.

EM 알고리즘은 E-Step(gap을 0으로 만들기)과 M-Step(파라미터 최적화)을 번갈아 수행했다. VAE는 사후 분포를 정확히 구할 수 없으므로, **하나의 ELBO를 두 신경망의 파라미터에 대해 동시에 경사 상승법으로 최대화**하여 두 효과를 한 번에 얻는다.

```math
\max_{\boldsymbol{\theta}, \boldsymbol{\phi}} \; \sum_{i=1}^{m} \text{ELBO}^{(i)}(\boldsymbol{\theta}, \boldsymbol{\phi})
```

## ELBO 풀어 쓰기

ELBO를 원래 형태 그대로는 계산하기 어렵다. 결합 확률을 쪼개면 계산 가능한 두 덩어리로 나뉜다.

```math
\begin{aligned}
\text{ELBO}
&= \mathbb{E}_{\mathbf{z} \sim q_{\phi}(\mathbf{z} \mid \mathbf{x})} \left[ \log \frac{P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})\, P(\mathbf{z})}{q_{\phi}(\mathbf{z} \mid \mathbf{x})} \right] \\[0.6em]
&= \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) \right] + \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log \frac{P(\mathbf{z})}{q_{\phi}(\mathbf{z} \mid \mathbf{x})} \right] \\[0.6em]
&= \underbrace{\mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) \right]}_{\text{재구성 항}} - \underbrace{D_{KL}\big(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \,\Vert\, P(\mathbf{z})\big)}_{\text{KL 항}}
\end{aligned}
```

주의할 점이 있다. KL Divergence가 두 번 등장하는데 서로 다르다.

- ELBO 안의 KL 항: 근사 분포와 **사전 분포** $\mathcal{N}(\mathbf{0}, \mathbf{I})$의 거리이다. 닫힌 형태로 계산된다.
- gap: 근사 분포와 **실제 사후 분포**의 거리이다. 계산할 수 없다.

두 항은 서로 다른 압력을 준다.

**재구성 항**은 인코더가 뽑아낸 취향 분포에서 $\mathbf{z}$를 뽑고, 그 $\mathbf{z}$로 원본을 얼마나 잘 복구하는지를 최대화한다. 디코더를 학습시킬 뿐 아니라, 재구성이 잘 되는 위치에 분포를 두도록 인코더도 함께 학습시킨다. 이 항만 있다면 표준편차가 0으로 줄어 분포가 점으로 쪼그라들고, 결국 평범한 AE가 된다.

**KL 항**은 각 유저의 취향 분포가 표준정규분포에서 너무 튀지 않도록 잡아 주는 울타리이자 규제이다. 분포들이 원점 근처에 빽빽하게 모이므로 잠재 공간에 구멍이 사라진다. 하지만 이 항만 있다면 모든 유저가 똑같은 표준정규분포를 갖게 되어 $\mathbf{z}$가 $\mathbf{x}$를 무시한다.

두 항의 균형점은 데이터가 얼마나 많은지로 정해진다. 클릭이 많은 유저는 재구성 항이 이겨 좁은 분포가 되고, 클릭이 적은 유저는 KL 항이 이겨 넓은 분포로 남는다. 사후 분포가 우도와 사전 분포의 곱에 비례한다는 점을 떠올리면, 재구성 항은 우도 쪽을, KL 항은 사전 분포 쪽을 맡아 함께 근사 분포를 사후 분포의 모양으로 맞춰 가는 셈이다.

# 최적화

## 두 항 계산하기

ELBO의 두 항은 모두 기댓값, 즉 적분이다. 적분 구간은 공식상 잠재 공간 전체이지만 직접 적분하지 않는다.

**KL 항**은 두 분포가 모두 가우시안이므로 적분을 미리 손으로 풀어 둘 수 있다.

```math
D_{KL}\Big(\mathcal{N}\big(\boldsymbol{\mu}, \text{diag}(\boldsymbol{\sigma}^2)\big) \,\Big\Vert\, \mathcal{N}(\mathbf{0}, \mathbf{I})\Big) = \frac{1}{2} \sum_{j} \left( \mu_j^2 + \sigma_j^2 - 1 - \ln \sigma_j^2 \right)
```

평균이 0에서 멀어지거나 표준편차가 1에서 멀어질수록 커진다.

**재구성 항**은 디코더가 신경망이라 손으로 풀 수 없다. 대신 근사 분포에서 샘플을 뽑아 평균 내는 몬테카를로 근사를 쓰고, 보통 샘플 하나로 충분하다.

```math
\mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) \right] \approx \frac{1}{L} \sum_{l=1}^{L} \log P(\mathbf{x} \mid \mathbf{z}^{(l)}; \boldsymbol{\theta}), \qquad \mathbf{z}^{(l)} \sim q_{\phi}(\mathbf{z} \mid \mathbf{x})
```

근사 분포에서 뽑으면 샘플이 분포의 질량이 있는 곳에 자동으로 몰린다. 구간을 따로 정하지 않아도 의미 있는 영역만 평가하는 셈이고, 사전 분포 대신 인코더를 도입한 이유가 바로 이것이다. 샘플 하나는 노이즈가 크지만, 수많은 스텝과 데이터에 걸쳐 SGD가 평균을 내 준다.

## 디코더 가정

일반적인 VAE는 디코더 분포를 평균이 $f_{\theta}(\mathbf{z})$, 공분산이 $\mathbf{I}$인 정규분포로 가정한다. 쉽게 말해 취향을 디코더에 통과시킨 것이 $\mathbf{x}$일 것이라고 기대하는 것이 AE이고, 여기에 백색 노이즈가 섞여 있다고 가정하는 것이다.

```math
\begin{aligned}
P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) &= \mathcal{N}\big(f_{\theta}(\mathbf{z}), \mathbf{I}\big) = \frac{1}{(2\pi)^{d/2}} \exp\left( -\frac{1}{2} \Vert \mathbf{x} - f_{\theta}(\mathbf{z}) \Vert_2^2 \right) \\[0.6em]
\log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) &= -\frac{1}{2} \Vert \mathbf{x} - f_{\theta}(\mathbf{z}) \Vert_2^2 + \text{const}
\end{aligned}
```

즉 재구성 항을 최대화하는 것은 제곱 오차를 최소화하는 것과 같다. 추천 시스템의 MultVAE는 이 자리에 다항분포를 쓰는데, 뒤에서 다룬다.

## 미분할 것은 네 칸뿐이다

최적화할 변수는 인코더 가중치 $\boldsymbol{\phi}$와 디코더 가중치 $\boldsymbol{\theta}$뿐이다. 평균, 표준편차, $\mathbf{z}$는 학습 변수가 아니라 매번 계산되는 중간값이다. 미분할 조합은 두 항과 두 파라미터의 네 칸이다.

| | $\boldsymbol{\theta}$ (디코더) | $\boldsymbol{\phi}$ (인코더) |
| --- | --- | --- |
| 재구성 항 | ① 쉬움 | ③ 재매개화 필요 |
| KL 항 | ② 0 | ④ 닫힌 해 |

### 준비: 이름 붙이기

디코더 출력과 그 [야코비안](../미적분/야코비안%20행렬.md)에 이름을 붙인다.

```math
\hat{\mathbf{x}} = f_{\theta}(\mathbf{z}), \qquad J_{\theta} = \frac{\partial f_{\theta}(\mathbf{z})}{\partial \boldsymbol{\theta}}, \qquad J_{z} = \frac{\partial f_{\theta}(\mathbf{z})}{\partial \mathbf{z}}
```

가우시안 디코더의 로그 우도를 디코더 출력으로 미분하면 오차가 나온다. 이 오차가 $\mathbf{z}$까지 역전파된 값을 $\mathbf{g}_z$라 하자.

```math
\frac{\partial \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})}{\partial \hat{\mathbf{x}}} = \mathbf{x} - \hat{\mathbf{x}}, \qquad \mathbf{g}_z = \frac{\partial \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta})}{\partial \mathbf{z}} = J_{z}^{\top} (\mathbf{x} - \hat{\mathbf{x}})
```

### ① 재구성 항과 디코더

기댓값을 취하는 분포 $q_{\phi}$에 $\boldsymbol{\theta}$가 없으므로, 미분을 기댓값 안으로 넣을 수 있다. 기댓값은 샘플 하나로 근사한다.

```math
\nabla_{\theta} \, \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) \right] = \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \nabla_{\theta} \log P(\mathbf{x} \mid \mathbf{z}; \boldsymbol{\theta}) \right] \approx J_{\theta}^{\top} (\mathbf{x} - \hat{\mathbf{x}})
```

### ② KL 항과 디코더

KL 항에는 $\boldsymbol{\theta}$가 없다.

```math
\nabla_{\theta} \, D_{KL}\big(q_{\phi}(\mathbf{z} \mid \mathbf{x}) \,\Vert\, P(\mathbf{z})\big) = 0
```

### ③ 재구성 항과 인코더

이번에는 기댓값을 취하는 분포 자체가 $\boldsymbol{\phi}$에 의존하므로, 미분을 안으로 넣을 수 없다. 로그 우도 안에는 $\boldsymbol{\phi}$가 없고, $\boldsymbol{\phi}$는 오직 "$\mathbf{z}$를 어디서 뽑느냐"에만 영향을 준다. 그런데 샘플링 연산은 미분할 수 없으므로 [그래디언트](../미적분/그래디언트.md)가 끊긴다.

```math
\nabla_{\phi} \, \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ f(\mathbf{z}) \right] \neq \mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ \nabla_{\phi} f(\mathbf{z}) \right]
```

그래서 **재매개화 트릭**(Reparameterization Trick)으로 같은 샘플링을 다르게 쓴다. 랜덤성을 $\boldsymbol{\phi}$와 무관한 $\boldsymbol{\epsilon}$으로 옮기는 것이다.

```math
\begin{aligned}
\mathbf{z} &= \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \\[0.6em]
\mathbb{E}_{\mathbf{z} \sim q_{\phi}} \left[ f(\mathbf{z}) \right] &= \mathbb{E}_{\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})} \left[ f(\boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}) \right]
\end{aligned}
```

분포는 그대로이고 쓰는 방식만 바뀌었다. 이제 기댓값을 취하는 분포에 $\boldsymbol{\phi}$가 없으므로 연쇄법칙을 쓸 수 있다. $\boldsymbol{\epsilon}$을 먼저 뽑아 고정하면 $\mathbf{z}$를 평균으로 미분한 값은 1, 표준편차로 미분한 값은 $\boldsymbol{\epsilon}$이다.

```math
\frac{\partial \mathbf{z}}{\partial \boldsymbol{\mu}} = 1, \qquad \frac{\partial \mathbf{z}}{\partial \boldsymbol{\sigma}} = \boldsymbol{\epsilon} \qquad \Rightarrow \qquad \frac{\partial \, (\text{재구성 항})}{\partial \boldsymbol{\mu}} = \mathbf{g}_z, \qquad \frac{\partial \, (\text{재구성 항})}{\partial \boldsymbol{\sigma}} = \mathbf{g}_z \odot \boldsymbol{\epsilon}
```

코드로 보면 랜덤은 인코더 출력 직후, 디코더 입력 직전의 한 줄에서만 생긴다. 추론할 때는 샘플링하지 않고 평균을 그대로 쓴다.

```python
mu, logvar = encoder(x)
std = torch.exp(0.5 * logvar)
if training:
    z = mu + std * torch.randn_like(std)   # 유일한 랜덤
else:
    z = mu
x_hat = decoder(z)
```

실제 구현에서는 표준편차가 음수가 되지 않도록 인코더가 로그 분산을 출력하는 경우가 많다. 미분 식의 모양만 조금 바뀌고 원리는 같다.

### ④ KL 항과 인코더

닫힌 형태를 그대로 미분한다.

```math
\frac{\partial D_{KL}}{\partial \mu_j} = \mu_j, \qquad \frac{\partial D_{KL}}{\partial \sigma_j} = \sigma_j - \frac{1}{\sigma_j}
```

### 합치기

디코더는 ①만 남는다.

```math
\nabla_{\theta} \text{ELBO} \approx J_{\theta}^{\top} (\mathbf{x} - \hat{\mathbf{x}})
```

인코더는 ③에서 ④를 빼 평균과 표준편차에 대해 정리한 뒤, 연쇄법칙으로 인코더 가중치까지 내려간다.

```math
\begin{aligned}
\frac{\partial \, \text{ELBO}}{\partial \boldsymbol{\mu}} &= \mathbf{g}_z - \boldsymbol{\mu}, \qquad \frac{\partial \, \text{ELBO}}{\partial \boldsymbol{\sigma}} = \mathbf{g}_z \odot \boldsymbol{\epsilon} - \left( \boldsymbol{\sigma} - \frac{1}{\boldsymbol{\sigma}} \right) \\[0.6em]
\nabla_{\phi} \text{ELBO} &= \left( \frac{\partial \boldsymbol{\mu}}{\partial \boldsymbol{\phi}} \right)^{\top} \frac{\partial \, \text{ELBO}}{\partial \boldsymbol{\mu}} + \left( \frac{\partial \boldsymbol{\sigma}}{\partial \boldsymbol{\phi}} \right)^{\top} \frac{\partial \, \text{ELBO}}{\partial \boldsymbol{\sigma}}
\end{aligned}
```

두 그래디언트를 한 번의 역전파로 구해 동시에 업데이트한다.

```math
\boldsymbol{\theta} \leftarrow \boldsymbol{\theta} + \eta \, \nabla_{\theta} \text{ELBO}, \qquad \boldsymbol{\phi} \leftarrow \boldsymbol{\phi} + \eta \, \nabla_{\phi} \text{ELBO}
```

각 항을 해석하면 앞에서 말로 설명한 줄다리기가 그대로 식으로 나온다.

- 디코더는 재구성 오차를 줄이는 방향으로 움직인다.
- 평균: 재구성 항은 재현이 잘 되는 위치로 끌고, KL 항은 원점으로 당긴다.
- 표준편차: 재구성 항은 흔들림이 손해면 줄이려 하고, KL 항은 1로 당긴다. 1보다 작으면 키우고, 크면 줄인다.
- 재매개화가 필요한 곳은 네 칸 중 ③ 하나뿐이다.

# 데이터 생성

학습이 끝나면 인코더는 필요 없다. 표준정규분포에서 $\mathbf{z}$를 뽑아 디코더에 넣으면 새로운 데이터가 나온다. 생성 과정의 가정을 학습한 파라미터로 그대로 실행하는 것이다. KL 항 덕분에 분포들이 원점 근처를 구멍 없이 채우고 있으므로, 아무 $\mathbf{z}$나 뽑아도 그럴듯한 출력이 나온다.

얼굴 이미지로 학습하면 $\mathbf{z}$의 각 축이 웃는 정도, 고개 방향처럼 해석 가능한 요인을 맡는 경향도 있다. 사전 분포의 공분산이 $\mathbf{I}$, 즉 축끼리 독립이라서 생기는 효과이다. 다만 생성 품질은 GAN이나 Diffusion 모델보다 흐릿하다.

# 추천 시스템에서의 VAE: MultVAE

MultVAE(Liang et al., 2018)는 VAE를 암묵적 피드백 추천에 맞게 바꾼 모델이다. 구조는 VAE 그대로이고, 세 가지가 바뀐다.

## 다항분포 디코더

유저 $u$의 클릭 수를 $N_u$라 할 때, 생성 과정을 다음과 같이 가정한다.

```math
\begin{aligned}
\mathbf{z}_u &\sim \mathcal{N}(\mathbf{0}, \mathbf{I}_k) \\[0.4em]
\boldsymbol{\pi}(\mathbf{z}_u) &= \text{softmax}\big(f_{\theta}(\mathbf{z}_u)\big) \\[0.4em]
\mathbf{x}_u &\sim \text{Mult}\big(N_u, \boldsymbol{\pi}(\mathbf{z}_u)\big)
\end{aligned}
```

디코더는 아이템마다 점수를 내고, 소프트맥스로 합이 1인 클릭 확률을 만든다. 상수를 버리면 로그 우도는 클릭한 아이템의 로그 확률의 합이다.

```math
\log P(\mathbf{x}_u \mid \mathbf{z}_u; \boldsymbol{\theta}) = \sum_{i} x_{ui} \log \pi_i(\mathbf{z}_u)
```

확률의 합이 1이므로 아이템들이 **하나의 확률 예산을 두고 경쟁**한다. 한 아이템의 확률이 오르면 다른 아이템은 내려가므로 자연스럽게 랭킹을 학습한다. CDAE가 시그모이드로 아이템마다 0/1을 따로 판단하던 것과 다르다.

점수 $\mathbf{s} = f_{\theta}(\mathbf{z}_u)$로 미분하면 깔끔한 형태가 나온다.

```math
\frac{\partial \log P}{\partial s_k} = \sum_{i} x_{ui} (\delta_{ik} - \pi_k) = x_{uk} - N_u \pi_k
```

"실제 클릭에서 모델이 예상한 클릭 수를 뺀 값"이다. 클릭했는데 확률이 작으면 점수를 올리고, 클릭하지 않았는데 확률을 많이 가져갔으면 점수를 내린다. 가우시안 디코더의 $\mathbf{x} - \hat{\mathbf{x}}$ 자리에 이 값이 들어갈 뿐, 나머지 역전파는 같다.

## β로 KL 항 약화

KL 항 앞에 가중치를 붙인다.

```math
\mathcal{L}_{\beta}(\mathbf{x}_u) = -\sum_{i} x_{ui} \log \pi_i(\mathbf{z}_u) + \beta \cdot D_{KL}\big(q_{\phi}(\mathbf{z}_u \mid \mathbf{x}_u) \,\Vert\, P(\mathbf{z}_u)\big)
```

$\beta < 1$이면 표준정규분포로 끌어당기는 힘이 약해져, $\mathbf{z}$에 유저 고유의 취향이 더 많이 남는다. 새로운 유저를 생성하는 능력은 떨어지지만 추천에서는 생성이 필요 없으므로 손해가 아니다. 학습은 $\beta = 0$에서 시작해 1까지 서서히 올리면서(Annealing) 검증 성능이 가장 좋은 지점의 값을 쓴다. 강의 예시에서는 0.2였다.

## 추천

추천할 때는 샘플링하지 않고 평균만 쓴다. 클릭 벡터를 인코더에 넣어 평균을 얻고, 디코더와 소프트맥스를 통과시킨 뒤 **유저가 아직 클릭하지 않은 아이템**을 확률이 높은 순서로 제공한다.

```math
\mathbf{x}_u \rightarrow \text{Encoder}_{\phi} \rightarrow \boldsymbol{\mu}(\mathbf{x}_u) \rightarrow \text{Decoder}_{\theta} \rightarrow \boldsymbol{\pi} \rightarrow \text{Top-}N
```

예를 들어 $\mathbf{x}_u = (1, 0, 1, 0, 0)$이고 $\boldsymbol{\pi} = (0.30, 0.25, 0.28, 0.05, 0.12)$라면, 이미 본 1번과 3번을 빼고 2번, 5번, 4번 순서로 추천한다.

새 유저가 와도 재학습 없이 순전파 한 번이면 추천할 수 있다. 그래서 평가도 학습에 쓰지 않은 유저(held-out users)로 한다. 논문의 구조는 아이템 수에서 600, 200을 거쳐 다시 600, 아이템 수로 돌아오는 MLP이고, 층 사이에 tanh를 쓴다. 입력 클릭에는 DAE처럼 드롭아웃도 건다.

## 왜 잘 되는가

| | AE 기반 (CDAE, Mult-DAE) | MultVAE |
| --- | --- | --- |
| 손실 | 아이템마다 0/1 판단 (CDAE) | 아이템이 확률 예산을 두고 경쟁 |
| 유저 표현 | 점 하나, 그대로 신뢰 | 분포, 클릭이 적으면 넓게 |
| 규제 | 가중치 L2 규제 | KL 항이 잠재 공간을 매끄럽게 |

가장 큰 이득은 **클릭이 적은 유저**에게서 나온다. 클릭이 2개인 유저는 분포가 넓어서, 학습 중 그 범위 안의 여러 취향 후보가 디코더에 들어간다. 디코더는 어느 후보가 와도 크게 틀리지 않도록 단련되므로, 2개의 클릭에 과적합하지 않는다. 테스트할 때는 평균만 쓰지만 효과는 학습 과정에서 이미 남아 있다. 반대로 클릭이 아주 많은 유저는 분포가 거의 점이 되므로, 논문에서도 Mult-DAE가 조금 더 나았다.

# 정리

| | AE | VAE |
| --- | --- | --- |
| 인코더 출력 | 벡터 하나 | 평균과 표준편차 |
| 잠재 표현 | 점 | 분포 |
| 학습 손실 | 재구성 | 재구성 + KL |
| 데이터 생성 | 불가 | 표준정규분포에서 뽑아 디코더에 통과 |

VAE의 흐름은 막힘과 해결의 연쇄로 정리된다.

1. 데이터의 로그 우도를 최대화하고 싶다.
2. 연속형 잠재 변수를 주변화해야 해서 적분을 계산할 수 없다.
3. 랜덤한 $\mathbf{z}$로 근사하면 대부분 우도가 0이라 쓸모없다.
4. 데이터에 맞는 $\mathbf{z}$를 사후 분포에서 뽑고 싶지만, 사후 분포도 로그 우도가 있어야 계산된다.
5. 인코더로 사후 분포를 근사하고, 하한인 ELBO를 두 신경망에 대해 동시에 최대화한다.
6. 재구성 항은 샘플링으로, KL 항은 닫힌 해로 계산하고, 재매개화 트릭으로 인코더까지 미분한다.
