---
title: "LoRA"
date: 2026-12-07
---

# LoRA(Low-Rank Adaptation)

대형언어모델(LLM)은 억 단위의 파라미터를 갖고 있다. 파라미터 규모가 100B라고 한다면, FP16기준으로 200GB가 필요하다. 문제는, 모델은 기업마다 파인튜닝(Fine-Tuning)이 필요한 상황도 있다는 점이다. 이러한 규모의 모델을 파인튜닝하기 위해서 전체 가중치를 다시 돌리는 것은 매우 부담이 크다. 기업마다 미묘하지만 분명히 다른 200GB 수준의 가중치 파일이 존재하는 셈이기 때문이다.

그렇다고 파인튜닝을 하지 않을 수도 없는데, 메모리와 시간, 연산량 등의 부담을 줄이면서도 성공적인 파인튜닝을 진행할 수 없을까? LoRA(Low-Rank Adaptation)은 이를 수학적 기법으로 해결한다.

# Truncated SVD

정방행렬이 아닌 일반적인 행렬이라도, [고윳값 분해](../../수학/선형대수/고윳값%20분해.md)를 응용한 [특이값 분해](../../수학/선형대수/특이값%20분해.md)(Singular Value Decomposition, SVD)를 진행할 수 있다. 결과는 다음과 같다.

```math
\mathbf{W} = \mathbf{U}_{(m \times m)} \mathbf{\Sigma}_{(m \times n)} \mathbf{V}_{(n \times n)}^{T}
```

또한 [Truncated SVD](../../수학/선형대수/Truncated%20SVD.md) 기법을 이용하면, 파라미터 규모를 크게 압축시키면서도 정보량 손실을 최소화할 수 있다. 결과는 다음과 같다.

```math
\mathbf{W} \approx \mathbf{U}_{(m \times k)} \mathbf{\Sigma}_{k} \mathbf{V}_{(k \times n)}^{T}
```

위와 같이 근사를 해주면, 파라미터 크기는 기존 $m^{2} + m \times n + n^{2}$ 에서 약 $k(m + n)$로 크게 줄어든다.

# Idea

연구원들은 파인튜닝시 Full-Tuning을 진행해야하는 문제를 해결하기 위해, 기존의 행렬과 튜닝 이후의 행렬의 오차인 $\Delta \mathbf{W}$를 분석해보았다. 이 오차 행렬에 SVD를 적용해보았더니, 수~수십 개의 특이값을 제외하고는 모두 0이라는 사실이 밝혀졌다. 즉, 튜닝 이후에 변화하는 정보는 아주 얇은 행렬로도 표현되는 것이었다. 이를 이용해, 다음과 같은 기법을 시도한다.

튜닝하고자 하는 대상 가중치 행렬 $\mathbf{W}_{(m \times n)}$ 옆에 $\mathbf{B}_{(n \times r)} \mathbf{A}_{(r \times m)}$ 어댑터를 붙인다. 순전파시 입력 데이터 $\mathbf{x}$는 기존 $\mathbf{W}$를 지나지만, 우회적으로 동시에 $\mathbf{B}_{(n \times r)} \mathbf{A}_{(r \times m)}$도 통과한다. 그 후, 기존 순전파 결과와 합해진다.

역전파 시, 기존 행렬은 얼린(Freeze) 상태로 기울기조차 계산하지 않는다. 이로 인해 메모리와 연산량 부담이 크게 낮아진다. 계산은 $\mathbf{B}_{(n \times r)} \mathbf{A}_{(r \times m)}$에 대한 역전파만 계산한다. 이 과정을 통해 LoRA 어댑터는 파인튜닝시 생기는 미세한 변화($\Delta \mathbf{W}$)를 매우 효율적으로 학습한다.

역전파는 다음과 같이 이루어진다.

```math
\begin{aligned}
\mathbf{x} &\rightarrow
\begin{cases}
\mathbf{W} \rightarrow \mathbf{W}^{T} \mathbf{x} \\
\mathbf{B} \mathbf{A} \rightarrow \mathbf{B} (\mathbf{A} \mathbf{x}) = \mathbf{B} \mathbf{z} = \mathbf{y}_{\text{lora}}
\end{cases}
\rightarrow \mathbf{h} = \mathbf{W}^{T} \mathbf{x} + \mathbf{y}_{\text{lora}} \\
\dfrac{\partial L}{\partial \mathbf{h}} &= \mathbf{g} \vphantom{\Big|} \\
\dfrac{\partial L}{\partial \mathbf{y}_{\text{lora}}} &= \mathbf{g} \quad (\because \text{Backward of addition}) \vphantom{\Big|} \\
\dfrac{\partial L}{\partial \mathbf{B}} &= \mathbf{g} (\mathbf{A} \mathbf{x})^{T} \rightarrow \dfrac{\alpha}{r}\mathbf{g} (\mathbf{A} \mathbf{x})^{T} \quad (\text{For scaling}) \vphantom{\Big|} \\
\dfrac{\partial L}{\partial \mathbf{z}} &= \dfrac{\alpha}{r} \mathbf{B}^{T} \mathbf{g} \vphantom{\Big|} \\
\dfrac{\partial L}{\partial \mathbf{A}} &= \left(\dfrac{\alpha}{r} \mathbf{B}^{T} \mathbf{g}\right) \mathbf{x}^{T} \vphantom{\Big|}
\end{aligned}
```

초기화는 $\mathbf{A}$를 난수로, $\mathbf{B}$를 0으로 시작한다. 그 이유는 다음과 같다.
1. 첫 스텝에서 $\mathbf{B}$가 영행렬이라면 출력은 원본 순전파와 같다. 만약 처음부터 LoRA 어댑터가 출력에 영향을 주면, 그 결과는 노이즈가 심각하게 끼게 된다.
2. $\mathbf{B}$가 영행렬이면 첫 스텝에서 $\mathbf{A}$의 역전파는 $\mathbf{0}$이지만 난수인 $\mathbf{A}$로 인해 $\mathbf{B}$의 역전파는 $\mathbf{0}$이 아니므로, $\mathbf{B}$의 학습이 정상적으로 시작되고 다음 스텝부터는 $\mathbf{A}$의 학습도 정상적으로 시작된다.

# 스케일링

역전파를 보면, 계수로 $\frac{\alpha}{r}$이 붙어있음을 알 수 있다. 이 계수는 무엇을 위해 존재할까?

만약 엔지니어가 더 높은 성능의 파인튜닝을 위해 LoRA 어댑터의 $r$값을 더 높여 병목 두께를 높였다고 해보자. 

```math
\begin{aligned}
&r=1, \ \text{output dim}=2: \quad
\mathbf{x} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad
\mathbf{B} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad
\mathbf{A} = \begin{bmatrix} 1 & 1 \end{bmatrix} \\
&\rightarrow \mathbf{y}_{\text{lora}}^{r=1} =
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
\begin{bmatrix} 1 & 1 \end{bmatrix}
\begin{bmatrix} 1 \\ 1 \end{bmatrix} =
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
\begin{bmatrix} 2 \end{bmatrix} =
\begin{bmatrix} 2 \\ 2 \end{bmatrix} \vphantom{\Bigg|} \\
&r=4, \ \text{output dim}=2: \quad
\mathbf{x} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad
\mathbf{B} =
\begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & 1 & 1 & 1
\end{bmatrix}, \quad
\mathbf{A} = 
\begin{bmatrix}
1 & 1 \\
1 & 1 \\
1 & 1 \\
1 & 1 
\end{bmatrix} \\
&\rightarrow \mathbf{y}_{\text{lora}}^{r=4} =
\begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & 1 & 1 & 1
\end{bmatrix}
\begin{bmatrix}
1 & 1 \\
1 & 1 \\
1 & 1 \\
1 & 1 
\end{bmatrix}
\begin{bmatrix} 1 \\ 1 \end{bmatrix} =
\begin{bmatrix}
1 & 1 & 1 & 1 \\
1 & 1 & 1 & 1
\end{bmatrix}
\begin{bmatrix}
2 \\ 2 \\ 2 \\ 2
\end{bmatrix} =
\begin{bmatrix} 8 \\ 8 \end{bmatrix}
\end{aligned}
```

$r$값을 1에서 4로 4배 높였더니, 순전파 벡터 또한 정확히 4배 증폭되었다. 역전파는 어떨까?

```math
\begin{aligned}
&\eta = 0.1, \quad \mathbf{g} = \begin{bmatrix} 1 \\ 1 \end{bmatrix} \vphantom{\Bigg|} \\
&r=1, \ \text{output dim}=2: \quad
\mathbf{x} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad
\mathbf{B} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad
\mathbf{A} = \begin{bmatrix} 1 & 1 \end{bmatrix} \\
&\rightarrow \dfrac{\partial L}{\partial \mathbf{B}} = \mathbf{g} (\mathbf{A} \mathbf{x})^{T}
= \begin{bmatrix} 1 \\ 1 \end{bmatrix}
\left( 
\begin{bmatrix} 1 & 1 \end{bmatrix}
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
\right)^{T}
= \begin{bmatrix} 1 \\ 1 \end{bmatrix}
\begin{bmatrix} 2 \end{bmatrix}
= \begin{bmatrix} 2 \\ 2 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \mathbf{B}_{\text{new}} =
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
- 0.1 \begin{bmatrix} 2 \\ 2 \end{bmatrix}
= \begin{bmatrix} 0.8 \\ 0.8 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \dfrac{\partial L}{\partial \mathbf{A}} = (\mathbf{B}^{T} \mathbf{g}) \mathbf{x}^{T}
= 
\left(\begin{bmatrix} 1 & 1 \end{bmatrix} 
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
\right)
\begin{bmatrix} 1 & 1 \end{bmatrix}
= \begin{bmatrix} 2 \end{bmatrix}
\begin{bmatrix} 1 & 1 \end{bmatrix}
= \begin{bmatrix} 2 & 2 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \mathbf{A}_{\text{new}} =
\begin{bmatrix} 1 & 1 \end{bmatrix}
- 0.1 \begin{bmatrix} 2 & 2 \end{bmatrix}
= \begin{bmatrix} 0.8 & 0.8 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \Delta \mathbf{W} = \mathbf{B}_{\text{new}} \mathbf{A}_{\text{new}}
= \begin{bmatrix} 0.8 \\ 0.8 \end{bmatrix} \begin{bmatrix} 0.8 & 0.8 \end{bmatrix}
= \begin{bmatrix}
0.64 & 0.64 \\
0.64 & 0.64
\end{bmatrix}
\end{aligned}
```

```math
\begin{aligned}
&r=4, \ \text{output dim}=2: \quad
\mathbf{x} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad
\mathbf{B} = \begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & 1 & 1 & 1 \end{bmatrix}, \quad
\mathbf{A} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \end{bmatrix} \\
&\rightarrow \dfrac{\partial L}{\partial \mathbf{B}} = \mathbf{g} (\mathbf{A} \mathbf{x})^{T}
= \begin{bmatrix} 1 \\ 1 \end{bmatrix}
\left( 
\begin{bmatrix} 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \end{bmatrix}
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
\right)^{T}
= \begin{bmatrix} 1 \\ 1 \end{bmatrix}
\begin{bmatrix} 2 & 2 & 2 & 2 \end{bmatrix}
= \begin{bmatrix} 2 & 2 & 2 & 2 \\ 2 & 2 & 2 & 2 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \mathbf{B}_{\text{new}} =
\begin{bmatrix} 1 & 1 & 1 & 1 \\ 1 & 1 & 1 & 1 \end{bmatrix}
- 0.1 \begin{bmatrix} 2 & 2 & 2 & 2 \\ 2 & 2 & 2 & 2 \end{bmatrix}
= \begin{bmatrix} 0.8 & 0.8 & 0.8 & 0.8 \\ 0.8 & 0.8 & 0.8 & 0.8 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \dfrac{\partial L}{\partial \mathbf{A}} = (\mathbf{B}^{T} \mathbf{g}) \mathbf{x}^{T}
= 
\left(\begin{bmatrix} 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \end{bmatrix} 
\begin{bmatrix} 1 \\ 1 \end{bmatrix}
\right)
\begin{bmatrix} 1 & 1 \end{bmatrix}
= \begin{bmatrix} 2 \\ 2 \\ 2 \\ 2 \end{bmatrix}
\begin{bmatrix} 1 & 1 \end{bmatrix}
= \begin{bmatrix} 2 & 2 \\ 2 & 2 \\ 2 & 2 \\ 2 & 2 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \mathbf{A}_{\text{new}} =
\begin{bmatrix} 1 & 1 \\ 1 & 1 \\ 1 & 1 \\ 1 & 1 \end{bmatrix}
- 0.1 \begin{bmatrix} 2 & 2 \\ 2 & 2 \\ 2 & 2 \\ 2 & 2 \end{bmatrix}
= \begin{bmatrix} 0.8 & 0.8 \\ 0.8 & 0.8 \\ 0.8 & 0.8 \\ 0.8 & 0.8 \end{bmatrix} \vphantom{\Bigg|} \\
&\rightarrow \Delta \mathbf{W} = \mathbf{B}_{\text{new}} \mathbf{A}_{\text{new}}
= \begin{bmatrix} 0.8 & 0.8 & 0.8 & 0.8 \\ 0.8 & 0.8 & 0.8 & 0.8 \end{bmatrix}
\begin{bmatrix} 0.8 & 0.8 \\ 0.8 & 0.8 \\ 0.8 & 0.8 \\ 0.8 & 0.8 \end{bmatrix}
= \begin{bmatrix}
2.56 & 2.56 \\
2.56 & 2.56
\end{bmatrix}
\end{aligned}
```

순전파도, 역전파도 똑같이 $r$값이 증폭되는만큼 똑같이 증폭되었다. LoRA에서 $r$값을 키우는 목적은 강한 역전파를 받기 위함이 아닌, 파인튜닝 시 더 좋은 표현력을 갖도록, 성능이 높아지도록 하기 위함이다. 즉, 이건 의도한 증폭이라고 볼 수 없다.

따라서 LoRA에서는 순전파 시 계수로 $\frac{\alpha}{r}$을 곱해줌으로써 증폭을 상쇄시킨다. 여기서 $\alpha$는 LoRA 어댑터를 어느 정도로 원본 가중치 행렬에 더할지를 결정하는 일종의 밸브 역할을 한다.

# 정리

LoRA는 파인튜닝 시 기존 가중치 행렬 전체의 업데이트 없이도 높은 성능을 내게 하는 기법이다. 이점은 다음과 같다.
1. 파인튜닝을 할 때 기존 가중치 행렬을 건드리지 않을 수 있어 기업마다 수백 기가의 가중치 파일을 가지지 않아도 된다.
2. 파인튜닝의 결과물을 기존 가중치 행렬보다 훨씬 작은 가중치 행렬로 관리할 수 있다.
3. 기존 가중치 행렬을 얼린 상태에서 LoRA 어댑터만 학습하는 구조이므로 쉽고 빠르고 싸다.
4. 어댑터만 갈아끼우면서 동시에 여러 기업에 서빙할 수 있다.
5. 어댑터를 기존 가중치 행렬에 더해버리면 추론 지연 시간(Latency)은 전혀 증가하지 않는다.
