---
title: "RoPE" 
date: 2026-12-31
---

# Sinusoidal Positional Encoding의 한계

Sinusoidal Positional Encoding은 위치 인코딩이 가져야할 고유성, 상대 거리의 일관성, 값 범위의 제한을 성공적으로 만들어냈지만, 결함이 존재했다. 문제는 인코딩이 적용되는 방식이 단순 벡터의 덧셈이라는데 있다. 위치 인코딩이 단순 덧셈으로 적용되었기 때문에, 내적을 계산하는데서 문제가 생겼다.

위치가 각각 $m, n$인 두 토큰을 가지고 어텐션 스코어 계산을 해보자.

```math
a_{mn} = (\mathbf{W}_{Q}(\mathbf{x}_{m} + \mathbf{p}_{m}))^{T}
(\mathbf{W}_{K}(\mathbf{x}_{n} + \mathbf{p}_{n})) \\[0.5em]

= (\mathbf{x}_{m}^{T} \mathbf{W}_{Q}^{T}
+ \mathbf{p}_{m}^{T} \mathbf{W}_{Q}^{T})
(\mathbf{W}_{K} \mathbf{x}_{n}
+ \mathbf{W}_{K} \mathbf{p}_{n}) \\[0.5em]

= \mathbf{x}_{m}^{T} \mathbf{W} \mathbf{x}_{n}
+ \mathbf{p}_{m}^{T} \mathbf{W} \mathbf{x}_{n}
+ \mathbf{x}_{m}^{T} \mathbf{W} \mathbf{p}_{n}
+ \mathbf{p}_{m}^{T} \mathbf{W} \mathbf{p}_{n}
```

위치 인코딩의 덧셈으로 인해 교차항이 발생하는데, 두 번째 항과 세 번째 항은 위치 인코딩과 토큰이 섞이게 된다. 어텐션 스코어에게 필요한 정보는 위치 관계와 토큰 관계인데, 위치와 토큰이 섞인 정보가 주입되는 것이다. 이로 인해 우선 어텐션 스코어에 노이즈가 주입되게 된다. 추가적으로 덧셈으로 인해 무려 성격이 다른 4가지 항을 단 하나의 가중치 행렬인 $\mathbf{W}_{Q}^{T} \mathbf{W}_{K}$가 감당하게 되기 때문에, 제대로 학습되기 어렵다.

덧셈 항이 생기기 때문에 기존의 Sinusoidal의 강점에도 의심이 생긴다. 과연 가중치 행렬에 투영 이후에도 상대 거리 불변성이라는 특징이 유지가 될까?

기존 Sinusoidal이 상대 거리 불변성이라는 특징을 가짐을 증명한건 다음의 수식이 증명되었기 때문이다.

```math
\mathbf{p}_{m+s} = \mathbf{M}(s) \mathbf{p}_{m}
```

위치가 바뀔 때 위치 인코딩은 정확히 그 바뀐 거리를 입력값으로 갖는 행렬곱에 의해 결정되었다. 그렇다면 투영 이후에도 이 성질이 유지되어야 한다.

```math
\mathbf{p}_{m+s}^{T} \mathbf{W} \mathbf{p}_{n+s}

= (\mathbf{M}(s) \mathbf{p}_{m})^{T} \mathbf{W} (\mathbf{M}(s) \mathbf{p}_{n}) \\[0.5em]

= \mathbf{p}_{m}^{T} (\mathbf{M}(s)^{T} \mathbf{W} \mathbf{M}(s)) \mathbf{p}_{n}
```

위의 결과가 원래 성질을 유지한다면, 다음을 만족해야 한다. 간단하게 한 쌍의 계산만 살펴보자.

```math
\mathbf{p}_{m}^{T} (\mathbf{M}(s)^{T} \mathbf{W} \mathbf{M}(s)) \mathbf{p}_{n}

= \mathbf{p}_{m}^{T} \mathbf{W}\mathbf{p}_{n} \\[0.5em]

\therefore \mathbf{M}(s)^{T} \mathbf{W} \mathbf{M}(s) = \mathbf{W} \\[0.5em]

\mathbf{M}(s) =
\begin{bmatrix}
\cos(\omega_{i} s) & \sin(\omega_{i} s) \\
-\sin(\omega_{i} s) & \cos(\omega_{i} s)
\end{bmatrix} \\[1em]

\mathbf{M}(s) \mathbf{M}(s)^{T} =

\begin{bmatrix}
\cos(\omega_{i} s) & \sin(\omega_{i} s) \\
-\sin(\omega_{i} s) & \cos(\omega_{i} s)
\end{bmatrix}

\begin{bmatrix}
\cos(\omega_{i} s) & -\sin(\omega_{i} s) \\
\sin(\omega_{i} s) & \cos(\omega_{i} s)
\end{bmatrix} \\[1em]

= \begin{bmatrix}
1 & 0 \\
0 & 1
\end{bmatrix} = \mathbf{I} \\[1em]

\rightarrow
\mathbf{M}(s) \mathbf{M}(s)^{T} \mathbf{W} \mathbf{M}(s) = \mathbf{M}(s) \mathbf{W} \\[0.5em]

\mathbf{W} \mathbf{M}(s) = \mathbf{M}(s) \mathbf{W} \\[0.5em]
```

행렬은 일반적으로 교환법칙이 성립하지 않기 때문에, 위의 식은 성립하지 않는다.

정리하면, Sinusoidal 방식은 인코딩의 덧셈 방식과 투영 행렬 두 가지로 인해 본래의 설계 의도가 망가져버린다. 덧셈 구조는 어텐션을 위한 내적시 교차항을 발생시키고, 투영 행렬을 포함한 위치 인코딩은 상대 거리가 같다는 성질을 깨뜨린다.

그렇다면, Sinusoidal의 한계점을 극복하려면 덧셈 구조를 제거하고, 투영 행렬을 통과하고 나서 위치 인코딩을 적용하면 되지 않을까?

# RoPE

RoPE(Rotary Positional Embedding)는 두 가지를 적용해 문제를 해결한다. 덧셈 구조가 아닌 행렬곱 방식으로 위치 정보를 주입하고, 투영 행렬을 통과한 이후에 위치 임베딩을 적용한다. 회전시키는 행렬은 $\mathbf{R}$이고, 마찬가지로 간단하게 한 쌍의 계산만 살펴보자.

```math
\tilde{\mathbf{q}}_{m} = \mathbf{R}_{m \theta} \mathbf{q}_{m} ,\;
\tilde{\mathbf{k}}_{n} = \mathbf{R}_{n \theta} \mathbf{k}_{n} \\[0.5em]

\mathbf{R}_{m \theta} = 
\begin{bmatrix}
\cos(m \theta) & -\sin(m \theta) \\
\sin(m \theta) & \cos(m \theta)
\end{bmatrix} \\[1em]

\tilde{\mathbf{q}}_{m}^{T} \tilde{\mathbf{k}}_{n}
= (\mathbf{R}_{m \theta} \mathbf{q}_{m})^{T}
(\mathbf{R}_{n \theta} \mathbf{k}_{n}) \\[0.5em]

= (\mathbf{q}_{m}^{T} \mathbf{R}_{m \theta}^{T})
(\mathbf{R}_{n \theta} \mathbf{k}_{n}) \\[0.5em]

= \mathbf{q}_{m}^{T} (\mathbf{R}_{m \theta}^{T}
\mathbf{R}_{n \theta}) \mathbf{k}_{n} \\[0.5em]
```

위의 Sinusoidal의 내적을 계산할 때 볼 수 있었다시피 회전 변환을 담당하는 행렬은 직교 행렬로, 전치행렬과 역행렬이 같다. 그런데 말했듯이 회전을 시키는 행렬이므로, $m$ 번째 토큰을 회전시키는 행렬의 역행렬은 그 회전을 반대로 복구시키는 것으로 $-m$ 번째 토큰에 대한 회전 행렬이라고 생각할 수도 있다. 따라서 다음과 같다.

```math
\mathbf{q}_{m}^{T} (\mathbf{R}_{m \theta}^{T}
\mathbf{R}_{n \theta}) \mathbf{k}_{n} \\[0.5em]

= \mathbf{q}_{m}^{T} (\mathbf{R}_{m \theta}^{-1}
\mathbf{R}_{n \theta}) \mathbf{k}_{n} \\[0.5em]

= \mathbf{q}_{m}^{T} (\mathbf{R}_{(-m \theta)}
\mathbf{R}_{n \theta}) \mathbf{k}_{n} \\[0.5em]

= \mathbf{q}_{m}^{T} \mathbf{R}_{(n-m) \theta} \mathbf{k}_{n} \\[0.5em]

\therefore
\tilde{\mathbf{q}}_{m}^{T} \tilde{\mathbf{k}}_{n}
= \mathbf{q}_{m}^{T} \mathbf{R}_{(n-m) \theta} \mathbf{k}_{n}
```

결과를 보면, RoPE는 어텐션 스코어를 계산할 때 그 내적값이 두 거리에 대한 회전 행렬에 의해 결정되고 있음을 알 수 있다. 즉, 덧셈 구조를 제거하고 벡터를 회전시키는 구조와 Q, K 가중치 행렬로 투영시킨 이후에 위치 임베딩을 적용시키는 방법을 통해 어텐션 계산에서도 성공적으로 상대 거리 정보만을 적용할 수 있게 된 것이다.

# 계산

계산이 적용되는 방식을 살펴보자. Sinusoidal Positional Encoding에서 보았듯이 차원을 짝수와 홀수 하나씩 짝을 지어 같은 회전을 적용한다. 차원을 4라고 가정하면 다음과 같다.

```math
\mathbf{R}_{m \theta} \mathbf{x} = 
\begin{bmatrix}
\cos(m \theta_{1}) & -\sin(m \theta_{1}) & 0 & 0 \\
\sin(m \theta_{1}) & \cos(m \theta_{1}) & 0 & 0 \\
0 & 0 & \cos(m \theta_{2}) & -\sin(m \theta_{2}) \\
0 & 0 & \sin(m \theta_{2}) & \cos(m \theta_{2})
\end{bmatrix}

\begin{bmatrix}
x_{1} \\ x_{2} \\ x_{3} \\ x_{4}
\end{bmatrix}
```

그런데 위의 방식의 문제는, 대각 원소 근처를 제외하면 전부 0이라는 점이다. 헤드 당 차원이 128이라고 가정하면 $128 \times 128 = 16384$ 칸이 존재하는데, 이 중 $2 \times 2$ 블록이 64개 있을 것이다. 즉, $16384$ 칸 중에서 $256$ 칸을 제외하고는 모두 0인 것이다. 결론적으로 $98.4\%$가 0인 행렬을 메모리에 올리고 $O(d^{2})$의 연산을 해야한다.

이를 해결하기 위해 위의 행렬곱을 한 번 전개해보자.

```math
\mathbf{R}_{m \theta} \mathbf{x} =

\begin{bmatrix}
x_{1} \cos(m \theta_{1}) - x_{2} \sin(m \theta_{1}) \\
x_{1} \sin(m \theta_{1}) + x_{2} \cos(m \theta_{1}) \\
x_{3} \cos(m \theta_{2}) - x_{4} \sin(m \theta_{2}) \\
x_{3} \sin(m \theta_{2}) + x_{4} \cos(m \theta_{2}) \\
\end{bmatrix} \\[1em]

= \begin{bmatrix}
x_{1} \cos(m \theta_{1}) \\
x_{2} \cos(m \theta_{1}) \\
x_{3} \cos(m \theta_{2}) \\
x_{4} \cos(m \theta_{2}) \\
\end{bmatrix}

+ \begin{bmatrix}
- x_{2} \sin(m \theta_{1}) \\
x_{1} \sin(m \theta_{1}) \\
- x_{4} \sin(m \theta_{2}) \\
x_{3} \sin(m \theta_{2}) \\
\end{bmatrix} \\[1em]

= \begin{bmatrix}
x_{1} \\ x_{2} \\ x_{3} \\ x_{4}
\end{bmatrix} \odot

\begin{bmatrix}
\cos(m \theta_{1}) \\
\cos(m \theta_{1}) \\
\cos(m \theta_{2}) \\
\cos(m \theta_{2})
\end{bmatrix}

+ \begin{bmatrix}
-x_{2} \\ x_{1} \\ -x_{4} \\ x_{3}
\end{bmatrix} \odot

\begin{bmatrix}
\sin(m \theta_{1}) \\
\sin(m \theta_{1}) \\
\sin(m \theta_{2}) \\
\sin(m \theta_{2})
\end{bmatrix}
```

위와 같이, 원소곱의 합으로 간단하게 표현할 수 있다. 즉, 슬라이싱 과정만 거친다면 기존 행렬곱의 $O(d^{2})$ 연산을 $O(d)$로 계산할 수 있다.

단, 위의 두 번째 항을 보면 인덱스가 교차하면서 나오는 것을 알 수 있는데, 이는 꽤나 비효율적인 슬라이싱이다. 따라서 다음과 같이 순서를 바꾼다.

```math
\begin{bmatrix}
x_{1} \\ x_{2} \\ x_{3} \\ x_{4}
\end{bmatrix} \odot

\begin{bmatrix}
\cos(m \theta_{1}) \\
\cos(m \theta_{2}) \\
\cos(m \theta_{1}) \\
\cos(m \theta_{2})
\end{bmatrix}

+ \begin{bmatrix}
-x_{3} \\ -x_{4} \\ x_{1} \\ x_{2}
\end{bmatrix} \odot

\begin{bmatrix}
\sin(m \theta_{1}) \\
\sin(m \theta_{2}) \\
\sin(m \theta_{1}) \\
\sin(m \theta_{2})
\end{bmatrix} \\[1em]

=
\begin{bmatrix}
x_{1} \cos(m \theta_{1}) - x_{3} \sin(m \theta_{1}) \\
x_{2} \cos(m \theta_{2}) - x_{4} \sin(m \theta_{2}) \\
x_{3} \cos(m \theta_{1}) + x_{1} \sin(m \theta_{1}) \\
x_{4} \cos(m \theta_{2}) + x_{2} \sin(m \theta_{2}) \\
\end{bmatrix}
```

위를 보면, 아예 짝을 짓는 방식이 바뀌었음을 알 수 있다. 1은 3과, 2는 4와 짝을 짓고 있는데 이 방식이 더 효율적인 이유는 메모리 입장에서 단순히 벡터를 반으로 슬라이싱해서 바로 가져올 수 있기 때문이다. 순서가 바뀌어도 전혀 상관이 없는데, 눈에 보이는 차원의 순서대로 점점 주기가 커지는 의미를 가질 필요가 없기 때문이다. 차원이 독립적인 주기를 갖는다는 성질만 유지한다면, 차원의 순서에 무관하게 정상적으로 위치 인코딩은 작동한다.