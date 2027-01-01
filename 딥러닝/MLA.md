---
title: "MLA" 
date: 2027-01-02
---

# GQA의 한계

GQA(Grouped-Query Attention)은 여러 쿼리 벡터가 하나의 키와 밸류 벡터를 공유함으로써 KV 헤드 개수 자체를 줄여버리는 기법이다. 메모리가 즉각적으로 크게 줄어들지만, 문제는 헤드 수가 줄어들며 표현력이 함께 줄어든다.

# MLA

MLA(Multi-Head Latent Attention)는 우선 KV Cache를 작게 유지하면서 표현력을 증가시킬 방법으로, 잠재 벡터를 이용한다. 즉, 벡터를 압축시키는 것이다. 추론을 할 때 쓰이는 키 밸류 벡터와 캐시 메모리에 저장된 벡터가 같을 필요는 없기 때문이다. 압축해서 저장한 뒤, 쓸 때는 Up Projection으로 복구해서 사용하면 된다. 즉, 우선 구조는 다음과 같다.

```math
\mathbf{k} = \mathbf{W}_{UK} \mathbf{c}_{KV} \\[0.5em]
\mathbf{v} = \mathbf{W}_{UV} \mathbf{c}_{KV}
```

UK는 Up K로, Up Projection을 담당하는 가중치 행렬이다. 위와 같이 압축된 $\mathbf{c}_{KV}$를 KV Cache에 저장하면, 캐시 메모리를 극단적으로 줄일 수 있다. 그리고 이렇게 캐시 메모리가 극단적으로 줄일 수 있다면, 굳이 GQA와 같이 KV의 헤드를 줄일 필요가 없다. 다시 MHA를 사용할 수 있다.

그럼 실제로 토큰이 모델을 통과하는 흐름을 보자.

```math
\mathbf{x} \rightarrow

\begin{cases}
\mathbf{W}_{Q} \mathbf{x} = \mathbf{q} \\[0.4em]
\mathbf{W}_{DKV} \mathbf{x} = \mathbf{c}_{KV}
\end{cases}
```

우선 입력 토큰이 쿼리 투영 행렬을 통과해서 쿼리 벡터를 얻어내고, 압축시키는 투영 행렬인 $\mathbf{W}_{DKV}$(Down Projection)을 통해 캐시 메모리에 저장할 압축 벡터인 $\mathbf{c}_{KV}$를 얻는다.

KV Cache에 저장할 압축 벡터는 얻었으니, 이제 어텐션을 통과해야 한다. 따라서 압축시킨 벡터를 다시 복원한다. 이때 직전까지의 토큰들도 똑같은 형태인 $\mathbf{c}_{KV}$로 존재할 것이다. 모두 복원 행렬을 통과시키자. 간단하게 직전 토큰은 $n$으로 표현하고, 현재 토큰은 $m$으로 표현하자.

```math
\mathbf{k}_{n} = \mathbf{W}_{UK} \mathbf{c}_{nKV} \\[0.4em]
\mathbf{v}_{n} = \mathbf{W}_{UV} \mathbf{c}_{nKV} \\[0.4em]

\mathbf{k}_{m} = \mathbf{W}_{UK} \mathbf{c}_{mKV} \\[0.4em]
\mathbf{v}_{m} = \mathbf{W}_{UV} \mathbf{c}_{mKV} \\[0.4em]
\mathbf{q}_{m} = \mathbf{W}_{Q} \mathbf{x}_{m}
```

쿼리 벡터는 현재 토큰인 $\mathbf{x}_{m}$에서만 나오므로 위와 같이 준비하면 어텐션 스코어를 계산할 수 있다. 이제 여기서 걱정되는 것은, 압축으로 KV Cache를 극단적으로 줄인 것은 알겠으나 지금 구조는 캐시 메모리 부담을 연산량에 떠넘긴 것 뿐이다. 매번 Up Projection을 해줘야하기 때문이다. 실제 어떻게 병목으로 작동할지 내적 계산을 해보자.

```math
\mathbf{q}_{m}^{T} \mathbf{k}_{n}
= (\mathbf{x}_{m}^{T} \mathbf{W}_{Q}^{T})
(\mathbf{W}_{UK} \mathbf{c}_{nKV})
```

그런데, 계산 구조를 보니 가중치 행렬 두 개가 붙어있는 구조이다. 즉, 행렬의 결합법칙을 이용하면 행렬곱을 하나로 바라볼 수 있다.

```math
\mathbf{q}_{m}^{T} \mathbf{k}_{n}
= \mathbf{x}_{m}^{T} (\mathbf{W}_{Q}^{T}
\mathbf{W}_{UK}) \mathbf{c}_{nKV}
```

즉, 매번 해줘야 하는 줄 알았던 Up Projection 행렬을, $\mathbf{W}_{Q}$에 흡수시켜버릴 수 있다. 그렇다면, 어차피 토큰이 입력되었을 때 계산해야 하는 쿼리 투영 행렬곱 한 번으로도, Up Projection까지 동시에 수행할 수 있는 것이다. 그렇다면 캐시 부담을 극단적으로 줄이면서 연산 병목까지 해결할 수 있다.

다만, 위의 과정은 한 가지 놓친 점이 있다. 바로 RoPE 위치 임베딩을 고려하지 않은 것이다. RoPE는 구조에 따라 투영 행렬을 통과한 쿼리, 키 벡터에 적용된다. 즉, 사실은 다음과 같다.

```math
\mathbf{q}_{m}^{T} \mathbf{k}_{n}
= (\text{RoPE}_{m} (\mathbf{W}_{Q} \mathbf{x}_{m}))^{T}
(\text{RoPE}_{n}(\mathbf{W}_{UK} \mathbf{c}_{nKV})) \\[0.5em]

= (\mathbf{R}_{m}\mathbf{W}_{Q} \mathbf{x}_{m})^{T}
(\mathbf{R}_{n} \mathbf{W}_{UK} \mathbf{c}_{nKV}) \\[0.5em]

= (\mathbf{x}_{m}^{T} \mathbf{W}_{Q}^{T} \mathbf{R}_{m}^{T})
(\mathbf{R}_{n} \mathbf{W}_{UK} \mathbf{c}_{nKV}) \\[0.5em]

= \mathbf{x}_{m}^{T} \mathbf{W}_{Q}^{T} (\mathbf{R}_{m}^{T}
\mathbf{R}_{n}) \mathbf{W}_{UK} \mathbf{c}_{nKV} \\[0.5em]

\mathbf{x}_{m}^{T} \mathbf{W}_{Q}^{T} \mathbf{R}_{(n-m)}
\mathbf{W}_{UK} \mathbf{c}_{nKV}
```

위와 같이, 두 개의 가중치 행렬 사이에 떡하니 RoPE 회전 행렬이 버티고 서있다. 이 회전 행렬은 토큰의 위치에 따라 값이 바뀌기 때문에 미리 계산하는 것이 불가능하다. 따라서, 아까처럼 쿼리 투영 행렬에 Up Projection 행렬을 흡수시키는 구조는 불가능해보인다. 그렇다면, 매번 Projection을 해줘야 하므로 캐시 메모리의 부담을 연산량으로 옮겨버린 꼴이 된다.

그렇다면 위의 구조가 발생한 이유가 뭘까? 그 이유는, 기본적으로 키와 쿼리 벡터 자체에 회전 변환을 적용했기 때문이다. 만약, 내용을 나타내는 벡터와 위치를 나타내는 벡터가 구분되어 있다면 어떨까? 다음과 같은 구조를 생각해보자.

```math
\mathbf{k} =
\begin{bmatrix}
\mathbf{k}^{c} \; | \; \mathbf{k}^{R}
\end{bmatrix} \\[0.4em]

\mathbf{q} =
\begin{bmatrix}
\mathbf{q}^{c} \; | \; \mathbf{q}^{R}
\end{bmatrix}
```

위와 같이 구조를 변형하면, 구체적으로 다음과 같이 계산 구조가 변화함을 알 수 있다.

```math
\mathbf{q}^{T} \mathbf{k}
=
\begin{bmatrix}
\mathbf{q}^{c} \; | \; \mathbf{q}^{R}
\end{bmatrix}

\begin{bmatrix}
\mathbf{k}^{c} \\ \mathbf{k}^{R}
\end{bmatrix}

= (\mathbf{q}^{c})^{T} \mathbf{k}^{c}
+ (\mathbf{q}^{R})^{T} \mathbf{k}^{R}
```

즉, 내용 정보를 담은 벡터의 내적과 위치 정보를 담은 벡터의 내적의 합으로 각각 분리해서 다룰 수 있게 된다. 다만 이렇게 된다면, 단순히 쿼리와 키 벡터 행렬에 추출해서 재료를 준비할 수 없고 위치 벡터를 위한 투영 행렬이 따로 필요하다. 다음과 같다.

```math
\mathbf{x} \rightarrow
\begin{cases}
\mathbf{W}_{Q} \mathbf{x} = \mathbf{q}^{c} \\[0.5em]
\mathbf{W}_{QR} \mathbf{x} = \mathbf{q}^{R} \\[0.5em]
\mathbf{W}_{DKV} \mathbf{x} = \mathbf{c}_{KV} \\[0.5em]
\mathbf{W}_{KR} \mathbf{x} = \mathbf{k}^{R}
\end{cases}
```

토큰이 누적되며 입력되어도 위치는 바뀌지 않기 때문에, 위치 벡터 또한 KV Cache에 저장한다. 재료를 정리해보자.

```math
\mathbf{q}^{c} = \mathbf{W}_{Q} \mathbf{x} \\[0.4em]
\mathbf{q}^{R} = \mathbf{R}(\mathbf{W}_{QR} \mathbf{x}) \\[0.4em]
\mathbf{c}_{KV} = \mathbf{W}_{DKV} \mathbf{x} \\[0.4em]
\mathbf{k}^{c} = \mathbf{W}_{UK} \mathbf{c}_{KV} \\[0.4em]
\mathbf{k}^{R} = \mathbf{R}(\mathbf{W}_{KR} \mathbf{x}) \\[0.4em]
\mathbf{v}^{c} = \mathbf{W}_{UV} \mathbf{c}_{KV} \\[0.4em]
```

말했듯이 위치는 바뀌지 않기 때문에, $\mathbf{k}^{R}$ 또한 모델 입력시에 계산 후 이후에는 KV Cache에 저장되어 단순히 꺼내서 사용할 수 있다. 그럼 이제 다시 어텐션 스코어를 위해 내적 계산을 해보자. 현재 토큰의 위치를 $m$이라고 두고, KV Cache에서 가져온 이전 토큰의 위치를 $n$이라 두고 두 토큰 사이의 내적을 계산한다.

```math
\mathbf{q}_{m}^{T} \mathbf{k}_{n}
= \begin{bmatrix}
\mathbf{q}_{m}^{c} \; | \; \mathbf{q}_{m}^{R}
\end{bmatrix}

\begin{bmatrix}
\mathbf{k}_{n}^{c} \\[0.5em] \mathbf{k}_{n}^{R}
\end{bmatrix}

= (\mathbf{q}_{m}^{c})^{T} \mathbf{k}_{n}^{c}
+ (\mathbf{q}_{m}^{R})^{T} \mathbf{k}_{n}^{R} \\[0.5em]

= (\mathbf{W}_{Q} \mathbf{x}_{m})^{T}
(\mathbf{W}_{UK} \mathbf{c}_{nKV})

+ (\mathbf{R}_{m} \mathbf{W}_{QR} \mathbf{x}_{m})^{T}
\mathbf{k}_{n}^{R} \\[0.5em]

= \mathbf{x}_{m}^{T} (\mathbf{W}_{Q}^{T}
\mathbf{W}_{UK}) \mathbf{c}_{nKV}

+ (\mathbf{R}_{m} \mathbf{W}_{QR} \mathbf{x}_{m})^{T}
\mathbf{k}_{n}^{R}
```

내용 벡터와 위치 벡터를 분리했더니, 다시 초기 의도했던 대로 Up Projection 행렬 변환을 쿼리 투영 행렬에 흡수시킬 수 있게 되었다. 즉, 압축을 통해 KV Cache 부담을 극단적으로 줄이면서도, 실제 연산시에 부담을 가중하지 않을 수 있는 것이다. 추가적으로 뒤에 계산될 $\mathbf{W}_{UV}$ 행렬 또한 $\mathbf{W}_{O}$에 흡수된다.

두 번째 항의 경우 단순 캐시 메모리 불러오기와 행렬곱, 회전 변환만 적용하면 되기 때문에 굳이 행렬 흡수와 같은 구조적 치팅이 필요하지 않다. 사실 중간에 회전 변환이 껴있어 흡수와 같은 구조가 나오기 어렵고, 회전 변환은 연산의 특수성으로 인해 원소곱으로 처리가 되기 때문에, 이미 연산량이 부담이 적다.

위의 과정을 통해 KV Cache 부담을 극단적으로 줄이면서도 MHA 구조를 사용할 수 있다. 다만, 이제 또 다른 병목이 될 수 있는 부분이 생긴다. 바로 위치 벡터이다. 말했듯 토큰의 위치는 변하지 않기 때문에, 위치 벡터인 $\mathbf{k}^{R}$ 또한 KV Cache에 저장해서 사용할 수 있다. 그런데, 이 위치 벡터의 규모가 어떻게 될까?

원래 위치 인코딩은 투영 이후 헤드를 분리한 상태에서 적용했다. 이는 각 헤드마다 서로 다른 위치 벡터를 적용했다고 바라볼 수 있다. 모든 위치 인코딩이 같은 행렬 변환을 적용받지만, 그 적용받는 대상이 다르기 때문이다.

그런데 MLA는 위치 벡터를 분명히 분리했기 때문에, 기존 방식대로 헤드마다 다른 위치 인코딩을 적용한다고 생각하면 부담이 급격히 늘어난다. 위치 벡터를 64차원으로 작게 할당한다고 하더라도, 토큰 개수와 헤드 개수를 모두 곱한 값의 규모가 나오기 때문이다. 만약 토큰이 1,000개이고 헤드 개수가 128개라면 다음과 같다.

```math
1000 \times 128 \times 64 = 8192000
```

무려 8M개의 캐시 메모리를 차지하게 된다. 이는 FP16 반정밀도 기준으로 16MB 규모이다. 심지어 이게 딱 어텐션 레이어 하나의 규모이다. 기껏 KV Cache를 압축시켜서 줄여놨더니, 위치 벡터 때문에 저 정도 규모의 메모리를 할당하는 것은 의도에 부합하지 않는다. 따라서, MLA는 **모든 헤드가 같은 위치 벡터를 공유한다.** 토큰마다 고유한 위치 벡터를 가지는 것은 여전하지만, 헤드마다 독립적으로 가지지는 않는다는 의미이다. 그럼 규모는 다음과 같이 축소된다.

```math
1000 \times 64 = 64000
```

정확히 헤드 개수의 역수배만큼 캐시 메모리를 줄일 수 있다. 그런데 이러면 표현력이 떨어지지 않을까 걱정될 수 있지만, 이는 KV Cache를 위해 키의 위치 벡터만 통일했을 뿐, 매번 계산되는 쿼리의 위치 벡터는 헤드마다 독립적으로 가지게 되기 때문에 성능 방어를 기대할 수 있다.

결론적으로, MLA는 MHA의 성능을 가져오면서도 압축을 통해 KV Cache를 극적으로 줄이는데 성공했다. 그러면서도 위치 벡터의 분리를 통해 행렬 흡수 구조를 유지해 실제 연산 병목을 줄이고, 위치 벡터를 헤드 간의 공유함으로써 KV Cache 압축이라는 본래 목적도 잃지 않는데 성공했다.