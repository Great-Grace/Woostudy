---
title: "Sinusoidal Positional Encoding" 
date: 2026-12-30
---

# 어텐션의 한계

어텐션은 단어들이 서로의 관계를 학습하기에 아주 효과적이지만, 한계점도 분명히 존재한다. 우선 어텐션 레이어만 여러 개 조합하면 모든 토큰이 유사한 벡터로 수렴하는 결과를 볼 수 있는데, 이처럼 어텐션은 토큰들이 독립적인 연산을 하지 못한다. 또한 비선형 변환 또한 부족하다. 이러한 한계를 채워준 것은 FFN, SwiGLU이다.

다만 또 한계가 존재하는데, 이는 트랜스포머가 병렬 연산을 위해 RNN을 버리면서 다시 돌아온 한계이다. 바로, 모델이 토큰들의 위치, 순서 정보를 알 수 없다는 점이다. 어텐션은 연산의 특성상 토큰들의 순서를 섞어놔도 결과가 같다.

# 위치 인코딩

이를 위해 시도된 것이 위치 인코딩(Positional Encoding)이다. 초기에는 여러 방법이 시도되었다. 예를 들어 단순히 정수를 더해버리는 시도가 있었는데, 이는 학습때보다 더 긴 데이터를 입력 받으면 값이 터져버리는 문제가 있었다. 정규화를 시도하기도 하였다. 위치 번호를 문장 길이로 정규화하는 방법도 시도되었다. 그러나 이는 문장 길이에 따라 거리라는 측도 자체가 바뀌어버려 모델이 학습하기 어려웠다.

결국 위치 인코딩이 만족해야할 조건은 꽤 까다롭다. 값이 $[-1, 1]$ 범위에 위치해야 하고, 문장이 아무리 길더라도 서로 다른 두 위치가 같은 인코딩이 되어선 안 된다. 또한 입력 데이터의 길이에 무관하게 거리는 일정해야 한다.

2017년의 Transformer 논문은 이를 삼각함수를 통해 처리한다.

# Sinusoidal Positional Encoding

Transformer 논문이 소개한 위치 인코딩은 다음과 같다. 위치를 $pos$, 차원 크기를 $d$라고 하자.

```math
PE_{(pos, 2i)} = \sin(\omega_{i} \cdot pos),
PE_{(pos, 2i+1)} = \cos(\omega_{i} \cdot pos) \\[1em]

\omega_{i} = \frac{1}{10000^{\frac{2i}{d}}}
```

위에서 $2i, 2i+1$은 토큰 내 차원 인덱스를 뜻하는데, 짝수 인덱스와 홀수 인덱스를 각각 사인함수와 코사인함수로 분리했음을 알 수 있다.

위의 수식을 따르면 어떤 인코딩이 될지 우선 양끝을 대입해보자.

```math
i=0: \omega_{i} = 1 \\

\rightarrow PE_{pos, 0} = \sin(pos),
\; PE_{pos, 1} = \cos(pos) \\[1em]

i=\frac{d}{2}: \omega_{i} \approx \frac{1}{10000} \\[0.5em]

\rightarrow PE_{pos, 0} = \sin(pos / 10000),
\; PE_{pos, 1} = \cos(pos / 10000)
```

위치를 변수라고 생각하면, 토큰의 뒤쪽 인덱스로 갈수록 사인과 코사인 함수의 주기가 매우 커짐을 알 수 있다. 즉, 앞쪽 차원은 짧은 주기를 가지며 뒤쪽 차원은 큰 주기를 가지는 것이다. 이러한 주기로 흔들리는 값이 차원 크기만큼 조합되므로, 사실상 각 토큰의 위치 인코딩이 고유함을 알 수 있다.

차원마다 역할도 분배된다. 주기가 매우 짧아 바로 옆 토큰과도 값이 상대적으로 크게 차이나는 앞쪽 차원의 경우 가까운 위치의 토큰을 구분한다. 주기가 매우 큰 뒤쪽 차원의 경우 멀리 있는 토큰을 구분해줌으로써, 예를 들어 문서 전체에서 앞부분과 뒷부분 등 거시적인 부분을 담당한다.

# 왜 sin, cos을 같이?

그런데 의문이 드는 점은, 삼각함수의 주기성을 조절하는 아이디어라면 사인 함수나 코사인 함수 둘 중 하나만 써도 상관이 없었을 것이다. 그런데 왜 sin, cos을 모두 사용하는 걸까?

그 이유를 알아보기 위해 고정된 차원 $i$에서 $k$만큼 뒤에 위치한 토큰의 위치 인코딩을 계산해보자.

```math
\sin(\omega_{i} (pos + k))
= \sin(\omega_{i} \cdot pos) \cos(\omega_{i} \cdot k)
+ \cos(\omega_{i} \cdot pos) \sin(\omega_{i} \cdot k) \\[0.5em]
= \cos(\omega_{i} \cdot k) PE_{(pos, 2i)}
+ \sin(\omega_{i} \cdot k) PE_{(pos, 2i+1)}
\\[1em]

\cos(\omega_{i} (pos + k))
= \cos(\omega_{i} \cdot pos) \cos(\omega_{i} \cdot k)
- \sin(\omega_{i} \cdot pos) \sin(\omega_{i} \cdot k) \\[0.5em]
= - \sin(\omega_{i} \cdot k) PE_{(pos, 2i)}
+ \cos(\omega_{i} \cdot k) PE_{(pos, 2i+1)}
```

이를 행렬로 표현해보자.

```math
\begin{bmatrix}
PE_{(pos+k, 2i)} \\
PE_{(pos+k, 2i+1)}
\end{bmatrix}

= \begin{bmatrix}
\cos(\omega_{i} \cdot k) & \sin(\omega_{i} \cdot k) \\
-\sin(\omega_{i} \cdot k) & \cos(\omega_{i} \cdot k)
\end{bmatrix}

\cdot

\begin{bmatrix}
PE_{(pos, 2i)} \\
PE_{(pos, 2i+1)}
\end{bmatrix}
```

매우 놀라운 점을 관찰할 수 있는데, $k$만큼 떨어진 토큰의 위치 인코딩이 상대 토큰의 위치 인코딩에 오로지 k를 변수를 갖는 행렬을 곱함으로써 얻을 수 있다는 것이다. 이로써 Sinosoidal Positional Encoding은 기본적으로 삼각함수 값의 범위를 이용해 위치 인코딩의 값을 $[-1, 1]$로 가두고, 주기성을 차원 사이즈만큼 조합해 고유성을 얻고, 마지막으로 사인과 코사인을 조합해 덧셈 정리를 이용함으로써 거리까지 일관되도록 만들었음을 알 수 있다.