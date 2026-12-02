# Woostudy

머신러닝·딥러닝을 공부하며 정리한 노트. 수식은 GitHub의 ```` ```math ```` 블록으로 작성했다.

## Math

| 노트 | 핵심 내용 |
| --- | --- |
| [그래디언트](Math/그래디언트.md) | 국소적 선형 근사와 전미분에서 그래디언트를 유도하고, 내적으로 가장 가파른 방향임을 보임 |
| [야코비안 행렬](Math/야코비안%20행렬.md) | $\mathbb{R}^n \to \mathbb{R}^m$ 함수의 도함수. 출력별 그래디언트를 가로줄로 쌓은 행렬, $\Delta \mathbf{y} \approx \boldsymbol{J} \Delta \mathbf{x}$ |
| [헤시안 행렬](Math/헤시안%20행렬.md) | 그래디언트의 야코비안으로서의 헤시안, 방향 이계도함수 $\mathbf{v}^T \boldsymbol{H} \mathbf{v}$와 양의 준정부호·볼록성 |
| [테일러 전개](Math/테일러%20전개.md) | 한 점에서 미분계수를 맞춰 다항함수로 근사하는 원리와 일반식 |
| [뉴턴-랩슨법](Math/뉴턴-랩슨법.md) | 접선의 $x$절편으로 근을 찾는 반복법, 최적화용 $\boldsymbol{\theta} - \mathbf{H}^{-1}\nabla J$ 업데이트, OLS에서 한 번에 정규방정식 해로 수렴, 헤시안 비용의 한계 |
| [고윳값 분해](Math/고윳값%20분해.md) | 고윳값·고유벡터와 특성방정식, $\mathbf{A} = \mathbf{V}\mathbf{\Lambda}\mathbf{V}^{-1}$, 대칭행렬의 직교 대각화, 거듭제곱·역행렬 계산 이점과 한계 |
| [고윳값 분해와 헤시안 행렬](Math/고윳값%20분해와%20헤시안%20행렬.md) | 이차형식 $\mathbf{x}^T\boldsymbol{H}\mathbf{x} = \sum \lambda_i c_i^2$로 교차항 제거, 고윳값 부호로 PD/PSD/Indefinite·안장점 판별 |
| [특이값 분해](Math/특이값%20분해.md) | 작성 중 |

## 머신러닝

| 노트 | 핵심 내용 |
| --- | --- |
| [선형 회귀](머신러닝/선형%20회귀.md) | 가설 함수, 편향을 $x_0 = 1$로 흡수하기, MSE 비용함수, 경사하강법 업데이트 식 유도 |
| [왜 제곱오차를 쓰는가](머신러닝/왜%20제곱오차를%20쓰는가.md) | 정규분포 오차 가정의 최대우도 추정에서 제곱오차 도출, 헤시안 $\mathbf{X}^T\mathbf{X}$로 볼록성 증명 |
| [정규방정식](머신러닝/정규방정식.md) | $\boldsymbol{\theta} = (\mathbf{X}^T\mathbf{X})^{-1}\mathbf{X}^T\mathbf{y}$ 유도와 한계(계산량, 다중공선성, $m < n$) |

## 딥러닝

| 노트 | 핵심 내용 |
| --- | --- |
| [벡터 야코비안 곱(VJP)](딥러닝/벡터%20야코비안%20곱(VJP).md) | $\mathbf{y} = \mathbf{X}\mathbf{W}$의 역전파를 야코비안으로 직접 계산해 $\mathbf{X}^T \frac{\partial L}{\partial \mathbf{y}}$를 얻고, VJP의 복잡도 이점 비교 |

## 노트 간 흐름

```mermaid
flowchart LR
    G[그래디언트] --> J[야코비안 행렬]
    J --> H[헤시안 행렬]
    T[테일러 전개] --> H
    G --> LR[선형 회귀]
    LR --> SQ[왜 제곱오차를 쓰는가]
    H --> SQ
    SQ --> NE[정규방정식]
    J --> VJP[벡터 야코비안 곱]
    T --> NR[뉴턴-랩슨법]
    H --> NR
    NE --> NR
    EVD[고윳값 분해] --> EH[고윳값 분해와 헤시안 행렬]
    H --> EH
    EVD --> SVD[특이값 분해]
```
