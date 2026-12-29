# 최적화

결론은 [VAE](VAE(미완).md)에서 ELBO를 최대화하는 것이 최적화의 방향성이다. 우선 미분하기에 앞서 ELBO 식을 더 풀어써보자.

```math
\text{ELBO} = \mathbb{E} \left[
\log P(x^{(i)} | z^{(i)} ; \mathbf{\theta})
\right] -

D_{KL}(q_{\phi}(z | x) \Vert P(z; \theta))
```

하나씩 살펴보자. 우선 입력 데이터를 일반적인 VAE에서는 평균이 $f(z)$, 분산이 1인 정규분포라고 가정한다. 쉽게 말해 취향 분포인 $z$를 다시 디코더에 통과시킨 것이 $x$일 것이라고 기대하는 것이 AE이지만, 백색 노이즈가 포함된다고 가정하는 것이다. 따라서 식은 다음과 같이 쓸 수 있다.

```math
P(x^{(i)} | z^{(i)} ; \mathbf{\theta}) =

\mathcal{N}(f_{\theta}(z^{(i)}), \mathbf{I}) =

\frac{1}{(2\pi)^{\frac{d}{2}}} \exp(-\frac{1}{2} \Vert x^{(i)} - f_{\theta}(z^{(i)}) \Vert_{2}^{2}) \\[0.6em]

\log P(x^{(i)} | z^{(i)} ; \mathbf{\theta}) =

(-\frac{1}{2} \Vert x^{(i)} - f_{\theta}(z^{(i)}) \Vert_{2}^{2}) + \log \frac{1}{(2\pi)^{\frac{d}{2}}} \\[0.6em]
```

미분하는데 상수항은 의미가 없으므로 오차항만 남기자.

```math
\log P(x^{(i)} | z^{(i)} ; \mathbf{\theta}) =

(-\frac{1}{2} \Vert x^{(i)} - f_{\theta}(z^{(i)}) \Vert_{2}^{2})
```

미분하면 다음과 같다.

```math
\nabla_{\theta} \log P(x^{(i)} | z^{(i)} ; \mathbf{\theta}) =

(x^{(i)} - f_{\theta}(z^{(i)}))^{T} \frac{\partial f_{\theta}(z^{(i)})}{\partial \theta} \\[0.6em]

\nabla_{\phi} \log P(x^{(i)} | z^{(i)} ; \mathbf{\theta}) =

\frac{\partial L}{\partial \phi} = \frac{\partial L}{\partial f_{\theta}(z^{(i)})} \frac{\partial f_{\theta}(z^{(i)})}{\partial z^{(i)}} \frac{\partial z^{(i)}}{\partial \phi}
```

그런데 $z$값은 인코더가 뱉은 가우시안 분포의 파라미터로부터 랜덤하게 뽑은 값이었다. 랜덤은 미분이 가능하지 않다. 따라서 관계를 다음과 같이 만들어준다.

```math
z = \mu + \sigma \odot \epsilon, \epsilon \sim \mathcal{N}(0, 1)
```

그럼 다음과 같이 미분이 가능하다.

```math
\nabla_{\phi} \log P(x^{(i)} | z^{(i)} ; \mathbf{\theta}) =

\frac{\partial L}{\partial \phi} = \frac{\partial L}{\partial f_{\theta}(z^{(i)})} \frac{\partial f_{\theta}(z^{(i)})}{\partial z^{(i)}} \frac{\partial z^{(i)}}{\partial \phi}\\[0.6em]

= \frac{\partial L}{\partial f_{\theta}(z^{(i)})} \frac{\partial f_{\theta}(z^{(i)})}{\partial z^{(i)}} \frac{\partial z^{(i)}}{\partial \mu} \frac{\partial \mu}{\partial \phi}
+ \frac{\partial L}{\partial f_{\theta}(z^{(i)})} \frac{\partial f_{\theta}(z^{(i)})}{\partial z^{(i)}} \frac{\partial z^{(i)}}{\partial \sigma} \frac{\partial \sigma}{\partial \phi} \\[0.6em]

= \frac{\partial L}{\partial z^{(i)}} \cdot \left( 
\frac{\partial z^{(i)}}{\partial \mu} \frac{\partial \mu}{\partial \phi}
+ \frac{\partial z^{(i)}}{\partial \sigma} \frac{\partial \sigma}{\partial \phi}
\right)
```

[KL 발산](KL%20Divergence.md)도 미분해보자. 정규분포로 가정했으므로 다음과 같이 쓸 수 있다.

```math
D_{KL}(q_{\phi}(z | x) \Vert P(z; \theta))

= D_{KL}(\mathcal{N}(\mu(x), \Sigma(x)) \Vert \mathcal{N}(0, 1)) \\

= \frac{1}{2} \sum_{j}(\mu_{j}^2 + \sigma_{j}^{2} - 1 - \ln\sigma_{j}^{2}) \\[0.6em]

\nabla_{}
```
이제 ELBO 자체에 대해 정리할 수 있다. 연속값에 대한 적분은 불가능하므로, 이를 샘플링을 통해 근사한다. 따라서 다음과 같다.

```math
\nabla_{\theta} \text{ELBO}

= (x^{(i)} - f_{\theta}(z^{(i)}))^{T} \frac{\partial f_{\theta}(z^{(i)})}{\partial \theta}
```