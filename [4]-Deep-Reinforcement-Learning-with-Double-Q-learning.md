* Algorithm: Double DQN
* 논문 링크: https://arxiv.org/pdf/1509.06461.pdf
* 2015년 12월 8일 published
* 참고자료 링크: https://towardsdatascience.com/double-q-learning-the-easy-way-a924c4085ec3

## Introduction
<pre>
1. 강화학습에서의 목표는 cumulative future reward signal을 최적화하여 
   sequential decision problem을 해결하기 위한 good policy를 학습
   하는 것임.

2. 최근 가장 인기있는 알고리즘으로 Q-learning이 있으나, 알고리즘 내 maximi-
   zation step으로 인해 비정상적이게 높은 action value가 학습되는 경우가 
   있음.

3. 선행연구에서, overestimation은 
</pre>