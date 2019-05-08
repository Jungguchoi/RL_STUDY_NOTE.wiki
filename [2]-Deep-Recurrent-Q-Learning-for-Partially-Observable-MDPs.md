* Algorithm : Deep Recurrent Q-Learning (DRQN)
* 논문 링크 : https://arxiv.org/pdf/1507.06527.pdf
* 2017년도 1월 11일 published
* 참고자료 링크 : https://jay.tech.blog/2017/02/06/deep-recurrent-q-learning/

## Introduction
<pre>
1. 최근 새롭게 제시된 DQN 에이전트는 사람 수준의 성능을 보여주었음.
   (현재 state에 대한 가능한 action의 Q-value를 estimation하는 것)

2. 하지만, DQN은 제한된 과거의 state의 갯수에 제한되는 특징을 가지고 있음.
   (직전의 4개의 state만을 input으로 활용)

3. 그러므로, 직전의 4개 state들 보다 정보량을 더 필요로 하는 게임은 master가 힘드며,
   MDP 대신 Partially-observable Markov decision process(POMDP)가 됨.
   (real-world task들은 POMDP인 것이 많음)

4. 저자들은 위 한계점을 극복하기 위해서 기존 DQN 에이전트에 LSTM구조를 추가한 
   새로운 Deep Recurrent Q-Network(DRQN)이라는 에이전트를 제시하고자 함.
   (DQN구조에 recurrency 요소를 추가)


5. Deep Q-learning

5-1) DQN은 세타라는 파라미터를 가진 뉴럴넷을 활용하여 Q-value를 approximation하도록
     구성한 모델임.

5-2) 미분가능한 loss function을 minimize 하도록 뉴럴넷의 파라미터를 업데이트 해나감.

5-3) replay memory, target network, adjusted learning-rate 이렇게 3가지 테크닉을
     적용하여 stable한 학습이 가능토록 함.
<div>
<img width="762" alt="dqn_loss_fuct" src="https://user-images.githubusercontent.com/35019316/57384584-d8cbd100-71eb-11e9-812d-91ac50c847d3.png">
</div>

6.Partial Observability

6-1) real-world env에서는 Markov property를 유지하기 힘듬.

6-2) Partial Observable Markov Decision Process(POMDP) 대한 설명
  - 6개의 tuple로 구성
<div>

</div>
  - o는 partial observation에 대한 확률분포를 의미
  - 


</pre>