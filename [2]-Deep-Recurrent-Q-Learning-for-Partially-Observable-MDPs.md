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
<img width="438" alt="pomdp_1" src="https://user-images.githubusercontent.com/35019316/57385899-424cdf00-71ee-11e9-8500-99c55f78fb67.png">
</div>
  - o는 partial observation에 대한 확률분포를 의미
<img width="241" alt="pomdp_2" src="https://user-images.githubusercontent.com/35019316/57385900-424cdf00-71ee-11e9-876f-4bd60e4fb3d8.png">
  - vanilla Q-learning에서는 POMDP 조건을 구별하고 반영가능한 메커니즘이 없음.
    (MDP와 POMDP의 Q-value의 차이를 반영하지 못함)
<div>
<img width="517" alt="pomdp_3" src="https://user-images.githubusercontent.com/35019316/57385902-42e57580-71ee-11e9-8134-c332270101a7.png">
</div>
</pre>

## DRQN Architecture
<pre>
<div>
<img width="574" alt="drqn_architecture" src="https://user-images.githubusercontent.com/35019316/57458539-81416a00-72ac-11e9-9ff7-b2bc73e167aa.png">
</div>
1. 기존 DQN 구조에서 첫번째 fully connected layer를 recurrent LSTM layer로
   대체한 구조임.

2. 모델의 input으로 84x84의 전처리된 이미지를 사용함.

3. 마지막 linear layer를 통해서 개별 action에 대한 Q-value를 output으로 내뱉음.

4. Appendix A: alternative architecture
  - 여러 유사한 architecture를 Beam Rider 게임으로 evaluation함.
  - first non-convolutional layer를 LSTM layer로 대체한 architecture와
    first, second fully connected layer 사이에 LSTM layer를 추가한 architec
    ture를 비교하는 실험을 진행.
  - LSTM layer 후에 Rectifier layer 추가시 오히려 performance가 감소함.

<div>
<img width="481" alt="drqn_appendix_a_result" src="https://user-images.githubusercontent.com/35019316/57461074-51e12c00-72b1-11e9-89b8-6a367875c7bb.png">
</div>
  - LSTM의 recurrency에 frame stacking을 결합하여 실험을 진행함.
    (매 time step마다 4개의 latest frame들을 stack)
  - 하지만, 이론과 달리 performance가 증가하는 결과를 보여주지는 못함.

</pre>

## Stable Recurrent Updates
<pre>
1. 모델 구조 학습을 위해, 두가지 타입의 업데이트를 고려함.

2. Bootstrapped Sequential updates:
  - replay memory로부터 episode들을 선택함.
  - episode들의 시작점부터 업데이트를 시작함.

3. Bootstrapped Random Updates:
  - replay memeory로부터 episode들을 선택함.
  - episode의 random한 시점에서 부터 업데이트를 시작함.
  - unroll iteraion time-step까지 진행.

4. 두가지 타입의 업데이트 방법 비교 
  - sequential update는 LSTM 구조에 장점을 더해줌.
  - 하지만, sequential sampling experience는 DQN의
    random sampling 특성을 위반함.
  - random update는 random sampling 특성을 잘 유지하지만,
    LSTM 구조 측면에서는 단점임.
  - 실험결과, 두 방법은 성능 차이를 보이지는 않았으며, 본 연구에서
    는 random update 방법을 활용하여 진행함.
</pre>

## Atari Games: MDP or POMDP?
<pre>
1. 아타리게임을 DQN에 적용시 에이전트는 console-generated game
   screen만 의존함.

2. single game screen은 state를 결정하기에 정보량이 부족하여 가장
   최근의 4frame을 사용하여 추론.

3. DQN연구의 저자들은 input으로 쓰는 4frame이 partially observable
   한지 아닌지 확인하지 못하였음.

4. 본 연구의 저자들은 DQN의 input인 4frame의 partial observability
   를 보여주고자 함.
</pre>

## Flickering Atari Games
<pre>
1.  



</pre>