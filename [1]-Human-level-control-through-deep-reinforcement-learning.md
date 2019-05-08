* DQN 관련 논문은 2가지가 있습니다. 첫째는 2013년 NIPS tutorial의 자료이고 두번째는 발전되어 2015년도에 Nature에 실린 논문입니다.
* (제 정리노트에서는 2015년도 논문을 기반으로 내용을 정리하겠습니다)
* Algorithm : DQN
* 논문 링크(2013년도 NIPS) : https://www.cs.toronto.edu/~vmnih/docs/dqn.pdf
* 논문 링크(2015년도 Nature) : https://www.nature.com/articles/nature14236
* 참고자료1 링크 : https://curt-park.github.io/2018-05-17/dqn/
* 참고자료2 링크 : http://sanghyukchun.github.io/90/


## Introduction 
<pre>
1. 강화학습은 에이전트가 환경에서 그들의 control을 어떻게 최적화하는지에 대한 이론적 해석을 제공하였음.  

2. 하지만, 강화학습을 real-world의 complexity에 적용하기에는 제한점이 존재.
   (에이전트는 환경이 제공하는 high-dimentional sensory input으로 부터 학습을 해야함)

3. 근래 Deep-learning의 발전을 통해 raw sensory data로부터 
   most abstract representation의 학습이 가능한 방법들이 제시되었음.
   (CNN - convolutional filter 사용하는 ANN)

4. 저자들은 Deep learning과 강화학습을 결합하여 
   Deep Q-network라 명명하는 새로운 에이전트를 제시하고자 함.
   (high-dimentioal sensory input을 학습 가능한 에이전트)
</pre>

## Methods 
<pre>
1.강화학습의 Basic framework
<div>
<img width="590" alt="RL_framework" src="https://user-images.githubusercontent.com/35019316/57204301-d9007c80-6ff1-11e9-876d-5abc8798ef17.png">
</div>

1-1) 에이전트는 환경으로부터 받은 Observation, Reward, 그것을 기반으로 선택하는 Action을 
     통해 환경과 서로 상호작용함.

1-2) 에이전트는 cumulative future reward를 최대화하는 action을 선택하도록 학습하는것을 
     목표로 함. 
     (본 연구에서 저자들은 optimal action-value function을 approximation 하기 위해서 
      deep convolutional neural network를 적용)

<div>
<img width="1246" alt="optimal_Q_funct" src="https://user-images.githubusercontent.com/35019316/57204578-b2dbdc00-6ff3-11e9-85ae-09fb310068a0.png">
</div>

2. image 대한 Preprocessing

2-1) 현재 encoding 중인 image와 이전 단계의 image에서 가장 큰 색상값을 취함.
     (아타리게임에서 짝수 frame과 홀수 frame에서 번갈아 보여주는 화면을 하나의
      화면에 표시하도록 하기 위하여)

2-2) RGB 요소 중 밝기를 의미하는 Y 채널만을 추출하고, 84x84 사이즈로 rescale.

3. model architecture

3-1) 기존 접근방식은 history-action pair를 input, Q value를 output으로 설정하였으나
     하나의 action을 계산하기 위한 연산량이 증가하여 비효율적임.
     대신, state를 input, action에 대한 Q value를 output으로 설정.

3-2) input: 84x84x4 image
     첫번째 hidden layer: 32개의 8x8 filter, stride 4 + rectifier non-linearity
     두번째 hidden layer: 64개의 4x4 filter, stride 2 + rectifier non-linearity
     세번째 hidden layer: 64개의 3x3 filter, stride 1 + rectifier non-linearity
     마지막 hidden layer: 512개 길이의 fully connected layer
     output: action 갯수

<div>
<img width="846" alt="dqn_network" src="https://user-images.githubusercontent.com/35019316/57227658-e72fb680-704c-11e9-96cc-5be96a6b2f1f.png">
</div>

4. Training detail

4-1) Reward clipping:
     positive reward를 +1로 negative reward를 -1, unchanged reward를 0으로 고정
     (여러 게임에 동일한 learning rate 적용이 가능하게 됨) 

4-2) frame-skipping technique:
     모든 frame을 agent에게 제공하지 않고, k개의 frame만 제공하며 마지막 frame은 반복하여
     제공
     (agent가 action selection 위해 사용하는 연산량보다 emulator의 one-step이 연산량
      이 훨씬 적기 때문에 연산량의 효율 증가)

5. Training algorithm for Deep Q-network with background

5-1) 강화학습은 non-linear function approximator(NN) 적용시 unstable하고 diverge 
     한다는 사실이 알려져 있음

5-2) 위에서 제시한 문제점들의 원인으로 알려진 것은 observation sequence간의 correlation
     이 원인으로 작용
     (target value와 현재 value간의 correlation으로 인해서 매번의 action 후 data 
      distribution에 상당한 변화를 주고 최적화에 방해가 됨)

5-3) Experience replay, Target network라는 2가지 추가적인 방법을 적용하여 문제를 해결

5-4) Experience replay 란, 에이전트가 학습하는 동안 경험한 (s,a,r,s')들을 따로 저장하여 
     두고, 그곳에서 random 하게 샘플링하여 에이전트 학습에 활용하는 기법
     (결과적으로 sequence내 correlation을 줄이게 됨)

5-5) Target network란, 동일한 네트워크를 만들어 놓고 일정 학습을 진행한 후에 주기적으로 
     update를 함으로써, target Q-value를 고정하는 효과를 줌
     (이 역시 correlation을 줄이는 효과)

<div>
<img width="863" alt="dqn_algorithm_training" src="https://user-images.githubusercontent.com/35019316/57228699-63c39480-704f-11e9-8c8b-d27465e853c9.png">
</div>

6. DQN의 Loss function

<div>
<img width="977" alt="dqn_loss_function1" src="https://user-images.githubusercontent.com/35019316/57382601-378f4b80-71e8-11e9-9ef5-8cdbcb41435e.png">
</div>

<div>
<img width="992" alt="dqn_loss_function2" src="https://user-images.githubusercontent.com/35019316/57382602-3827e200-71e8-11e9-92ab-c631e036f438.png">
</div>

</pre>

## Result
<pre>
1. Agent 학습을 확인하기 위한 지표들

1-1) Agent의 average score-per-episode와
            average predicted Q-value를 비교
<div>
<img width="939" alt="dqn_learning_indices" src="https://user-images.githubusercontent.com/35019316/57229128-53f88000-7050-11e9-9e0a-f1d111d93ffe.png">
</div>
1-2) agent 학습의 지표로써, score와 Q-value도 함께 비교가 필요하다!
     (agent의 목표는 value function을 최대화 하는 것이므로!)

2. 사람이 실행한 게임의 score와 비교
<div>
<img width="612" alt="dqn_human_result" src="https://user-images.githubusercontent.com/35019316/57229431-07fa0b00-7051-11e9-9dee-ca0fe78877a8.png">
</div>

3. t-SNE 통해 DQN의 첫번째 hidden layer의 representation 시각화

<div>
<img width="840" alt="dqn_t_sne_result" src="https://user-images.githubusercontent.com/35019316/57229650-99697d00-7051-11e9-88f1-366d63c4d6c9.png">
</div>

3-1) figure의 색은 value를 의미 (빨간색은 높은 value를 의미)

3-2) 유사한 value를 가진 state들 끼리 mapping 된 결과를 보여줌.

</pre>

## Discussion
<pre>

1. 사전지식 없이 다른 환경에서 적용가능한 single architecture 를 제시

2. 딥러닝과 강화학습의 성공적인 결합을 보여줌

</pre>

## Self-feedback
<pre>
강점:
1) 기존에 한계점이었던 RL + DL을 target network와 experience replay로 해결!
한계점:
1) 오로지 아타리게임의 환경에 적용되었다는 점
   (문제가 scale-up 되면 알고리즘의 한계점 들어날것으로 예상) 

</pre>