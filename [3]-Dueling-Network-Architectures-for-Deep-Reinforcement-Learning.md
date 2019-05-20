* Algorithm: Dueling DQN
* 논문 링크: https://arxiv.org/pdf/1511.06581.pdf
* 2016년 4월 5일 published
* 참고자료 링크: https://bluediary8.tistory.com/9

## Introduction
<pre>
1. 최근 딥러닝과 강화학습을 결합하여 훌륭한 연구성과들을 이루어 냈음.
   (DQN, AlphaGo..)

2. 하지만, 대부분의 연구에서 많이 알려진 뉴럴넷의 구조를 활용하여 접근하였음.
   (CNN, MLP, LSTM, Autoencoder)

3. 본 연구의 저자들은 model-free RL에 적합한 새로운 뉴럴넷 구조인
   Dueling architecture를 제시하고자 함.
<div>
<img width="717" alt="duelingdqn_architecture" src="https://user-images.githubusercontent.com/35019316/57588845-c4723600-7555-11e9-8092-8f9922a6f381.png">
</div>

4. Deuling architecture는 state-value function과 action에 
   대한 advantage function 2가지를 따로 estimation하는 구조임.

5. 직관적으로 설명해보자면, 개별 state에 대해서 action에 대한 영향들을
   학습하는 것과는 무관하게 어떠한 state가 valuable한지 아닌지를 학습
   할수 있는 장점을 지님.

6. Related Work
- value와 advantage function을 분리하여 적용하는 개념은 이미 1993년도
  Baird라는 연구자의 연구로부터 제시된 개념임.
- 그 후로 1995, 1996년도에 관련 후속연구가 있었음.
  (advantage updating 등등..)
- 하지만, 본 연구에서는 선행연구에서와는 다르게 모델 구조 자체를 분리하여 개념을
  적용하는 것으로 무수한 model-free RL에 적용이 가능함.
- Policy gradient 분야에서 시작한 advantage function에 대한 연구는 
  많은 선행연구들이 존재.
- 본 연구와 유사한 흐름을 적용한 선행연구는, policy gradient에서 분산을 줄
  이기 위해서 advantage function을 적용한 Schulman et al.(2015) 연구
  가 있음.
</pre>

## Background
<pre>
1. sequential decision making setup을 한 상황을 고려해보자.
   (강화학습의 기본적인 framework)

2. 에이전트는 expected discounted return을 maximize 해야함.
   (에이전트의 목표)

3. 에이전트가 stochastic policy를 따를때, state-action pair
   (s,a)와 state s는 아래와 같이 정의할 수 있음.
<div>
<img width="943" alt="dueldqn_value_function" src="https://user-images.githubusercontent.com/35019316/57738815-fc12e680-76eb-11e9-9357-0c435b1f9b60.png">
</div>
4. dynamic programming을 통해서 state-value function
   (Q-function)을 recursively 풀수 있음.

5. 우리는 optimal Q-function을 아래와 같이 정의할수 있으며,
<div>
<img width="653" alt="스크린샷 2019-05-15 오전 8 37 36" src="https://user-images.githubusercontent.com/35019316/57739014-e05c1000-76ec-11e9-8ad8-ffec9a676bc9.png">
</div>
   위 수식은 다음 두 조건을 따름.
<div>
<img width="512" alt="스크린샷 2019-05-15 오전 8 38 03" src="https://user-images.githubusercontent.com/35019316/57739012-dfc37980-76ec-11e9-8304-00a3e2e7393e.png">
<img width="1012" alt="스크린샷 2019-05-15 오전 8 37 48" src="https://user-images.githubusercontent.com/35019316/57739013-e05c1000-76ec-11e9-9990-2153251dd86b.png">
</div>

6. 위 정의에 따라 optimal Q function을 bellman equation으로
   풀어본다면 아래와 같음.
<div>
<img width="921" alt="스크린샷 2019-05-15 오전 8 38 12" src="https://user-images.githubusercontent.com/35019316/57739011-dfc37980-76ec-11e9-8b57-e4d1fbc32069.png">
</div>

7. 또한, Q-function과 value와 관련된 중요한 함수인 advantage 
   function가 있음.
<div>
<img width="622" alt="스크린샷 2019-05-15 오전 8 38 21" src="https://user-images.githubusercontent.com/35019316/57739010-dfc37980-76ec-11e9-8372-63625805c865.png">
</div> 
8. 직관적으로 설명하자면, 특정 state s가 얼마나 좋은지에 대해서 
   value function V가 판단할수 있도록 함.
   (Q function에서 state의 value를 뺀 것이 advantage func.)

9. Deep Q-network
  - Q function을 parameter theta를 통해 parameterize한것이
    DQN임.

  - DQN의 loss function은 아래와 같이 정의되고, iteratively
    optimize됨.
<div>
<img width="923" alt="스크린샷 2019-05-15 오전 8 46 48" src="https://user-images.githubusercontent.com/35019316/57739311-16e65a80-76ee-11e9-8112-4193e353b2b1.png">
</div>
  - target network와 experience replay를 통해 기존 한계점으로 
    지적되던 sample간 correlation을 해결하고자 하였으며, 반영된
    loss function은 아래와 같음.
<div>
<img width="1070" alt="스크린샷 2019-05-15 오전 8 50 06" src="https://user-images.githubusercontent.com/35019316/57739426-7d6b7880-76ee-11e9-88fd-69677e4e650e.png">
</div>

10. Double Deep Q-network
  - DQN의 문제점으로 지적되었던 over-estimation을 해결하기 위해
    Double Q-learning을 적용
    (추후 이 논문도 정리할 계획입니다)

  - DDQN의 loss function은 아래와 같음.
    (단순히 DQN에서 target만 변화한 형태)
<div>
<img width="1000" alt="스크린샷 2019-05-15 오전 8 54 09" src="https://user-images.githubusercontent.com/35019316/57739567-0e425400-76ef-11e9-8ee7-edab9bc490c2.png">
</div>

11. Prioritized Replay
  - 중요한 포인트는, high expected learning progress
    (기준은 TD-error)를 보이는 experience tuple들의 
    replay probability를 증가시키는 것.
</pre>

## The Dueling Network Architecture
<pre>
1. 본 연구에서 제시하는 모델 구조의 장점은 많은 state에서 개별 action에 대한
   value를 estimation할 필요가 없음.
   (하지만, 많은 bootstrapping based algorithm들은 value를 estimat
   ion하는 것이 굉장히 중요함)

2. original DQN구조의 마지막 fully connected layer를 두가지 흐름으로 
   대체하며(value + advantage function), 최종적으로 다시 흐름이 합쳐져
   single Q-function 값을 output으로 내뱉음.

3. 결국, 기존 DQN 모델구조와 output이 동일하기 때문에 여러 기존 부가적인 알
   고리즘들을 적용 가능한것이 장점임.

4. 앞선 모델 구조를 수식으로 정리하면 아래와 같음.
<div>
<img width="923" alt="dueling_dqn_수식" src="https://user-images.githubusercontent.com/35019316/57970294-84c6a680-79ba-11e9-9433-743a7dc58d65.png">
</div>

5. 하지만, 앞선 수식과 같은 형태의 모델구조에서는 V와 A가 개별적으로 estima
   tion한다고 확인할수 없는 구조임.
   (결국 parameter가 업데이트 될때는, true Q-function을 target으로
   업데이트를 진행할 것이기 때문에)

6. 저자들은 여러 variation을 시도하며 아래 수식과 같음.
<div>
  1)
<img width="794" alt="dueling_dqn_variation1" src="https://user-images.githubusercontent.com/35019316/57970369-7a58dc80-79bb-11e9-9d16-0074c3955aa6.png">
</div>
<div>
  2)
<img width="793" alt="dueling_dqn_variation2" src="https://user-images.githubusercontent.com/35019316/57970370-7af17300-79bb-11e9-813d-6fbf60d29dba.png">
</div>
  (실험에서는 2번 수식을 사용하여 진행)

7. 위와 같은 수식의 모델을 적용시, action이 optimal한 deterministic
   action*이라면 A항은 0이 되므로 좌변의 Q-funtion항은 우변의 Advant
   age항과 같도록 수식이 정리됨.

8. 결과적으로, 아무 action이나 선택을 하여도 상관없는 state에서는 advan
   tage항이 무의미해진다는 것을 의미하고 에이전트가 올바른 action을 선택하
   였을 시, advantage항이 사라지게 됨.

9. 예시를 참고.
<div>
<img width="479" alt="dueling_dqn_example" src="https://user-images.githubusercontent.com/35019316/57970516-f6075900-79bc-11e9-9a12-6a17639842af.png">
</div>
</pre>

## Experiments
<pre>
1. Policy evaluation
 - corridor 환경을 활용
 - single stream과 double stream architecture를 비교함.
 - 결과는 아래와 같음(세부적인 실험 셋팅은 논문 참고).
<div>
<img width="1241" alt="deuling_dqn_exp1" src="https://user-images.githubusercontent.com/35019316/57970584-e0466380-79bd-11e9-8d2c-15df20572256.png">
</div>

2. General Atari Game-playing
 - 57개의 아타리게임에 적용하여 성능을 비교하고자 함.
 - 실험의 기본 setup은 van Hasselt et al.(2015)논문을 따름.
 - dueling network 학습 시 DDQN알고리즘을 적용함.
 - 선행연구의 DQN과 동일한 구조를 적용하였고, gradient clipping
   을 추가적으로 적용함.
 - 비교할 모델로 single stream 구조의 모델을 적용함.
 - 실험은 random starting point에서 30번의 no-op action을
   에이전트가 진행 후 score를 비교함.
<div>
<img width="677" alt="스크린샷 2019-05-21 오전 7 03 44" src="https://user-images.githubusercontent.com/35019316/58054807-b6946480-7b96-11e9-8601-4cb4813563fc.png">
</div>
 - 57개 게임에서의 평균 score를 비교한 결과는 아래와 같음.
<div>
<img width="654" alt="스크린샷 2019-05-21 오전 7 04 11" src="https://user-images.githubusercontent.com/35019316/58054806-b5fbce00-7b96-11e9-82f4-c515670c4f7c.png">
</div>
 - 선행연구의 모델보다 improvement된 정도를 비교한 결과는 아래와 같음.
<div>
<img width="663" alt="스크린샷 2019-05-21 오전 7 03 58" src="https://user-images.githubusercontent.com/35019316/58054805-b5fbce00-7b96-11e9-9fb5-933a3f341ebe.png">
</div> 

3. Robustness to human starts.
 - 30번의 no-op action 후 평가의 단점은 에이전트가 아타리 게임을 학습
   하기에 어려울 수 있다는 것임.
 - human expert trajectory 중 100개의 starting point를 샘플링
   하여 그 지점을 시작점으로 적용하고 그 지점 이후로 108,000 프레임 후
   에피소드에 대한 평가를 진행함.
   (위 실험 셋팅을 Human Start라 명명)
 - 실험 결과는 위 table1에 포함.

4. Combining with Prioritized Experience Replay
 - dueling network 구조는 다른 algorithmic improvement기법들과
   쉽게 결합이 가능함.
 - prioritized experienced replay와 deuling network를 결합하
   여 그 성능을 확인하고자 하였음.
 - 나머지 기본 모델 구조는 위 실험들과 동일하게 진행함.
 - PER은 rank-based sampling을 적용하여 진행함.
 - 결과는 아래와 같음.
<div>
<img width="591" alt="스크린샷 2019-05-21 오전 7 29 26" src="https://user-images.githubusercontent.com/35019316/58055896-3b34b200-7b9a-11e9-8684-241a634e61f2.png">
</div>

5. Saliency maps
 - value, advantage stream의 역할에 대한 이해를 위해 saliency
   map을 적용함.
   (Simonyan et al.2013)
 - 적용 결과는 위 Figure2와 같음.
   (결국 시각화 후 해당 stream의 기능을 확인한듯)
</pre>

## Discussion
<pre>
1. dueling network 구조의 장점은 state-value function을 효율적
   으로 학습이 가능하다는 점임.

2. Q-value의 magnitude에 덜 민감하게되어 학습에 용이.
   (에이전트가 action을 선택할 때, 두가지 선택지 사이의 차이가 너무 
   크면 기본 셋팅과는 다르게 greedy policy와 같게 돌연 변하는 현상이
   있다고 함) 
</pre>

## Conclusion
<pre>
1. 새로운 아키텍쳐를 제시함.

2. 기존 algorithmic improvement기법을 적용하여 결과를 확인함.

3. 앞선 실험의 결과를 근거로 본 알고리즘이 다양한 도메인에서 SOTA
   가 될수 있음을 제시.
</pre>

## Self-feedback
<pre>
1. 강점: 새로운 아키텍쳐를 제시하고, 여러 실험을 통해 성능을 제시.

2. 단점: ????(아직은 배움이 부족하여...ㅠ)

</pre>
