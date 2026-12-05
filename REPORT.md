# Can we predict which driving demonstrations help a model?

We tested whether a **Bayesian influence function (BIF)** can predict what happens when a training example is given more weight. A positive score predicts an improvement in the chosen test measure. We checked these predictions by restarting training from the same saved model and optimiser state, changing example weights, and replaying the same batches. The experiments use HighwayEnv, a driving simulator.

**Main finding.** BIF tracked changes to its own statistical model better than changes to the trained driving model. We found no verified example for which reweighting clearly helped early in training and hurt later. The passing and overtaking tests also showed that the scripted demonstrations and choice of evaluation task matter.

## 1. Following a slower car

The model learned brake, coast, and accelerate from 4,096 recorded decisions by a scripted driver over 128 single-lane episodes. A fully connected network took ten kinematic inputs, used two 64-unit ReLU hidden layers, and returned three action scores. We trained it by minimising cross-entropy with the scripted actions.

An example from episode 11000 shows what one demonstration contains. The simulator recorded decisions four times per second. The table shows every fourth row, and gap means centre-to-centre distance.

| Time (s) | Speed of controlled car (m/s) | Gap to lead car (m) | Scripted action |
| ---: | ---: | ---: | --- |
| 0 | 22.42 | 36.36 | Accelerate |
| 1 | 24.22 | 27.64 | Coast |
| 2 | 24.22 | 18.19 | Brake |
| 3 | 18.22 | 11.55 | Brake |

We measured collisions over eight-second test drives. Separately, we estimated the probability the model assigned to first actions that avoided a collision in a two-second simulation. That short simulation used the scripted driver after the first action. This probability was the quantity BIF tried to predict.

The first setup was too difficult for the scripted driver, which crashed on 6 of 96 test drives with shorter gaps and faster closing speeds. We changed the test conditions, training budget, and action-selection rule together. In the revised setup, both the scripted driver and the final trained model crashed on 1 of 96 shifted test drives. The model's short-horizon score was already 0.9989 at the final checkpoint.

### Did BIF predict the effect of changing the weights?

| Experiment | What we found |
| --- | --- |
| Check the estimator against a known answer | In four one-parameter examples, the sampled estimates were within 4.9–7.7% of the numerical reference. |
| Change weights in the statistical model around the final checkpoint | Across eight selected groups, predicted and measured changes had a Spearman rank correlation of 0.88. For the five examples with the strongest negative scores, BIF predicted −0.000342 improvement per unit increase in weight. The measured change in the statistical model was −0.000143. |
| Change weights during actual training | Across 48 examples, the correlation was 0.13 for BIF and 0.31 for the checkpoint gradient. The 95% interval for BIF was [−0.28, 0.45]. None of the 48 effects exceeded 0.0001 in absolute change per unit weight. Each group intervention produced one collision over the same 96 test drives. |
| Look for changes in direction during training | Between 60 and 600 updates, 984 of 4,096 point estimates changed sign. None cleared both the interval and practical magnitude requirements. |
| Guarantee each changed example is seen | In a follow-up, each example appeared twice per continuation branch, over 128 updates. At checkpoint 180, BIF correlations on the 24 randomly selected examples were +0.24 and −0.13 for the two weight changes. Both intervals crossed zero. At checkpoint 600, no effect cleared the practical threshold. |

A control that changed five braking labels to accelerate also failed to produce the expected negative effect. The shared collision count, small weight effects, and one training seed limit what this study can say about training data and safety. [Following results](results/pilot-revised/interventions.csv) · [Weight-change follow-up](results/fidelity-followup/summary.json) · [Follow-up uncertainty](results/fidelity-followup/representative_uncertainty.json)

### Could an unusual starting condition also be dangerous?

We compared three ways to score a starting condition: an activation-based rarity score called **commonality**, distance to the five closest training examples, and inverse time to collision under constant speeds. A low commonality score means the model activated a less typical set of hidden units for its predicted action. A condition is unusual when it differs from the training data. We measured safety separately by recording collisions, or by checking whether changing the first action changed the collision outcome.

For the model after 180 updates, the correlations with collisions on 96 shifted test drives were −0.11 for lower commonality, +0.24 for greater nearest-neighbour distance, and +0.30 for shorter estimated time to collision. Each score describes the starting condition. The collision can occur later in the drive. [Correlation figure](results/evidence-figures/point_safety_correlation.png)

We also compared **whole datasets**. Each comparison used 64 starting conditions per set and measured initial gap, closing speed, and speed of the lead car. Both Normalised Magnitude Distance and maximum mean discrepancy separated the shifted test set from training and the same-range test set. The shifted set was designed to have shorter gaps and faster closing speeds. Both measures compare pairwise similarities between starts. The four settings on the horizontal axis vary how quickly similarity falls as conditions differ. [Dataset comparison figure](results/evidence-figures/bank_distances.png)

In a separate experiment, we added an artificial input that matched the scripted braking decision 90% of the time in one training set and 50% in the control. Changing that input increased braking probability by 0.453 on average for the first model. Reversing the correlation increased collisions from 4 to 36 out of 96. This input was a deliberate way to test reliance on a known correlation. It has no physical or sensor interpretation. BIF-guided downweighting improved outcomes relative to random downweighting on that test set, although the model remained slightly more sensitive to the artificial input. [Shortcut experiment](results/pilot-revised/figures/shortcut_and_safety.png) · [Weight-change comparison](results/pilot-revised/figures/shortcut_interventions.png)

## 2. Passing a stopped car

We used a two-lane highway with a stopped car and a clear passing lane. The scripted lane change succeeded in 12 of 12 checks. Staying in lane caused 12 collisions. The first trained model always chose to stay in lane. After giving the two observed actions equal total weight during training, the model completed all 24 test passes at 80 updates in each weight-change condition.

The signed influence figure shows an example readers can inspect. At the start of episode 25000, the scripted driver changed lanes to pass the stopped car. BIF predicted that putting more weight on this decision would improve the held-out action loss after 10 updates (+0.000421) and worsen it after 80 updates (−0.00355). We then reduced the weights of three consecutive decisions from that episode together. Measured loss improved at both checkpoints, and reducing the weights of three decisions from a randomly chosen episode gave almost the same results. The individual prediction remains unverified. [Per-decision influence figure](results/evidence-figures/signed_training_influence.png) · [Measured weight-change effects](results/passing-balanced/effects.csv)

## 3. Overtaking with oncoming traffic

HighwayEnv's built-in TwoWay environment adds opposing traffic. Both trained models used the same demonstrations and relative positions, velocities, and headings for up to six vehicles. The first model flattened these inputs. The second used two attention heads to combine information about the visible vehicles.

| Model | Completed passes out of 48 | Collisions out of 48 |
| --- | ---: | ---: |
| Scripted driver, best of four simulated attempts | 7 | 41 |
| Fully connected network | 0 | 48 |
| Network with vehicle attention | 15 | 33 |

Only 32 of 128 training episodes supplied collision-free demonstrations. These results describe one simulated test with limited training data. We did not estimate BIF for the attention model. [Overtaking results](results/two-way-pilot/summary.json)

## What would justify a larger study?

A larger study needs a repeatable demonstration that changing the weight of an identified example or manoeuvre changes a held-out outcome. The current evidence leaves both the advantage over a simple gradient score and the predicted sign changes unconfirmed. The original LiDAR and ROS demo remains a separate reference. Colin Patterson's exact reinforcement-learning reference and the fourth data-quality dimension intended by the supervisor are still open questions. [Protocol](PROTOCOL.md) · [Literature](LITERATURE.md) · [Research log](RESEARCH_LOG.md) · [Reproduction commands](README.md)
