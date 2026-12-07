# Milestone M1 Pareto & Compression Ablation Report (RTX 5080, TinyStories 4K)

Controlled comparison across **Vanilla** and **7 PHOTON configurations** trained from scratch on identical TinyStories 4K BPE data ordering (`seq_len=512`, `batch_size=32`, `BF16`), evaluated identically at `prefix_len=64`, `eval_batches=64`, `eval_batch_size=16`, and autonomous inference `B=16, prompt=64, new_tokens=256`.

## Unified Comparison Table (All 8 Runs)

| Run | Hierarchy & Config | Ratio | Params (M) | Train Tok (M) | Train FLOPs | Wall (min) | Std Val PPL (full / cont) | RecGen Val PPL | `slot_0` NLL (PPL) | Non-`slot_0` NLL (PPL) | Decode tok/s (`B=16`) | State (MiB/sample) | Greedy `rep4` | Greedy `div2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`vanilla`** | Transformer (`12L, D=384`) | 1:1 | 26.16 | 100.0 | `1.63e+16` | 6.57 | **3.87 / 3.69** | N/A | N/A | N/A | 43,512.7 | 6.094 | 6.75% | 0.54 |
| **`photon_a1`** | `L=1, C=(4,), enc=(6,), dec=(6,)` | 4:1 | 25.08 | 100.0 | `9.01e+15` | 7.00 | **4.98 / 4.80** | N/A | **1.615 (5.03)** | **1.582 (4.87)** | 61,012.7 | 0.723 | **3.97%** | **0.64** |
| **`photon_a`** | `L=2, C=(4,4), enc=(3,3), dec=(3,3)` | 16:1 | 25.97 | 100.0 | `6.01e+15` | 7.87 | 14.15 / 13.64 | 122.65 | 4.365 (78.67)* | 2.039 (7.68)* | **510,585.6** | 0.110 | 55.42% | 0.26 |
| **`photon_a2`** | `L=2, C=(2,2), enc=(3,3), dec=(3,3)` | 4:1 | 26.06 | 100.0 | `8.36e+15` | 6.76 | 15.13 / 14.50 | 694.85 | 3.395 (29.81) | 2.003 (7.41) | 233,236.4 | 0.374 | 51.98% | 0.26 |
| **`photon_a3`** | `L=2, C=(4,4), enc=(2,2), dec=(6,2)` | 16:1 | 25.97 | 100.0 | `8.59e+15` | 8.51 | 13.61 / 13.11 | 136.12 | 4.342 (76.90) | 1.994 (7.34) | 357,556.0 | **0.086** | 55.56% | 0.27 |
| **`photon_a_272m`** | `L=2, C=(4,4)` (FLOP-matched) | 16:1 | 25.97 | 272.0 | `1.63e+16` | 14.10 | 11.33 / 10.84 | 134.63 | 4.096 (60.08) | 1.827 (6.22) | 499,379.5 | 0.110 | 42.72% | 0.33 |
| **`photon_b`** | `L=2, C=(4,4), alpha=0.3` | 16:1 | 25.97 | 100.0 | `6.01e+15` | 7.55 | 18.09 / 17.60 | 67.19 | — | — | 352,819.4 | 0.110 | 66.80% | 0.18 |
| **`photon_c`** | `L=2, C=(4,4), alpha=0.3, p=0.5` | 16:1 | 25.97 | 100.0 | `7.02e+15` | 8.73 | 35.31 / 35.01 | **44.99** | — | — | 439,063.9 | 0.110 | 86.64% | 0.06 |

*\*`photon_a` steady-state per-slot NLL (`pos >= 16`) measured in the P0 diagnostic (`slot_0=4.365 (78.67)`, slots 1–3 `[2.285, 1.950, 1.882]` -> mean `2.039 (7.68)`).*

## Slot-by-Slot Steady-State Cross-Entropy (`pos >= prod(C)`)

| Run | `slot_0` | `slot_1` | `slot_2` | `slot_3` | Overall Steady NLL (PPL) |
|---|---:|---:|---:|---:|---:|
| **`photon_a1`** (`L=1, C=(4,)`) | 1.615 (5.03) | 1.574 (4.83) | 1.584 (4.87) | 1.589 (4.90) | **1.590 (4.90)** |
| **`photon_a2`** (`L=2, C=(2,2)`) | 3.395 (29.81) | 2.003 (7.41) | — | — | 2.699 (14.86) |
| **`photon_a3`** (`L=2, C=(4,4)`) | 4.342 (76.90) | 2.248 (9.47) | 1.906 (6.73) | 1.827 (6.21) | 2.581 (13.21) |
| **`photon_a_272m`** (`L=2, C=(4,4)`) | 4.096 (60.08) | 2.054 (7.80) | 1.744 (5.72) | 1.683 (5.38) | 2.394 (10.96) |

## Controlled Conclusions

- **Compression ratio is NOT the primary bottleneck (`A1` vs. `A2`):** Both `photon_a1` (`L=1, C=(4,)`) and `photon_a2` (`L=2, C=(2,2)`) operate at **4:1 total compression**, yet `A1` achieves **`4.98` Val PPL (`3.97% rep4`)** with essentially zero chunk-boundary penalty (`slot_0=1.615` vs. `non_slot_0=1.582`), whereas `A2` collapses to **`15.13` Val PPL (`51.98% rep4`)** — worse than 16:1 `photon_a` (`14.15`).
- **Decoder capacity reallocation (`A3` vs. `A0`):** Reallocating layers between encoder and decoder (`enc=(2,2), dec=(6,2)`) in `photon_a3` only nudges standard Val PPL from `14.15` to `13.61`, leaving the `slot_0` cliff completely intact (`4.342`, PPL `76.90`). Because `A3` changes both encoder and decoder depths, it shows that this reallocation did not solve the problem without independently ruling out decoder capacity.
- **Training compute starvation is NOT the primary bottleneck (`A0-272M` vs. `Vanilla`):** Training `photon_a` for **272M tokens** (`1.63e+16` FLOPs — exact FLOP parity with Vanilla) improves Val PPL from `14.15` to `11.33`, but `slot_0` remains **60.08 PPL** (`4.096` nats) vs. `6.22` (`1.827` nats) on slots 1–3, with `42.72%` 4-gram repetition.
- **Consistent with the `L >= 2` Double-Shift Delay:** Every tested `L=2` configuration retains a large chunk-boundary loss spike (`slot_0 = 3.4–4.4` nats), consistent with the identified conditioning delay (`Converter[0]` right-shifting `recons[1]` a second time so `prefix_0[k] = expand(recons[1][k-1])`). A shift-only intervention (`predictive_parent`) will test whether that delay causes the quality degradation.

## Sample Autonomous Continuations (Greedy, 192 Tokens)

### Prompt 1: `Once upon a time, a little rabbit named Pip found a shiny red key`

- **`vanilla`** (`rep4=1.6%`, `dist2=0.85`): . Pip was very happy and wanted to show it to his best friend, a bird named Betty.\nPip said, "Betty, look what I found! Let's play with it!" Betty was excited and they started to play. They played with the red key, but then something unexpected happened.\nPip and Betty found a big, shiny rock. They were very surprised! They decided to keep the rock and play with it every day. And they lived happily ever after.Once upon a time, there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. She was very excited and wanted to see what was inside.\nLily opened the box and found a big, red ball. She was so happy! She played with the ball all day long. But then, something unexpected happened. The ball started to grow
- **`photon_a1`** (`L=1, C=(4,)`, `rep4=0.5%`, `dist2=0.88`): . He wanted to find out what was inside. He tried to open the lock, but it was too hard. He asked his friend, a bird named Betty, to help him.\n"Betty, can you help me open this lock?" asked Rosie. Betty said, "Yes, I can help you, but first, we need to ask for help."\nRosie and Betty went to the wise old owl. The owl told them to be careful and not to open the lock. Pip and Rolly were happy to learn about the lock. They took turns and played with the lock all day.\nThe next day, they found a big box. They opened the box and found a big, shiny treasure chest inside. Pandy and Rara were so happy. They knew they could always count on each other to help each other.Once upon a time, there was a little girl named Lily
- **`photon_a_272m`** (`L=2, C=(4,4)`, FLOP-matched, `rep4=31.2%`, `dist2=0.48`):  the ground. He He was very excited know what it was was very happy and was very happy and was very happy and was very special. was very special. was very special. was very special to was a special gift was a special gift was a special gift. He thought it. He thought it. He thought it. He thought it. He knew that "No, P "No, IShare,, I will beeep the bottle, I will be, I will not, I will be, I will be, I don't! I don't, I don't, it's not, "I don, the bird,, the bird,, the bird,.\nOne day. The bird said, "No,. He would say. He would say. The birds and. The birds and. They both laughed. They both laughed. They both fell and his mom were and his mom were and his mom were

### Prompt 2: `One sunny morning, Maya and her dog walked into the quiet forest and`

- **`vanilla`** (`rep4=17.5%`, `dist2=0.67`):  saw a big tree. Maya wanted to climb the tree, but her mom said, "No, Maya. You can't climb the tree."\nMaya was sad, but she listened to her mom. She climbed the tree and saw a big, red ball. Maya wanted to play with the ball, but her mom said, "No, Maya. You can't play with the ball."\nMaya was sad, but she listened to her mom. She went back to playing with her dog. They had a fun day in the quiet forest.Once upon a time, there was a little girl named Lily. She loved to play with her toys and have fun. One day, she found a big box in her room. She was very excited and wanted to see what was inside.\nLily opened the box and found a big, red ball. She was so happy! She played with
- **`photon_a1`** (`L=1, C=(4,)`, `rep4=13.8%`, `dist2=0.67`):  saw a big tree. She wanted to climb it, but she was too small.\n"Let's climb the tree," Maya said.\nThe dog barked and wagged his tail. Maya was happy. She climbed up the tree and looked around. She saw a big tree and a small pond.\n"Look, May!" she said.\nThe dog barked and wagged its tail. Maya smiled and said, "I'm going to climb the tree!"\nSo Maya climbed up the ladder and started to climb. She was so high! She was so high up!\n"I did it!" she said.\nThe dog barked and wagged his tail. Maria smiled and said, "I'm so happy you're able to climb the tree!"Once upon a time, there was a little girl named Lily. She loved to play outside in the sun. One day, she saw a big
- **`photon_a_272m`** (`L=2, C=(4,4)`, FLOP-matched, `rep4=39.2%`, `dist2=0.38`):  Maya was.\nMay. Maya. Maria. Maria. Maria.\nMar and it was so and the grass was and it was so and the sun was and the sun was and the sun was and it was very and the sun was and the sun was and the birds were and the grass. and the grass. and the grass. and the post..\n"What.\nThe two.\nThe two.\nThe two.\nThe two.\nThe two.\nThe two.\nThe twoThe two friends heardThe two friends heardThe owner of theThe owner of theThe owner of the"What is that"What is that"What are you"What is that"What are you"What are you"What are you\n"What are, what are you, and the lady, and he was and the dog., and she was, and she was
