# Homework template: the GRPO loss of one batch (Shao et al. 2024; PPO clip of Schulman et al. 2017)
# Copy to my_grpo.py and fix grpo_loss(). Check with: python check_grpo.py my_grpo.py
#
#   groups  -> list of groups; one group = all answers sampled for ONE question
#              one answer = dict(reward=float, new=[log p_new of each token], old=[log p_old of each token])
#              "old" = log-probability with which the sampler actually drew the token (behaviour policy)
#              "new" = log-probability under the learner's current weights
#   eps     -> PPO clip range (0.2)
#
# Return (loss, advantages): loss is the number to MINIMIZE, averaged over all tokens of the batch;
# advantages[g][i] is the advantage of answer i of group g: (reward - group mean) / (group std + 1e-4).
import math


def grpo_loss(groups, eps=0.2):
    rewards = [a["reward"] for g in groups for a in g]
    mu = sum(rewards) / len(rewards)                       # BUG: mean and std over the whole batch
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / len(rewards))
    advantages = [[(a["reward"] - mu) / (sd + 1e-4) for a in g] for g in groups]
    total, ntok = 0.0, 0
    for g, adv in zip(groups, advantages):
        for a, A in zip(g, adv):
            for new, old in zip(a["new"], a["old"]):
                r = math.exp(new - old)
                rc = min(max(r, 1 - eps), 1 + eps)
                total += -rc * A                           # BUG: this is not PPO's clipped objective
                ntok += 1
    return total / ntok, advantages
