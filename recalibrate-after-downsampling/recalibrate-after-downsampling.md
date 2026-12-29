## Why teams sample negatives

When clicks are rare, most training rows describe impressions that received no click. Keeping every click and a random fraction of non-clicks reduces the training set. It also changes the fraction of rows with a click, even within groups of otherwise similar impressions.

## What the model learned instead

Imagine 100 clicks and 100 non-clicks. The click probability is 100 out of 200, or 50%. The **odds** compare clicks with non-clicks, giving a ratio of 1 to 1.

Keep all clicks and just 10 of the non-clicks. The odds are now 10 to 1. The probability is 100 out of 110, or about 91%. Sampling multiplied the odds by ten. The probability rose by much less.

## The correction

For a sampled probability $p$ between zero and one, the sampled odds are $p/(1-p)$. If each negative had the same chance $w$ of being kept and all positives were retained, the relationship is

$$
\text{population odds}=w\,\text{sampled odds}
$$

In the example, a keep rate of 0.1 restores odds of 1 to 1, which corresponds to a probability of 50%. Scores at zero and one stay at those endpoints.

## What the correction does not fix

This adjustment accounts for the sampling policy. If the team keeps difficult negatives more often than easy ones, different groups have different keep rates. One overall rate can leave some groups miscalibrated. A representative validation set helps reveal that problem.

## Why ranking and bidding differ

With a fixed positive keep rate, higher sampled probabilities still correspond to higher population probabilities. The order of ads stays the same. A bid based on expected revenue per impression depends on the probability itself, so the sampling adjustment can change how much the system is willing to pay.