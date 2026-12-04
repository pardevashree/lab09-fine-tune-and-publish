# Findings: fine-tuning against a baseline

**Result.** With 400 training examples, the fine-tuned DistilBERT averaged 0.907
validation accuracy over 3 seeds, against 0.875 for TF-IDF with logistic
regression. On the test rows (one run, seed 0) it scored 0.8875 and TF-IDF
0.833. Guessing the most common label scored 0.29.

**Where fine-tuning helped.** Fine-tuning the whole model beat TF-IDF at every
size (50, 150 and 400 examples), and the seed ranges did not overlap. The gain
was large at 50 examples (0.793 against 0.679) and small at 400 (0.907 against
0.875, about 8 of 240 validation messages). Training only the new head did not
help: at 50 examples it overlapped with TF-IDF, so I cannot say which is
better, and at 150 and 400 it was behind.

**Why I think so.** First, TF-IDF is already strong because the generated
messages repeat the same sentence patterns. It reached 0.86 at 150 examples, so
there is little room left. Second, about one message in eight says nothing
about its topic, which puts a ceiling of roughly 0.91 on every method; I saw
identical vague messages with different labels. Both curves flatten near that
ceiling. Third, Small samples are noisy: at 50 examples, the best and worst seed differed by 0.03 for the whole model, 0.075 for TF-IDF and 0.10 for head only (up to 24 of 240 validation messages). At 400 examples the differences were 0.03 or less. I checked this by running 3 seeds. I also checked the learning rate: on one seed and 50 examples, 2e-5 was too small for the whole model (0.48), while 1e-4 worked (0.79). The head-only variant needed a bigger rate than the whole model. I did not test whether the head-only result would improve with other settings.

**My own 40 messages.** I wrote them in my own words, without vague messages.
The fine-tuned model scored 0.95 and TF-IDF 0.825. So the generated data did
not flatter the fine-tuned model. The numbers cannot be compared directly with
the test result, because my messages are all clear and the test rows are not.
Forty messages are also few: one message is 2.5 points.

**Recommendation.** Start with TF-IDF. It is cheap and scored 0.83 on the test
rows. Fine-tune only if about 5 more correct messages in every 100 justify the
extra cost. Staff should check any suggestion where the top score is low. This
would change if the fine-tuned model kept its lead on real customer messages.

**Limits.** All training text was invented. The test result is one run on one
seed. I tuned the fine-tuning settings on one seed and 50 examples, and I did
not tune TF-IDF. This evidence cannot tell the support lead how either method
behaves on real tickets.  The model can be wrong on wording it has not seen. "Bike I rented was making weird noise" got station at 56% and bike_fault at 40%. With a typo ("makijng"), a similar message got station at 95%, while the correct spelling gave bike_fault. A high score is not proof that the queue is right.