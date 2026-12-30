# Agent log

## Stage 1

**Instruction.** Build the checkpoint 1 baseline from the supplied brief, queries and clips.

**Check.** I ran the pipeline on my own machine and compared each frame on the contact sheet with
its query. I also watched both clips to confirm the event times the agent had drafted for scoring.
Q05 returned the bus, not the pedestrian. The agent had expected the words "bus" and
"bicycle" to be the cause, so the experiment searched Q05 without that clause. It still failed,
and the first correct frame dropped from rank 64 to 123.

**Decision.** I treated Q05 as two problems, a weak signal for a small person and no handling of
event order, and recorded it as a known failure. Letterboxing did return a correct Q05 frame, but I
kept squashing because letterboxing's margins on three queries were under 0.01.

## Stage 2

**Instruction.** Run the frozen baseline on all four videos, investigate one miss, and build a fix
for small objects without breaking the earlier queries.

**Check.** I had the agent write its predictions down and committed them before running anything.
I then compared three models with and without crops, and separately checked whether the best crop
really contained the object. Prediction 2 was wrong: crops alone did not fix Q11. For Q07 the
answer was right, but the best crop did not contain the hydrant. The agent's suggested time for Q12
was also corrected after I reviewed the clip.

**Decision.** I used SigLIP2 with medium and small crops. It raised the score from 7 to 11 of 13
and fixed Q06, but takes about 16 times longer to index. I report Q05 as correct but not solved,
because the system still cannot reason about order.

## Stage 3

**Instruction.** Add a way to return `NOT_FOUND`, and tune it only on queries that are separate from
the 20 assessment queries.

**Check.** I tested six cut-offs on the existing similarity scores before adding anything. The best
kept 9 of 16 real matches. I also checked all 24 calibration labels and the Q19 hand-over against the
clips. With a vision-language model checking the candidates, present and absent queries separated on
both sets.

**Decision.** I accepted the slower verifier because the cheap rules failed, and limited its cost by
stopping early, which cut checks from 12 to 2.4 per query with the same answers. I did not lower the
cut-off to rescue Q07, because that would mean tuning on the test queries.
