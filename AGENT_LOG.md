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
