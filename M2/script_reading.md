# M2 reading copy (same words as script.md; CAPS = stress, / = short pause, // = longer pause)

Click to the next slide at each SLIDE marker. After "Thanks for watching", wait 2 seconds, then stop.

---

SLIDE 1 (0:00-0:14)
Hi, I'm Sachet Kanchugar, / TEAM 19. // This is an INDIVIDUAL project. // I wanted to know / how MUCH
training data / a SMALL language model needs / before it can take over tool calling / from a LARGE one.

SLIDE 2 (0:14-0:41)
First, / the INTRODUCTION / and the PROBLEM. // AI agents call TOOLS, / like a weather lookup, / and most
send EVERY call / to a big PAID model, / even though the calls are SHORT / and REPETITIVE. // That costs
MONEY, / adds DELAY, / and sends user data OFF the device. // The SOLUTION I'm testing / is
DISTILLATION. // A recent paper says a small model could do this / after
TEN / to ONE HUNDRED thousand examples, / but NOBODY has measured it.

SLIDE 3 (0:41-0:58)
Why does this MATTER, / and WHO benefits? // Assistants could run OFFLINE on a phone, / hospitals and
banks could keep data IN-HOUSE, / and support teams would stop paying PER CALL. // My VISION: / routine
tool calls run ON THE DEVICE, / PRIVATE / and nearly FREE.

SLIDE 4 (0:58-1:16)
My OBJECTIVES: / measure HOW MANY teacher-written examples / a 1.5-BILLION-parameter student needs / to
MATCH the teacher, / and whether that CHANGES / across the FIVE kinds of call. // I guessed SIMPLE calls
would be learned / within a COUPLE THOUSAND examples, / and PARALLEL calls / would NEVER catch up.

SLIDE 5 (1:16-1:38)
Here's the METHOD. // I took NINETY-SIX AND A HALF thousand public requests / and cut NESTED subsets /
from FIVE HUNDRED / to NINETY-FOUR THOUSAND. // GPT-4o MINI answered every request, / and those answers
became the TRAINING data. // That's DISTILLATION. // The student is QWEN 2.5, / trained with LORA, / and
the OFFICIAL BFCL checker scores it.

SLIDE 6 (1:38-1:55)
Now my PROGRESS, / and what's WORKING. // Everything runs END TO END: / data, / teacher labelling, /
training on Modal, / and scoring. // The teacher labelled NINETY-SIX THOUSAND, FIVE HUNDRED AND TWO
requests / for UNDER FIVE DOLLARS, / and I've trained and scored TWENTY-THREE students. // This
SCREENSHOT is the REAL training log.

SLIDE 7 (1:55-2:13)
The RESULTS. // The DARK line is the teacher. // PARALLEL MULTIPLE catches it, / and MULTIPLE gets
within TWO points. // SIMPLE calls barely improve, / because the untrained model is ALREADY close. //
PARALLEL is still NINE points behind / at ninety-four thousand, / and IRRELEVANCE / actually gets WORSE.

SLIDE 8 (2:13-2:38)
THREE key insights. // ONE: / training fixes HOW MANY parallel calls the student makes, / NOT their
arguments. // TWO: / my guess about SIMPLE calls was WRONG; / there was little left to learn. // THREE:
/ irrelevance drops because the TEACHER ITSELF / calls a tool on HALF of the no-fit requests. // Raising
those from TWO percent / to TEN / gave TEN points, / beating NINETY-FOUR THOUSAND normal examples.

SLIDE 9 (2:38-2:56)
My PLAN for the final week. // It's an individual project, / so I OWN every task. // FIRST, / a CEILING
check: / does the student COPY the teacher's mistakes? // Then CONFIDENCE intervals, / the gallery Q and
A, / and the final REPORT and CODE / by DECEMBER 14th.

SLIDE 10 (2:56-3:15)
Expected CHALLENGES: // irrelevance is NOISY between seeds, / so I'll use CONFIDENCE intervals. // The
two BIGGEST runs have ONE seed, / so I'll FLAG them. // And my GPU credit is nearly GONE, / so the rest
is ANALYSIS, / not new training. // THANKS for watching.

(pause 2 seconds, then stop recording)
