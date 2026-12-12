# M2 video script (target: about 3:15 at your pace, under the 4-minute limit)

Read in your own voice (the assignment does not allow AI-generated voice). Times are cumulative.
Generated from `script_template.md` by `code/plot_poster.py`, so the numbers match the slides.

**How to record (PowerPoint, camera on):**
1. Open `M2/slides.pptx`, then Slide Show → Record (Mac: Slide Show → Record Slide Show).
2. Turn the camera on. Your face shows in the bottom-right corner, which every slide keeps empty.
3. Click to the next slide only after you finish that slide's lines. The notes below are also in Presenter View.
4. After "Thanks for watching", wait 2 seconds, then stop. That keeps the ending from being cut.
5. File → Export → MP4, 1080p. Check the length is under 4:00.

---

**Slide 1: Title (0:00-0:14)**

Hi, I'm Sachet Kanchugar, Team 19. This is an individual project. I wanted to know how much training
data a small language model needs before it can take over tool calling from a large one.

**Slide 2: Introduction: problem and solution (0:14-0:41)**

First, the introduction and the problem. AI agents call tools, like a weather lookup, and most send
every call to a big paid model, even though the calls are short and repetitive. That costs money, adds
delay, and sends user data off the device. The solution I'm testing is distillation. A recent paper
says a small model could do this after ten to one hundred thousand examples, but nobody has measured it.

**Slide 3: Why it matters: who benefits (0:41-0:58)**

Why does this matter, and who benefits? Assistants could run offline on a phone, hospitals and banks
could keep data in-house, and support teams would stop paying per call. My vision: routine tool calls
run on the device, private and nearly free.

**Slide 4: Objectives (0:58-1:16)**

My objectives: measure how many teacher-written examples a 1.5-billion-parameter student needs to
match the teacher, and whether that changes across the five kinds of call. I guessed simple calls
would be learned within a couple of thousand examples, and parallel calls would never catch up.

**Slide 5: Methods and pipeline (1:16-1:38)**

Here's the method. I took ninety-six and a half thousand public requests and cut nested subsets from
five hundred to ninety-four thousand. GPT-4o mini answered every request, and those answers became the
training data. That's distillation. The student is Qwen 2.5, trained with LoRA, and the official BFCL
checker scores it.

**Slide 6: Progress: what's working (1:38-1:55)**

Now my progress, and what's working. Everything runs end to end: data, teacher labelling, training on
Modal, and scoring. The teacher labelled [NLabels] requests for under five dollars, and I've trained
and scored [NStudentRuns] students. This screenshot is the real training log.

**Slide 7: Results so far: gap to the teacher (1:55-2:13)**

The results. Each cell is how far the student is from the teacher; darker red is further behind.
Parallel multiple catches up, and multiple gets within two points. Simple calls never improve,
because the untrained model was already close. Parallel is still nine points behind at ninety-four
thousand. Irrelevance first gets worse, and only recovers at the largest size.

**Slide 8: Key insights (2:13-2:38)**

Three key insights. One: training fixes how many parallel calls the student makes, not their
arguments. Two: my guess about simple calls was wrong, but the parallel half held. Three:
irrelevance drops because the teacher itself calls a tool on half of the no-fit requests. Raising
those from two percent to ten gave ten points, beating ninety-four thousand normal examples.

**Slide 9: Plan for the final week (2:38-2:56)**

My plan for the final week. It's an individual project, so I own every task. First, a ceiling check:
does the student copy the teacher's mistakes? Then confidence intervals, the gallery Q and A, and the
final report and code by December 14th.

**Slide 10: Expected challenges (2:56-3:15)**

Expected challenges: irrelevance is noisy between seeds, so I'll use confidence intervals. The two
biggest runs have one seed, so I'll flag them. And my GPU credit is nearly gone, so the rest is
analysis, not new training. Thanks for watching.
