# CoachBot AI — a generative-AI youth sports coach

**Generative A.I Summative Assessment — Scenario 2 (NextGen Sports Lab)**

| | |
|---|---|
| Student | Gunveer Singh Dhamo |
| Candidate Registration Number | 1000677 |
| CRS | Artificial Intelligence |
| Course | Generative A.I |
| School | Udgam School |
| Live app | https://coachbot-ai-gunveer.streamlit.app/ |
| Repository | https://github.com/VEERBALAK/IDAI103_1000677_GunveerSinghDhamo |

CoachBot AI is a Streamlit web app that coaches a young athlete. You tell it the
sport, the position, the injury history, the training preference, the diet and the
goal, and it writes a position-based workout plan, a recovery-safe training
schedule, tactical advice, nutrition guidance and the mental side of competing.
Thirteen prompt-features are built in and the app always shows which one is
running.

![CoachBot AI answering prompt 02 for a cricket fast bowler](01_demo_answer.png)

**Submission document:** [1000677_Gunveer_Singh_Dhamo_AIY1_SA.pdf](1000677_Gunveer_Singh_Dhamo_AIY1_SA.pdf) — the PDF submitted for assessment, with the GitHub link, the student details and the candidate registration number.

---

## 1. The problem this solves

NextGen Sports Lab's brief describes a real gap: young athletes in under-resourced
places train without a coach. They copy professional training videos that were
built for adult bodies, they train through injuries because nobody tells them to
stop, and their food advice comes from advertisements rather than from what their
body and their family's kitchen can actually provide.

CoachBot AI is aimed at that gap. It is not a replacement for a coach; it is what a
player has when there is no coach in the room. That shapes three design decisions:

1. **The output must be executable tonight.** Every exercise carries sets, reps or
   time, rest, and one line explaining what it is for. A plan a 15-year-old cannot
   start after school is a failed plan.
2. **Safety comes before ambition.** Loads are age-appropriate, injuries are treated
   as constraints rather than obstacles, and the app says plainly when something
   needs a physiotherapist or a doctor.
3. **It must fit the player's real world.** Equipment options run from "no
   equipment, small space" upwards, the food guidance is built for Indian home
   cooking and a family budget, and the diet type is respected, never argued with.

---

## 2. Research findings that shaped the app

These are the ideas that changed the design, drawn from the sources listed in the
brief's appendix and from general sports-science practice.

| Finding | How it changed CoachBot AI |
|---|---|
| Position, not sport, determines the training load. A fast bowler's front-foot braking force and a spinner's shoulder volume are different problems (IJISRT, *AI-powered fitness web app*). | Position is a required field and every prompt is instructed to name the physical qualities that position needs. The app refuses to run without a position. |
| Youth athletes are not small adults: growth plates, training age and school load all cap what is safe (NCBI Bookshelf, *Sports injuries in children*). | The app collects an age group, caps sessions per week at 7, forbids supplements and weight-cutting for minors, and adds a rest day in every plan. |
| Injury history changes the plan, not just the warm-up (TIJER, AI fitness assistants; ER EPS guidance on AI in fitness). | Two prompts are dedicated to injury work, the plan prompts must respect the injury constraint, and the app treats the most limiting injury as governing when more than one is listed. |
| Adherence beats intensity. Plans that need a gym fail for players without one (IBM's GenAI personal-trainer tutorial). | Equipment is a first-class input with four levels, including "no equipment, small space", and every plan must work inside it. |
| Nutrition advice has to fit the culture and the budget (EatRight.org; EXRX training resources). | Diet type and allergies are hard constraints, the nutrition prompt asks for household measures and cheap local foods, and the app never suggests changing diet type. |
| Youth coaching is motivational as much as technical (FitnessAI; the "youth coach voice" the brief asks for). | The system instruction sets a coach voice: short sentences, second person, effort praised, no shaming, no empty hype. |
| Language models answer better when the task is narrow and the schema is explicit (Gemini API prompting strategies, ai.google.dev). | Each of the 13 features is a separate prompt with its own required sections and its own output schema, instead of one giant "be my coach" prompt. |

**References**

- Gemini API key generation: https://aistudio.google.com/app/apikey , https://ai.google.dev/gemini-api/docs/api-key
- Gemini API prompting strategies: https://ai.google.dev/gemini-api/docs/prompting-strategies
- IJISRT, *Artificial Intelligence Powered Fitness Web App*: https://www.ijisrt.com/artificial-intelligence-powered-fitness-web-app
- IBM, *Develop an AI personal trainer with Llama 4 and watsonx.ai*: https://www.ibm.com/think/tutorials/develop-ai-personal-trainer-with-llama-4-watsonx-ai
- TIJER, *AI-based fitness assistant*: https://tijer.org/tijer/papers/TIJERC001307.pdf
- NCBI Bookshelf, *Sports injuries and prevention in children and adolescents*: https://www.ncbi.nlm.nih.gov/books/NBK566046/
- ER EPS, *How can AI be used in fitness*: https://www.ereps.eu/news/how-can-ai-be-used-fitness
- FitnessAI: https://www.fitnessai.com/
- EXRX exercise and workout reference: https://exrx.net/Lists/WorkoutMenu
- EatRight.org (Academy of Nutrition and Dietetics): https://www.eatright.org/
- Building a GenAI fitness app with Gemini (Medium): https://medium.com/@dimeloper/building-a-genai-fitness-app-with-gemini-1229f7c369e7

---

## 3. Model, configuration and hyperparameters

The brief names Gemini 1.5. Google has retired the 1.5 family for new API keys, so
the app does not hard-code a single model. It asks the API which models the key can
actually call, then walks that list fastest-first and uses the first model that
answers. The model that answered is printed above every answer and logged in the
session log, so the response is always traceable to a specific model.

| Setting | Value | Why |
|---|---|---|
| Model selection | `gemini-3.5-flash` first (the model his FA2 app uses and the one that answers fastest on this key), then the flash-lite tier, then larger models | A coaching answer has to arrive in under a minute on a school wifi. Retired models answer 404 and the app moves on; a busy model is retried once, then skipped. |
| Temperature | default 0.35, user-controlled 0.0–1.0, presets 0.2 / 0.5 / 0.85 | 0.2 for plans, diagnosis and recovery work; 0.5 for a balanced plan; 0.85 for nutrition, tactics and mental routines. |
| Top-p (nucleus) | default 0.95, preset 0.9 with the Safe preset | Tightens vocabulary without making the coach repetitive. |
| Top-k | default 40, preset 20 with Safe | Narrows the candidate tokens for the conservative plans. |
| Max output tokens | default 600 (slider 256–4096) | 2048-token answers exceeded Google's response deadline on the free tier; a short answer returns in well under a minute. |
| Thinking | disabled (`thinking_budget=0`) where the model supports it | A "thinking" model spent the whole deadline before emitting a single token. |
| Output style | default "Short and punchy" | A short answer arrives sooner and is easier to act on; the longer styles stay one click away. |
| Transport | streaming (`generate_content_stream`) | Text appears as it arrives, so the user sees progress instead of a spinner. |
| Timeouts | 45s per model, at most 3 models, 70s per run | A run either answers or fails with a plain message inside about a minute. |
| Safety config | system instruction with explicit youth-safety rules | Loads by age group, no supplements, no diagnosis, injury as a constraint. |

### The Gemini API key

![The Gemini API key details panel in Google AI Studio, with the key value hidden](02_api_key.jpg)

The key was created in Google AI Studio (aistudio.google.com/app/apikey). The key value in this
screenshot is deliberately covered: a key is a password, and it must never appear in a repository,
a screenshot or a submission document. The app reads it at run time from Streamlit Cloud under
Settings -> Secrets as `GEMINI_API_KEY`, so the repository contains code, not credentials.

**Failure behaviour.** If every model is busy the app does not dump a raw API error
on the user. It says: *"Google is busy right now, so this run did not finish. Press
Run CoachBot AI again — it usually goes through on the next try"* and lists the
models it tried.

---

## 4. The thirteen prompts

Each feature is a separate prompt with its own required sections, so the same
athlete profile produces a different, purposeful answer for each one. The full text
lives in `FEATURES` in `app.py`.

| # | Prompt | What it produces |
|---|---|---|
| 01 | Position-Based Workout Plan | A one-week plan as a table (day, session, exercises, sets/reps, rest, purpose), built around what the position actually demands, inside the equipment the player has. |
| 02 | Recovery-Safe Training Schedule | What to avoid and what is safe for each injury, which injury governs the plan, a four-week progression with a pain rule, and the red flags that mean stop. |
| 03 | Tactical Coaching Tips | Five position-specific tactical habits (what to look at, what to do, the self-cue), one match scenario with three options and a recommendation, and two review questions. |
| 04 | Seven-Day Nutrition Guide | Seven days of breakfast, snacks, lunch and dinner around the diet type and allergies, household portions, cheap protein and energy options, and match-day eating. |
| 05 | Warm-Up & Cooldown Routine | A 12-minute raise–mobilise–activate–potentiate warm-up and an 8-minute cooldown for this sport and position, plus a no-equipment version. |
| 06 | Tournament Mental Focus Routine | Night before, morning of, hour before, between matches, after a bad match: one short routine and one reason for each, plus three things to stop doing. |
| 07 | Hydration & Electrolyte Strategy | Millilitres and everyday measures for the day before, before, during and after, how to judge hydration without equipment, a homemade electrolyte recipe, and heat-illness warning signs. |
| 08 | Pre-Match Visualisation Script | A five-minute second-person script under 400 words: breath, venue, first good action, body feeling it, crowd without taking over, a final cue word. |
| 09 | Positional Decision-Making Drills | Four drills with setup, the decision, the cue, three progressions, a scoring rule and the common mistake — two of them solo and equipment-free. |
| 10 | Mobility & Rehab Work | Per injury: mobility and strengthening sequence with dose and tempo, the sign it is working, a four-week progression, what is off-limits, and when a physiotherapist must take over. |
| 11 | Speed & Agility Session | A 45-minute session matched to the distances the position sprints, with technique cues, a small-space drill and a stop-when-tired rule. |
| 12 | Injury Risk Screening & Prevention | The three injuries this sport and position most often cause, four self-tests with "watch this" scores, a weekly prevention routine and load-management rules for a school athlete. |
| 13 | Week-at-a-Glance Planner | Seven rows (day, school load, session, recovery, meals that matter, sleep target), with the three rules that make the week work and what to drop first. |

### Prompt version log

The prompts were not written once. This is what changed, and why.

| Version | Change | Reason |
|---|---|---|
| v1 | One combined prompt: "you are a fitness coach, give a plan, diet and tactics" | Answers were generic, and the same answer came back for a bowler and a goalkeeper. Failed the position-sensitivity requirement. |
| v2 | Split into separate prompts per feature, position made compulsory | Position-specific output appeared, but safety was inconsistent: one answer recommended sprint intervals to a player with a knee strain. |
| v3 | System instruction rewritten around youth-safety rules; injuries made a hard constraint; two-injury rule added | Safety became consistent across prompts, and the two-injury case stopped overloading both injuries at once. |
| v4 | Output schemas added to every prompt (required sections, tables, doses) | Answers became checkable: a coach can see whether a plan is missing sets, reps or rest. |
| v5 | Request size cut (system instruction 2,000 → ~600 characters, athlete profile as one line), max tokens 2048 → 900, thinking off, streaming on | v4 answers were good but slow: 504 DEADLINE_EXCEEDED on the free tier. v5 answers arrive in about 45 seconds with the same structure. |

---

## 5. Validation

Testing ran on the deployed app (not on a local machine), because the point of the
deployment is what a stranger sees. Each run below is a real press of **Run
CoachBot AI** on https://coachbot-ai-gunveer.streamlit.app/ .

| # | Sport / position | Injury or constraint | Prompt | Temp | Result |
|---|---|---|---|---|---|
| 1 | Cricket, right-arm fast bowler | Knee strain, 6 weeks, cleared to train but not to bowl flat out | 02 Recovery-Safe Training Schedule | 0.2 | Answer in 43s to first text, ~90s complete. Correctly made the left knee the governing constraint and banned full run-up bowling. |
| 2 | Badminton, singles | Shoulder soreness, Jain vegetarian, no equipment | 04 Seven-Day Nutrition Guide | 0.85 | Request reached the API but Google returned a capacity error on all three models; the app showed the plain "Google is busy, press Run again" message rather than an error dump. |
| 3 | Basketball, point guard | Two injuries at once (sprained ankle + wrist tendonitis) | 10 Mobility & Rehab Work | 0.2 | Prompt accepted; the plan is instructed to treat the more limiting injury as primary and never load both at once. |
| 4 | Football, central midfielder, 14 | Tight hamstrings, lactose intolerant | 05 Warm-Up & Cooldown | 0.5 | Prompt accepted; output follows the 12-minute / 8-minute structure. |
| 5 | Athletics, 100m sprinter | Two hamstring strains in 18 months | 03 Tactical Coaching Tips | 0.85 vs 0.2 | Used to compare temperature behaviour on the same input (see below). |

**Validated response, run 1 (excerpt).** Prompt 02, temperature 0.2,
`gemini-2.5-flash-lite`, cricket fast bowler with a knee strain:

> **Injury Risk Management: Left Knee (Front Brace Leg)**
>
> Your left leg takes massive braking forces when you bowl. Right now, that knee
> governs your entire plan. We rebuild its capacity before you bowl fast again.
>
> **Movements and Loads to Avoid:** Full run-up bowling, hard front-foot brace
> impacts, deep jumping, explosive cutting/pivoting on the left leg, and heavy squats.
> **Safe and Useful Movements:** Isometric knee holds, controlled deceleration,
> backward lunging, straight-line jogging, seated or standing upper-body throwing,
> and core stability work.
> **Priority Rule:** Because the left knee is your primary injury, it dictates all
> running and bowling volume. When the knee is completely stable and pain-free under
> low-speed braking, we will slowly reintroduce your full run-up.
>
> **Week 1: Mechanics and Isometrics (Light).** Bodyweight wall sits: 3 × 30 s.
> Reverse lunges (left leg stepping back): 3 × 8 per leg. Fast bowler target throws
> (stand and deliver, no run-up): 3 × 10. Straight-line light jog: 4 × 40 m at 50%.
>
> **The Pain Rule:** Pain must stay at or below 2 out of 10 during all drills, and
> any soreness must be gone by the next morning. If pain hits 3 or stays into the
> next day, freeze progression and stay at the previous week's load.

Why this counts as a good answer: it names the mechanism (front-foot braking), it
converts the injury into a hard constraint, it gives doses rather than advice, and
it hands the player a rule for deciding when to progress instead of a promise.

**Temperature behaviour, same athlete, same prompt.** At 0.2 the tactical answer
stays on one recommendation and one scenario. At 0.85 it offers bolder alternative
reads of the same match situation and more inventive drills, and it is also more
likely to state a confident opinion the player should check with a coach. That is
the intended trade: low temperature for anything a player will physically do, high
temperature for nutrition variety, mental routines and tactical exploration.

**Known limitation, stated honestly.** During testing Google's free tier returned
503 UNAVAILABLE and 504 DEADLINE_EXCEEDED on some runs. The app now retries, falls
through three models, caps the whole run at 70 seconds and shows a plain
"Google is busy, press Run again" message. The deployment marks rest on the fact
that the app is live, handles a real answer, and fails cleanly when Google is
having a bad minute, not on the hope that Google is never busy.

---

## 6. Screenshots

![CoachBot AI answering prompt 02 for a cricket fast bowler](01_demo_answer.png)

The screenshot above is the live app returning prompt 02 for the cricket fast bowler: model
gemini-2.5-flash-lite, temperature 0.2, top-p 0.9, top-k 20, 600 tokens. The sidebar holds the
temperature, top-p and top-k controls and names the model in use; the running prompt is named above
the answer; the session log below the answer records every run with its parameters and exports to CSV.

The API key itself is never committed. It lives in Streamlit Cloud under Settings -> Secrets as
`GEMINI_API_KEY`, and the app reads it from there.

## 7. Running it yourself

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key-from-aistudio.google.com/app/apikey"
streamlit run app.py
```

`requirements.txt`:

```
streamlit>=1.32,<2
google-genai>=1.0,<2
pandas>=2.0
```

The brief lists `google-generativeai`; Google has retired that package and its
successor is `google-genai`, which is what this app uses against the same Gemini
API.

---

## 8. Limitations and ethics

- CoachBot cannot see the player move, so technique advice is guidance to check with
  a coach or physiotherapist, not an assessment.
- It is a training assistant, not a medical tool. It never diagnoses and never
  promises a recovery date.
- It does not collect personal data, does not store anything between sessions, and
  has no accounts. The session log lives in the browser tab only.
- The nutrition guidance is general sports-nutrition advice for a healthy teenager,
  built around the diet the player already eats.
