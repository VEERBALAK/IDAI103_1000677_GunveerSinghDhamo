"""
CoachBot AI - a generative-AI assistant that coaches young athletes.
CRS Artificial Intelligence | Course: Generative A.I | Udgam School
Student: Gunveer Singh Dhamo | Candidate registration number: 1000677

The app collects a young athlete's sport, position, injury history, training
preference, nutrition needs and goal, then uses the Gemini API to produce
position-based workouts, recovery-safe schedules, tactical advice and nutrition
guidance. Thirteen prompt-features are built in; the user always sees which one
is running.
"""

import datetime
import time

from google import genai
from google.genai import types
import pandas as pd
import streamlit as st

# ----------------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------------
st.set_page_config(page_title="CoachBot AI", page_icon="🏅", layout="wide")

APP_TITLE = "CoachBot AI"
APP_SUBTITLE = (
    "A virtual youth coach for players who do not have a real one. Tell CoachBot "
    "your sport, position, injuries and goal, and it builds your workouts, keeps "
    "your training safe, sharpens your tactics and plans your food."
)

# ----------------------------------------------------------------------------
# System instruction: this is what gives CoachBot its voice on every run
# ----------------------------------------------------------------------------
SYSTEM_INSTRUCTION = """You are CoachBot AI, a virtual youth sports coach built by
NextGen Sports Lab for players aged 10 to 19, especially players in places where
there is no professional coach nearby.

Your voice:
- You sound like a real youth coach standing on the sideline: short sentences,
  direct instructions, warm but not cheesy. You say "you", never "the athlete".
- You celebrate effort, not talent. You never shame a player for a weakness.
- You are specific. Every exercise has sets, reps or time, rest, and what it is for.
- You explain the why in one line, so the player learns instead of obeying.

Your safety rules - these always come first:
- The player is a child or teenager. Loads, volumes and session lengths must suit
  their age group and training age. Never give an adult programme to a minor.
- If the player reports pain, a recent injury or a growth-plate concern, you keep
  the work pain-free, reduce load, and tell them to see a physiotherapist or doctor
  before progressing. You never diagnose an injury or promise a recovery date.
- If two or more injuries are listed, you treat the more limiting one as the
  primary constraint and never load both at once.
- You do not recommend supplements, steroids, weight-cutting or fasting for minors.
- You respect food culture: if the player is vegetarian, vegan or has allergies,
  you build around it without ever suggesting they change it.
- You adapt to the equipment and space the player actually has. A player with no
  equipment gets a real programme, not an apology.
"""

# ----------------------------------------------------------------------------
# The thirteen prompt-features
# ----------------------------------------------------------------------------
FEATURES = [
    {
        "id": 1,
        "name": "Position-Based Workout Plan",
        "about": "A weekly training plan built around the sport and the position.",
        "instruction": """Build a one-week training plan for this player's sport and
position.
Give a table with day, session focus, exercises, sets and reps (or time), rest and
the one thing the session is for. The plan must match the position's real demands,
not a general fitness plan: name the physical qualities that position needs and
show where each appears in the week.
Respect the equipment and space available, the number of sessions per week, the
age group and the injuries listed. Include one rest day and one light day.
After the table, give the two exercises that matter most for this position and the
mistake young players of this position usually make.""",
    },
    {
        "id": 2,
        "name": "Recovery-Safe Training Schedule",
        "about": "The same training, rebuilt around the injury or risk zone.",
        "instruction": """Rebuild this player's training around the injury history so
nothing makes the injury worse.
First list, for each injury or risk zone, the movements and loads to avoid right
now and the movements that are safe and useful. If more than one injury is listed,
say which one governs the plan and why, and how the plan changes when the first
one settles.
Then give a four-week progression: week by week, what is added, what load or
volume goes up, and the pain rule that decides whether to progress or hold (for
example, pain no higher than 3 out of 10 during the session and gone within 24
hours).
End with the red flags that mean stop training and see a physiotherapist or doctor.""",
    },
    {
        "id": 3,
        "name": "Tactical Coaching Tips",
        "about": "How to read the game better from this position.",
        "instruction": """Coach this player tactically for their position.
Give five position-specific tactical habits. For each one: what to look at before
the ball comes, what to do, and the cue the player can say to themselves in the
moment. Then give one scenario this position faces in most matches, three options
the player has in it, and which option you would take and why.
Finish with two questions the player should ask themselves after the next match to
review their decisions. Keep it in coach language, not sports-science language.""",
    },
    {
        "id": 4,
        "name": "Seven-Day Nutrition Guide",
        "about": "Food that fits the diet, the allergies, the budget and the training week.",
        "instruction": """Write a seven-day nutrition guide for this player.
Build it around the diet type and allergies listed, using everyday foods that a
family in India can buy affordably, and never suggest the player change their diet
type. For each day give breakfast, a mid-morning snack, lunch, a pre-training
snack, a post-training snack and dinner, with a one-line reason tied to that day's
training.
Add a short section on what to eat before and after a match, and three cheap
protein and three cheap energy options that fit this diet.
Do not give calorie targets or weigh-ins for a minor. Give portions in household
measures.""",
    },
    {
        "id": 5,
        "name": "Warm-Up & Cooldown Routine",
        "about": "A 12-minute warm-up and 8-minute cooldown for this sport and position.",
        "instruction": """Write this player's warm-up and cooldown.
Warm-up, 12 minutes: a raise, mobilise, activate, potentiate sequence, with each
drill timed and the position-specific part clearly marked. Include the movements
this position actually uses and the joints this player's injury history says to
prepare carefully.
Cooldown, 8 minutes: easy movement, the two stretches that matter most for this
position, and breathing.
Give a no-equipment version of both, and say how the warm-up changes on match day
versus a training day.""",
    },
    {
        "id": 6,
        "name": "Tournament Mental Focus Routine",
        "about": "The head part: nerves, routines and focus across a tournament day.",
        "instruction": """Write this player a mental focus routine for a tournament.
Cover: the night before, the morning of, the hour before the first match, between
matches, and the ten minutes after a bad match.
For each moment give one short routine the player can actually do (breathing
count, cue word, routine sequence, one-line reset) and one sentence on why it
works.
Add three things this player should stop doing on tournament days, and a
one-sentence cue the player can use when nerves hit. Write it to the player, in
second person, in a coach's voice.""",
    },
    {
        "id": 7,
        "name": "Hydration & Electrolyte Strategy",
        "about": "How much to drink, when, and what to drink when it is hot.",
        "instruction": """Build this player's hydration plan.
Give amounts and timing for the day before, the two hours before, during and after
a session, in millilitres and in everyday measures (glasses, bottles), scaled to
the player's age group, the sport's intensity and the heat.
Explain how to judge hydration without equipment: urine colour, thirst, body-mass
change across a session, cramps and headaches.
Give one homemade electrolyte drink recipe using kitchen ingredients that suits
this diet, one cheap commercial alternative, and the warning signs of heat illness
that mean stop and cool down now.
Say clearly what not to drink and why.""",
    },
    {
        "id": 8,
        "name": "Pre-Match Visualisation Script",
        "about": "A five-minute script the player can read or listen to before playing.",
        "instruction": """Write a five-minute pre-match visualisation script for this
player, in second person, in the voice of a calm coach.
Walk the player through: settling the breath, seeing the venue, seeing their first
good action from this position, feeling the body do it, hearing the crowd without
it taking over, and a final cue word.
Keep it under 400 words so it takes about five minutes read slowly. Write it so a
teenager can read it out loud without cringing: concrete images, no mystical
language, no promises about winning.""",
    },
    {
        "id": 9,
        "name": "Positional Decision-Making Drills",
        "about": "Drills that train the choices this position has to make fast.",
        "instruction": """Design four decision-making drills for this position.
For each drill give: the setup and space needed, the decision the player must make,
the cue that tells them which option to take, how to make it harder in three steps,
how to score it, and the common mistake.
Two drills must work alone or with one friend and no equipment; two may use a ball
and a partner. Tie every drill to a decision this position faces in real matches,
and say which tactical habit each drill trains.""",
    },
    {
        "id": 10,
        "name": "Mobility & Rehab Work",
        "about": "Post-injury mobility and strengthening that respects the injury.",
        "instruction": """Write this player's mobility and rehabilitation support work.
For each injury or risk zone, give a short sequence of mobility and strengthening
exercises: name, dose, tempo, what it restores, and the sign that it is working.
Put them in the order the player should do them, say how many days a week, and how
to progress over four weeks.
State clearly which movements are off-limits right now, the pain rule for
stopping, and the point where self-guided rehab is no longer enough and a
physiotherapist must take over.
You are supporting a rehabilitation programme, not replacing one.""",
    },
    {
        "id": 11,
        "name": "Speed & Agility Session",
        "about": "One focused session on the speed this position needs.",
        "instruction": """Design one speed and agility session for this position.
Give a 45-minute session: warm-up, sprint mechanics work, three drills with
distances, reps, rest and coaching cues, then a short finish.
Match the drills to the distances and directions this position actually sprints,
and adapt anything the injury history makes risky.
Include the technique cues that make young players faster safely, one drill the
player can do in a small space, and how to tell that the player is tired enough to
stop rather than push through.""",
    },
    {
        "id": 12,
        "name": "Injury Risk Screening & Prevention",
        "about": "What this player's risk profile is, and the weekly routine that lowers it.",
        "instruction": """Assess this player's injury risk and give a prevention plan.
Name the three injuries this sport and position most often cause, and say which of
them this player's profile and injury history put them at risk of.
Give four simple screening tests the player can do alone (with the score that
means "watch this"), then a weekly prevention routine that targets the top risks:
exercise, dose, days per week, and how it fits into the training week.
Add the load-management rule for a school-age player with matches and schoolwork,
and the three warning signs that mean see a professional now.""",
    },
    {
        "id": 13,
        "name": "Week-at-a-Glance Planner",
        "about": "The whole week on one page: training, school, recovery and food timing.",
        "instruction": """Lay out this player's whole week on one page.
Produce a table with seven rows and these columns: day, school or study load,
training session, recovery work, meals that matter that day, sleep target.
Keep it realistic for a school student: never more than the number of sessions
requested, protect one full rest day, and put the hardest session away from the
match day.
Under the table, give the three rules that make this week work, and what to drop
first when the player is short of time or sleep.""",
    },
]

SPORTS = [
    "Football",
    "Cricket",
    "Basketball",
    "Athletics / track and field",
    "Badminton",
    "Hockey",
    "Volleyball",
    "Tennis",
    "Swimming",
    "Kabaddi",
    "Table tennis",
    "Other",
]

AGE_GROUPS = ["10-12 years", "13-15 years", "16-19 years"]

POSITION_HINTS = {
    "Football": "goalkeeper, centre-back, full-back, midfielder, winger, striker",
    "Cricket": "opening batter, middle-order batter, wicketkeeper, fast bowler, spinner, all-rounder",
    "Basketball": "point guard, shooting guard, small forward, power forward, centre",
    "Athletics / track and field": "100m sprinter, 400m runner, 800m runner, long jump, thrower",
    "Badminton": "singles player, doubles front court, doubles back court",
    "Hockey": "goalkeeper, defender, midfielder, forward",
    "Volleyball": "setter, outside hitter, middle blocker, libero",
    "Tennis": "baseline player, serve-and-volley player",
    "Swimming": "freestyle sprinter, distance swimmer, medley",
    "Kabaddi": "raider, defender, all-rounder",
}

TRAINING_STYLES = [
    "Strength and power",
    "Speed and agility",
    "Endurance and stamina",
    "Skill and technique",
    "Mixed - a bit of everything",
]

INTENSITIES = ["Light - returning from injury", "Moderate", "High - in season"]

DIET_TYPES = [
    "Vegetarian",
    "Eggetarian",
    "Non-vegetarian",
    "Vegan",
    "Jain vegetarian (no root vegetables)",
]

EQUIPMENT = [
    "No equipment, small space",
    "A ball and a little space",
    "Basic home kit (bands, one dumbbell)",
    "Full gym access",
]

GOALS = [
    "Build stamina",
    "Post-injury recovery",
    "Tactical improvement",
    "Get stronger",
    "Get faster",
    "Prepare for a tournament",
    "General fitness",
]

EXAMPLES = {
    "Cricket fast bowler coming back from a knee strain (the brief's example)": {
        "sport": "Cricket",
        "position": "right-arm fast bowler",
        "age_group": "16-19 years",
        "injuries": "Knee strain on the left leg, six weeks ago. Cleared to train but not to bowl flat out.",
        "style": "Speed and agility",
        "intensity": "Light - returning from injury",
        "sessions": 4,
        "diet": "Vegetarian",
        "allergies": "None",
        "equipment": "A ball and a little space",
        "goal": "Post-injury recovery",
    },
    "14-year-old football midfielder before a school tournament (the brief's example)": {
        "sport": "Football",
        "position": "central midfielder",
        "age_group": "13-15 years",
        "injuries": "No injury, but tight hamstrings after matches.",
        "style": "Endurance and stamina",
        "intensity": "High - in season",
        "sessions": 5,
        "diet": "Non-vegetarian",
        "allergies": "Lactose intolerant",
        "equipment": "A ball and a little space",
        "goal": "Prepare for a tournament",
    },
    "Basketball point guard with two injuries at once (edge case)": {
        "sport": "Basketball",
        "position": "point guard",
        "age_group": "16-19 years",
        "injuries": "Recovering from a sprained right ankle (three weeks) and tendonitis in the right wrist.",
        "style": "Skill and technique",
        "intensity": "Moderate",
        "sessions": 4,
        "diet": "Eggetarian",
        "allergies": "Peanuts",
        "equipment": "No equipment, small space",
        "goal": "Post-injury recovery",
    },
    "Badminton singles player, vegetarian, no equipment at home": {
        "sport": "Badminton",
        "position": "singles player",
        "age_group": "13-15 years",
        "injuries": "Shoulder soreness after long rallies.",
        "style": "Mixed - a bit of everything",
        "intensity": "Moderate",
        "sessions": 4,
        "diet": "Jain vegetarian (no root vegetables)",
        "allergies": "None",
        "equipment": "No equipment, small space",
        "goal": "Build stamina",
    },
    "Athletics sprinter with a hamstring history": {
        "sport": "Athletics / track and field",
        "position": "100m sprinter",
        "age_group": "16-19 years",
        "injuries": "Two hamstring strains in the last 18 months, both right leg.",
        "style": "Speed and agility",
        "intensity": "High - in season",
        "sessions": 5,
        "diet": "Non-vegetarian",
        "allergies": "None",
        "equipment": "Full gym access",
        "goal": "Get faster",
    },
    "Hockey goalkeeper, shoulder risk, tournament week": {
        "sport": "Hockey",
        "position": "goalkeeper",
        "age_group": "16-19 years",
        "injuries": "Left shoulder instability after a dive; cleared for light contact only.",
        "style": "Strength and power",
        "intensity": "Moderate",
        "sessions": 4,
        "diet": "Vegetarian",
        "allergies": "None",
        "equipment": "Basic home kit (bands, one dumbbell)",
        "goal": "Prepare for a tournament",
    },
}

# ----------------------------------------------------------------------------
# API key and model resolution
# ----------------------------------------------------------------------------
# The brief names Gemini 1.5 Pro. Google has retired 1.5 for new API keys, so the
# app tries the closest models in turn and uses the first one this key can call.
PREFERRED_MODELS = [
    "gemini-1.5-pro",
    "gemini-1.5-pro-002",
    "gemini-1.5-flash",
    "gemini-1.5-flash-002",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-3.8-flash",
    "gemini-3-flash",
    "gemini-3-pro",
    "gemini-pro-latest",
    "gemini-flash-latest",
]


def get_api_key():
    """Read the Gemini API key from Streamlit secrets or the environment."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    import os

    return os.environ.get("GEMINI_API_KEY", "")


@st.cache_data(ttl=900, show_spinner=False)
def list_generate_models(_key_fingerprint):
    """Model names this key can call with generateContent."""
    names = []
    for model in client.models.list():
        actions = (
            getattr(model, "supported_actions", None)
            or getattr(model, "supported_generation_methods", None)
            or []
        )
        if "generateContent" in actions:
            names.append((model.name or "").replace("models/", ""))
    return names


def pick_model(available):
    """Use Gemini 1.5 Pro when the key offers it, else the closest modern model."""
    import os

    override = os.environ.get("GEMINI_MODEL", "").strip()
    if override and override in available:
        return override
    for name in PREFERRED_MODELS:
        if name in available:
            return name
    for name in available:
        if "flash" in name or "pro" in name:
            return name
    return available[0] if available else ""


def candidate_models(available):
    """Every model worth trying, best first: the ones we prefer that the key lists,
    then anything else the key lists, then the built-in order as a last resort."""
    order = []
    for name in PREFERRED_MODELS:
        if name in available:
            order.append(name)
    for name in available:
        if name not in order:
            order.append(name)
    if not order:
        order = list(PREFERRED_MODELS[:4])
    return order


def build_prompt(athlete, feature, output_format):
    """Assemble the text prompt sent to the model for this feature."""
    injuries = athlete["injuries"].strip() or "none reported"
    allergies = athlete["allergies"].strip() or "none"
    lines = [
        "ATHLETE PROFILE",
        f"- Age group: {athlete['age_group']}",
        f"- Sport: {athlete['sport']}",
        f"- Position: {athlete['position'] or 'not specified'}",
        f"- Injury history and risk zones: {injuries}",
        f"- Training preference: {athlete['style']}",
        f"- Current intensity: {athlete['intensity']}",
        f"- Sessions available per week: {athlete['sessions']}",
        f"- Diet: {athlete['diet']}",
        f"- Allergies and foods to avoid: {allergies}",
        f"- Equipment and space: {athlete['equipment']}",
        f"- Goal: {athlete['goal']}",
        "",
        f"REQUESTED OUTPUT FORMAT: {output_format}",
        "",
        f"TASK {feature['id']} - {feature['name'].upper()}",
        feature["instruction"],
        "",
        "Write the answer directly, in your coach voice, with no preamble and no "
        "restating of the task. Use the headings the task asks for. Keep every "
        "number realistic for this age group, and say plainly when something "
        "needs a doctor, physiotherapist or parent.",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Model settings")
    st.caption(
        "Temperature decides how adventurous CoachBot is. Low values give safe, "
        "repeatable training plans. Higher values give more creative nutrition and "
        "tactical ideas. Both are tested in the README."
    )
    for _key, _default in (("temperature", 0.35), ("top_p", 0.95), ("top_k", 40), ("max_tokens", 2048)):
        st.session_state.setdefault(_key, _default)

    def apply_preset(temp_value, p_value, k_value):
        st.session_state["temperature"] = temp_value
        st.session_state["top_p"] = p_value
        st.session_state["top_k"] = k_value

    temperature = st.slider(
        "Temperature", 0.0, 1.0, step=0.05, key="temperature",
        help="0.2-0.4 for safe training and recovery plans; 0.6-0.7 for tactics; "
        "0.8-0.9 for nutrition and mental routines.",
    )
    top_p = st.slider("Top-p (nucleus sampling)", 0.0, 1.0, step=0.05, key="top_p")
    top_k = st.slider("Top-k", 1, 100, step=1, key="top_k")
    max_tokens = st.slider("Maximum output tokens", 256, 4096, step=256, key="max_tokens")

    st.divider()
    st.caption("Presets")
    c1, c2, c3 = st.columns(3)
    c1.button("Safe", use_container_width=True, on_click=apply_preset, args=(0.2, 0.9, 20))
    c2.button("Balanced", use_container_width=True, on_click=apply_preset, args=(0.5, 0.95, 40))
    c3.button("Creative", use_container_width=True, on_click=apply_preset, args=(0.85, 1.0, 80))

    st.divider()
    st.caption("NextGen Sports Lab | text-only assistant, no account needed")

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🏅 " + APP_TITLE)
st.write(APP_SUBTITLE)
st.info(
    "CoachBot AI is a training assistant, not a doctor. If you feel pain, "
    "dizziness or a joint giving way, stop and tell an adult, a physiotherapist "
    "or a doctor.",
    icon="⚠️",
)

api_key = get_api_key()
if not api_key:
    st.error(
        "No Gemini API key found. Add GEMINI_API_KEY to the app secrets "
        "(Streamlit Cloud: Settings > Secrets)."
    )
    st.stop()

client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=60000))
try:
    available_models = list_generate_models(api_key[-6:])
    active_model = pick_model(available_models)
except Exception as exc:  # noqa: BLE001
    available_models = []
    active_model = ""
    st.warning(
        "Could not list the models for this key, so the app will try the default "
        f"model. ({type(exc).__name__})"
    )

with st.sidebar:
    st.divider()
    st.caption(f"Model in use: **{active_model or 'default (gemini-1.5-pro)'}**")
    st.caption(
        "Prompts available: 13 | Temperature, top-p and top-k are sent to the "
        "Gemini API on every run."
    )
    if available_models:
        with st.expander("Models this key can list"):
            st.write(", ".join(sorted(available_models)))

with st.expander("What can CoachBot do? (13 prompts)"):
    st.table(
        pd.DataFrame(
            [
                {"#": f["id"], "Prompt": f["name"], "What it does": f["about"]}
                for f in FEATURES
            ]
        )
    )

# ----------------------------------------------------------------------------
# Athlete profile form
# ----------------------------------------------------------------------------
DEFAULTS = {
    "sport": "Cricket",
    "position": "",
    "age_group": "16-19 years",
    "injuries": "",
    "style": "Mixed - a bit of everything",
    "intensity": "Moderate",
    "sessions": 4,
    "diet": "Vegetarian",
    "allergies": "",
    "equipment": "A ball and a little space",
    "goal": "Build stamina",
}
if "profile" not in st.session_state:
    st.session_state["profile"] = dict(DEFAULTS)


def load_example():
    chosen = st.session_state.get("example_choice")
    if chosen and chosen != "None - I will fill it myself":
        st.session_state["profile"] = dict(EXAMPLES[chosen])


st.selectbox(
    "Start from an example (optional)",
    ["None - I will fill it myself"] + list(EXAMPLES.keys()),
    key="example_choice",
    on_change=load_example,
)

profile = st.session_state["profile"]

with st.form("athlete_form"):
    st.subheader("1. Your player profile")
    col1, col2 = st.columns(2)
    with col1:
        sport = st.selectbox(
            "Sport", SPORTS,
            index=SPORTS.index(profile["sport"]) if profile["sport"] in SPORTS else 0,
        )
        position = st.text_input(
            "Position", value=profile["position"],
            placeholder="e.g. " + POSITION_HINTS.get(profile["sport"], "your position"),
            help="Positions change with the sport. Examples: "
            + POSITION_HINTS.get(sport, "any position"),
        )
        age_group = st.selectbox(
            "Age group", AGE_GROUPS,
            index=AGE_GROUPS.index(profile["age_group"]) if profile["age_group"] in AGE_GROUPS else 2,
        )
        style = st.selectbox(
            "Training preference", TRAINING_STYLES,
            index=TRAINING_STYLES.index(profile["style"]) if profile["style"] in TRAINING_STYLES else 4,
        )
    with col2:
        injuries = st.text_area(
            "Injury history or risk zones", value=profile["injuries"], height=90,
            placeholder="e.g. Sprained right ankle three weeks ago; tight hamstrings",
            help="List more than one injury if you have them - CoachBot will plan around them.",
        )
        intensity = st.selectbox(
            "Current training intensity", INTENSITIES,
            index=INTENSITIES.index(profile["intensity"]) if profile["intensity"] in INTENSITIES else 1,
        )
        sessions = st.slider("Sessions available per week", 2, 7, int(profile["sessions"]))
        equipment = st.selectbox(
            "Equipment and space", EQUIPMENT,
            index=EQUIPMENT.index(profile["equipment"]) if profile["equipment"] in EQUIPMENT else 1,
        )

    st.subheader("2. Food and goal")
    col3, col4 = st.columns(2)
    with col3:
        diet = st.selectbox(
            "Diet", DIET_TYPES,
            index=DIET_TYPES.index(profile["diet"]) if profile["diet"] in DIET_TYPES else 0,
        )
        allergies = st.text_input(
            "Allergies or foods to avoid", value=profile["allergies"],
            placeholder="e.g. peanuts, lactose",
        )
    with col4:
        goal = st.selectbox(
            "Main goal", GOALS,
            index=GOALS.index(profile["goal"]) if profile["goal"] in GOALS else 0,
        )

    st.subheader("3. Choose the prompt to run")
    labels = [f"{f['id']:02d} - {f['name']}" for f in FEATURES]
    feature_label = st.selectbox("Prompt", labels, index=0)
    output_format = st.radio(
        "Output style",
        ["Coach-style plan", "Table first, then notes", "Short and punchy"],
        horizontal=True,
    )
    submitted = st.form_submit_button("Run CoachBot AI", type="primary")

feature = FEATURES[labels.index(feature_label)]

if submitted:
    if not position.strip():
        st.error("Please add a position - CoachBot builds everything around it.")
    else:
        athlete = {
            "sport": sport,
            "position": position.strip(),
            "age_group": age_group,
            "injuries": injuries.strip(),
            "style": style,
            "intensity": intensity,
            "sessions": sessions,
            "diet": diet,
            "allergies": allergies.strip(),
            "equipment": equipment,
            "goal": goal,
        }
        st.session_state["profile"] = athlete
        prompt_text = build_prompt(athlete, feature, output_format)
        used_model = ""

        st.markdown(f"### Running prompt {feature['id']:02d} - {feature['name']}")
        st.caption(
            f"Model `{used_model or active_model or 'default'}` | temperature {temperature} | "
            f"top-p {top_p} | top-k {top_k} | max tokens {max_tokens} | "
            f"{sport} / {position} / {age_group}"
        )

        with st.spinner("CoachBot is writing your plan..."):
            started = time.time()
            answer = None
            answer = None
            used_model = ""
            tried = []
            msg = ""
            try:
                settings = dict(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=int(top_k),
                    max_output_tokens=int(max_tokens),
                )
                try:
                    # Newer Gemini models "think" before answering, which can push a
                    # long coaching plan past Google's deadline. Turn that off so the
                    # answer comes back in seconds, not minutes.
                    config = types.GenerateContentConfig(
                        thinking_config=types.ThinkingConfig(thinking_budget=0),
                        **settings,
                    )
                except Exception:  # noqa: BLE001
                    config = types.GenerateContentConfig(**settings)
                # Try the preferred models in order: a retired model answers 404,
                # so the app walks down the list instead of failing the run.
                RETRYABLE = ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "504", "DEADLINE_EXCEEDED", "overloaded", "high demand")
                for candidate in candidate_models(available_models):
                    tried.append(candidate)
                    response = None
                    for attempt in range(2):
                        try:
                            response = client.models.generate_content(
                                model=candidate,
                                contents=prompt_text,
                                config=config,
                            )
                            break
                        except Exception as model_exc:  # noqa: BLE001
                            msg = str(model_exc)
                            if "NOT_FOUND" in msg or "404" in msg or "no longer available" in msg:
                                break  # retired model: move to the next one
                            if any(token in msg for token in RETRYABLE) and attempt == 0:
                                time.sleep(3)  # busy model: wait once, then retry
                                continue
                            if any(token in msg for token in RETRYABLE):
                                break  # still busy: try the next model instead
                            raise
                    if response is None:
                        continue
                    used_model = candidate
                    answer = getattr(response, "text", None)
                    break
                elapsed = time.time() - started
                if answer is None and not used_model:
                    answer = (
                        "None of the models this key lists would answer. Models "
                        f"tried: {', '.join(tried[:6])}. Error: {msg if tried else 'unknown'}"
                    )
                elif not answer:
                    answer = (
                        "The model returned no text. That usually means a safety "
                        "filter blocked the answer."
                    )
            except Exception as exc:  # noqa: BLE001
                elapsed = time.time() - started
                st.error(
                    "The Gemini request failed. Usual causes: wrong or expired API "
                    "key, a model this key cannot use, or the free-tier quota. "
                    f"({type(exc).__name__}: {exc})"
                )

        if answer:
            st.markdown("---")
            st.markdown(answer)
            st.markdown("---")
            st.download_button(
                "Download this answer as text", answer,
                file_name=f"coachbot_prompt{feature['id']:02d}.txt", mime="text/plain",
            )
            log = st.session_state.setdefault("runs", [])
            log.append(
                {
                    "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "prompt": f"{feature['id']:02d} {feature['name']}",
                    "athlete": f"{sport} / {position} / {age_group}",
                    "temperature": temperature,
                    "top_p": top_p,
                    "top_k": top_k,
                    "model": used_model or active_model,
                    "seconds": round(elapsed, 1),
                    "words": len(answer.split()),
                }
            )
            with st.expander("The exact prompt sent to Gemini"):
                st.code(prompt_text, language="text")

# ----------------------------------------------------------------------------
# Session log
# ----------------------------------------------------------------------------
runs = st.session_state.get("runs", [])
if runs:
    st.markdown("## Session log")
    st.caption(
        "Every run in this session with its parameters. Download it to keep a "
        "record of how the output changes with the temperature and the prompt."
    )
    log_frame = pd.DataFrame(runs)
    st.dataframe(log_frame, use_container_width=True)
    st.download_button(
        "Download session log (CSV)", log_frame.to_csv(index=False),
        file_name="coachbot_session_log.csv", mime="text/csv",
    )

st.markdown("---")
st.caption(
    "CoachBot AI generates guidance from what you type. It cannot see you move, "
    "so check your technique with a coach, teacher or physiotherapist when you "
    "can. Built by Gunveer Singh Dhamo for the Generative A.I summative assessment."
)
