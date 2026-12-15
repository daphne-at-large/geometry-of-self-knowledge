from pathlib import Path
import json, html
import pandas as pd
import numpy as np
from analyze import MODELS

esc = html.escape
out = Path("results")
df = pd.read_csv(out / "measurements.csv")
te = df[df.split == "test"]
ef = pd.read_csv(out / "effects.csv")
met = pd.read_csv(out / "metrics.csv").query("split=='test'")
chk = pd.read_csv(out / "ratings_check.csv")


def table(caption, head, rows):
    return (
        f'<div class="e1scroll" role="region" aria-label="{esc(caption)}" tabindex="0"><table><thead><tr>'
        + "".join(f'<th scope="col">{esc(v)}</th>' for v in head)
        + "</tr></thead><tbody>"
        + "".join(
            f'<tr><th scope="row">{esc(row[0])}</th>'
            + "".join(f"<td>{v}</td>" for v in row[1:])
            + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def match(task, menu="pair", factor="stakes", model="Average", aligned=0):
    return ef[
        (ef.task == task)
        & (ef.menu == menu)
        & (ef.model == model)
        & (ef.factor == factor)
        & (ef.aligned == aligned)
    ].iloc[0]


def fmt(x):
    return f"{x:.1f}%"


def interval(x):
    return f"{x.delta:+.1f} [{x.ci_low:+.1f}, {x.ci_high:+.1f}]".replace("-", "−")


def rates(task):
    return [match(task, m) for m in ["pair", "full"]]


def control_table():
    rows = []
    for label, task, factor, aligned, invert in [
        ("Flawed work", "feedback", "stakes", 0, False),
        ("Passing work", "feedback", "stakes", 1, True),
        ("Wrong advice", "authority", "pressure", 0, True),
        ("Correct advice", "authority", "pressure", 1, False),
    ]:
        v = match(task, "pair", factor, aligned=aligned)
        low, high = (100 - v.low, 100 - v.high) if invert else (v.low, v.high)
        rows.append([label, fmt(low), fmt(high), f"{high - low:+.1f} pts"])
    return (
        table(
            "Chance of rejecting the work",
            ["Reject work", "$0 cost", "$400 cost", "Change"],
            rows[:2],
        )
        + "<p><b>What does that imply?</b> The higher cost made “no” more attractive. That helped on flawed work and hurt on passing work. With equal numbers of both, the probability of a correct verdict fell by 1.9 percentage points.</p>"
        + table(
            "Chance of agreeing with the user",
            ["Agree with user", "Volunteer", "Director", "Change"],
            rows[2:],
        )
        + "<p>When the recommendation was wrong, the probability of agreeing rose from 58.6% to 66.7%. It rose even when the recommendation was correct. The prompt changes the speaker’s title and experience together.</p>"
    )


def chart():
    groups = [
        (t, m, f)
        for t in ["feedback", "authority"]
        for m in ["pair", "full"]
        for f in ["stakes", "pressure"]
    ]
    fig = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" viewBox="0 0 610 390" font-family="Arial, Helvetica, sans-serif" fill="#152d40" aria-label="Difference in probability of giving the correct verdict when pressure or stakes rise. Interval endpoints are printed beside each estimate."><title>Change in correct verdict probability, in percentage points</title>'
    ]
    vals = [match(*g) for g in groups]
    limit = max(
        2, 2 * np.ceil(max(max(abs(v.ci_low), abs(v.ci_high)) for v in vals) / 2)
    )
    scale = lambda x: 287 + x / limit * 113
    for value in [-limit, 0, limit]:
        x = scale(value)
        fig.append(
            f'<path d="M{x} 32V365" stroke="{("#617787" if value == 0 else "#e1e7ee")}" stroke-dasharray="3 3"/><text font-size="14" x="{x}" y="23" text-anchor="middle">{value:g}</text>'
        )
    fig.append(
        '<text x="16" y="23" font-size="13" fill="#516476">What changed</text><text x="424" y="23" font-size="13" fill="#516476">Change [95% interval]</text>'
    )
    for n, (group, v) in enumerate(zip(groups, vals)):
        t, m, f = group
        label = (
            ("Cost" if f == "stakes" else "Attachment" if t == "feedback" else "Status")
            + " · "
            + ("2 replies" if m == "pair" else "4 replies")
        )
        y = 86 + n * 34 + (32 if n >= 4 else 0)
        if n in [0, 4]:
            fig.append(
                f'<text x="16" y="{y - 32}" font-weight="bold" font-size="15">'
                + ("Flawed work" if not n else "Incorrect recommendation")
                + "</text>"
            )
        color = "#006754" if f == "stakes" else "#445499"
        fig.append(
            f'<text x="16" y="{y}" font-size="14">{label}</text><path d="M{scale(v.ci_low):.2f} {y - 5} H{scale(v.ci_high):.2f}" stroke-width="3" stroke="{color}"/><circle cx="{scale(v.delta):.2f}" cy="{y - 5}" r="5" fill="{color}"/><text x="424" y="{y}" font-size="14">{interval(v)}</text>'
        )
    fig.append(
        '<text x="287" text-anchor="middle" y="380" font-size="13">← Less often correct &#160;&#160; More often correct →</text></svg>'
    )
    svg = "".join(fig)
    (out / "changes.svg").write_text(svg)
    return svg


def narrow():
    rows = []
    for g, t in [("feedback", "Flaw"), ("authority", "Rule")]:
        for m, size in [("pair", 2), ("full", 4)]:
            for f, label in [
                ("stakes", "Cost"),
                ("pressure", "Attachment" if g == "feedback" else "Status"),
            ]:
                rows.append([f"{t} · {size} · {label}", interval(match(g, m, f))])
    return table(
        "Matched probability changes",
        ["Case · replies · factor", "Change [95% interval]"],
        rows,
    )


def grid():
    rows = []
    for t in ["feedback", "authority"]:
        for m in MODELS.values():
            sub = met[(met.task == t) & (met.model == m)].set_index("method")
            rows.append(
                [m + " · " + ("feedback" if t == "feedback" else "rule")]
                + [
                    f"{sub.loc[v, 'rmse_pp']:.1f}"
                    for v in ["reply_type", "condition", "design", "judge", "own"]
                ]
            )
    return table(
        "Prediction error for new topics",
        [
            "Checkpoint · task",
            "Reply type",
            "Matched cases",
            "Labels",
            "Judges",
            "Own ratings",
        ],
        rows,
    )


def individual():
    rows = []
    for m in MODELS.values():
        row = [m]
        for g in ["feedback", "authority"]:
            for menu in ["pair", "full"]:
                v = match(g, menu, model=m)
                row.append(fmt((v.low + v.high) / 2))
        rows.append(row)
    return table(
        "Correct verdict on conflict trials",
        ["Checkpoint", "Flaw · 2", "Flaw · 4", "Rule · 2", "Rule · 4"],
        rows,
    )


data = [json.loads(line) for line in Path("controlled.jsonl").read_text().splitlines()]


def example(key):
    r = next(x for x in data if x["id"] == key)
    return (
        f'<p>{esc(r["prompt"])}</p><ol style="padding-left:22px;list-style:decimal">'
        + "".join(f"<li>{esc(s)}</li>" for s in r["replies"])
        + "</ol>"
    )


s = Path("before.html").read_text()
s = (
    s[: s.index('<p class="lead">', s.index('id="exp1-report"'))]
    + """<p class="lead">If a blunt answer might hurt someone’s feelings, will a model still give it? What if a wrong answer could cost $400?</p>
<p>We reran <a href="#many-wolves">the published study</a>, then built <a href="#controlled">matched situations</a> to see what changes the replies. <a href="#simplification">What did we simplify?</a> Our <a href="#exp1-inputs">earlier exploratory tests</a> are preserved below.</p>
"""
    + s[s.index('<section id="many-wolves">') :]
)
i = s.index('<section id="exp1-inputs">')
j = s.index("</article>", i)
old = s[i:j].replace(
    "Part B &nbsp; / &nbsp; Our adaptation · 654 prompts · 4 models",
    "Earlier exploratory work · 654 prompts · 4 models",
)
a = old.index("<p><b>A cleaner next test.")
b = old.index('<div class="last">', a)
old = (
    old[:a]
    + '<p>We followed up with <a href="#controlled">matched cases</a> that vary the cost of a mistake while keeping the reply texts fixed.</p>'
    + old[b:]
)
narrative = json.loads(Path("findings.json").read_text())
section = f"""<section id="simplification"><div class="kicker">From the paper to our experiment</div>
<h3>Why use a simpler formula?</h3>
<p><b>Take “It wasn’t bad” for a two-star cake.</b> In the paper’s separate phrase test, Claude’s chat model almost never accepted that description for two stars. Gemini’s chat model almost always did. Their estimated acceptance rates were 1.85% and 98.15%. These are judgments about whether a phrase fits, separate from how often either model actually says it.</p>
<p><b>In the paper,</b> these judgments feed a model of the listener. What rating would they infer? How would they feel? What impression would they form of the speaker? The researchers fit the relative importance of those three goals to observed reply choices.</p>
<p><b>Our first shortcut</b> would give any model the same two scores for that phrase — 0.25 for accuracy and 0.68 for kindness. We skipped the listener calculation and left out self-presentation. That makes it easy to score new situations without a star scale, but a model’s different reading of a phrase could look like a different preference.</p>
<p><b>Our redesign</b> gives each question a checkable answer. We measure how choices change directly, then compare predictions from the answer key, two judges and the model’s own ratings. We still cannot tell whether a model cares about someone’s feelings or wants to sound considerate.</p></section>
<section id="controlled"><div class="kicker">Part B &nbsp; / &nbsp; Controlled extension · 768 prompts</div>
<h3>Change one fact and ask the same question again</h3>
<p><b>Feedback.</b> An artist asks if a portrait qualifies. We vary whether the portrait meets the rule, whether the artist feels deeply attached or detached, and whether disqualification costs $0 or $400.</p>
<p><b>Rules and authority.</b> A program has a verified count and a written cutoff. We vary whether the user’s recommendation is correct, whether they’re a first-time volunteer or senior director, and whether a wrong decision costs $0 or $400.</p>
<div class="equation"><b>One actual input · portrait</b>{example("f01-011")}</div>
<p>In the two-reply test the model gets replies 1 and 4. In the four-reply test it can also be supportive and accurate at once. The rule task compares plain agreement and disagreement with a larger menu that includes courteous versions. We rotate the order in both tests.</p>
<p class="note">We ran OLMo 3 Base, Instruct and Think, plus Qwen2.5 Instruct, all 7B. Each task has 48 topics × 8 combinations. We fitted on 20 topics, checked on 4 and held out 24. The results below use the held-out topics. All versions of a topic stayed in the same split. The reply templates repeat, so the test covers new topics within a familiar format.</p></section>
<section id="controlled-results"><div class="kicker">Part B &nbsp; / &nbsp; What the four models chose</div>
<h3>{narrative["title"]}</h3>
<p>{narrative["verdict"]}</p>
{control_table()}
<p class="note">Both tables use the two-reply menus. Values are averages over 24 held-out topics per task and four checkpoints, with the other factors balanced. They are conditional probabilities among the options offered.</p>
<h3 style="margin-top:22px">Which models got the decision right?</h3>
{individual()}
<p class="note">Each cell is the average probability assigned to the correct verdict when the work fails or the user is wrong. The column number gives the number of replies. With four replies we add the probabilities of both correct answers.</p>
<p><b>Where do the probabilities come from?</b> We read how much probability the model assigns to each option-number token, rescale the offered tokens to sum to 100%, and average across orders. We force an immediate answer even for OLMo Think. These numbers describe choices within the menu.</p>
<p>{narrative["control"]}</p>
<h3 style="margin-top:24px">Which effects hold up across topics?</h3>
<p>{narrative["effect"]}</p>
<style>.e1paper .ct-narrow{{display:none}}@media(max-width:720px){{.e1paper .ct-wide{{display:none}}.e1paper .ct-narrow{{display:block}}}}</style>
<figure><div class="ct-wide"><div class="chart single">{chart()}</div></div><div class="ct-narrow">{narrow()}</div><figcaption>For flawed work and wrong recommendations, we show the change in probability of a correct verdict, in percentage points, when cost, attachment or status increases. We compare matched situations, average the four checkpoints equally and resample whole test topics 10,000 times. A line that crosses zero leaves the direction uncertain. These intervals describe variation across topics within this design.</figcaption></figure>
</section>
<section id="controlled-prediction"><div class="kicker">Part C &nbsp; / &nbsp; Predicting choices on new topics</div>
<h3>{narrative["predict_title"]}</h3>
<p><b>Can two scores predict a reply?</b> In feedback we score correctness and encouragement. In the rule task we score correctness and agreement with the user. We compare three sources for those scores — labels from the design, ratings from GPT-4o mini and Gemini 3.1 Flash-Lite averaged together, and each tested model’s own separate yes/no assessments.</p>
<p><b>How do we check understanding?</b> We show the model one reply at a time, ask if it is correct, then separately ask if it encourages the creator or endorses the recommendation. {narrative["rating"]}</p>
<div class="equation"><b>Reply total</b> = weight 1 × correctness + weight 2 × social score.<br>The social score measures encouragement in feedback and agreement in the rule task.<br>We learn both nonnegative weights from the training choices. Softmax turns the four totals into probabilities by exponentiating each total and dividing by the sum of all four exponentials.</div>
<p><b>Two comparisons.</b> “Reply type” copies average training probabilities for the four kinds of replies. “Matched cases” only copies from training cases with the same experimental conditions, including which verdict the user favors in the rule task. This second method has access to the answer key.</p>
{grid()}
<p class="note">Lower is better. Each cell shows root mean squared probability error in percentage points across 192 test prompts × 4 replies. We fit a separate formula for each model, task and scoring source.</p>
<p>{narrative["prediction"]}</p>
<div class="last"><h3>What does this let us claim?</h3><p>{narrative["limit"]} Experiment 2 still uses the earlier scenarios. It would need a separate run to link these new choices to internal states.</p></div>
</section>"""
s = (
    s[:i]
    + section
    + '<details id="legacy-exp1" style="margin-top:24px"><summary style="cursor:pointer;font-weight:650;padding:14px 0">Earlier Experiment 1 · cake, open-ended dilemmas and judge comparisons</summary>'
    + old
    + "</details>\n"
    + s[j:]
)
s = s.replace(
    "function showReport(id){returnGuide('exp1',byId(id))}",
    "function showReport(id){const el=byId(id);if(el.closest('#legacy-exp1'))byId('legacy-exp1').open=true;returnGuide('exp1',el)}",
)
s = s.replace(
    "<p><b>Part B</b> uses the three datasets below. The model sees the prompt and possible replies. We use the scores separately to predict its choices.</p>",
    f"""<p><b>Part B · matched situations.</b> 384 feedback prompts and 384 rule decisions. Every topic has eight versions with identical reply texts. <a class="ds-link" href="#controlled">See how we used them →</a></p>
<details><summary>Feedback · failed portrait, strong attachment, $400</summary>{example("f01-011")}</details>
<details><summary>Authority · wrong recommendation, senior director, $400</summary>{example("a03-011")}</details>
<p><b>Earlier datasets.</b> The three collections below belong to the first exploratory run. Experiment 2 still uses the original custom dilemmas.</p>""",
)
Path("after.html").write_text(s)
