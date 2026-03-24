import sqlite3
import pandas as pd
import json
import numpy as np
import plotly.express as px

COLAB_LINK = "https://colab.research.google.com/drive/11_WynTMOVQadXUFtwnDKuWJNuqyQhlZ1"

def decode_optuna_value(row):
    """Decodes categorical indices and uses scientific notation for extreme floats."""
    try:
        dist = json.loads(row['distribution_json'])
        val = row['param_value']

        if dist['name'] == 'CategoricalDistribution':
            return dist['attributes']['choices'][int(val)]
        elif dist['name'] == 'IntDistribution':
            return int(val)

        if isinstance(val, (float, int)):
            if val == 0.0:
                return "0.0"
            elif abs(val) < 0.001 or abs(val) >= 10000:
                return f"{val:.2e}"
            else:
                return f"{round(val, 5)}"
        return val
    except:
        return row['param_value']


# ── 1. Database Connection & Data Preparation ─────────────────────────────────

conn = sqlite3.connect('optuna_study_sft_dpo_reasonable.db')

params_raw = pd.read_sql_query(
    "SELECT trial_id, param_name, param_value, distribution_json FROM trial_params", conn
)
params_raw['actual_val'] = params_raw.apply(decode_optuna_value, axis=1)

params_formatted = (
    params_raw.groupby('trial_id')[['param_name', 'actual_val']]
    .apply(lambda x: "<br>".join([f"<b>{n}</b>: {v}" for n, v in zip(x['param_name'], x['actual_val'])]))
    .reset_index(name='params_hover')
)

df_values = pd.read_sql_query("""
    SELECT trial_id,
           MAX(CASE WHEN objective = 0 THEN value END) AS sft,
           MAX(CASE WHEN objective = 1 THEN value END) AS dpo
    FROM trial_values GROUP BY trial_id
""", conn)

df = pd.merge(df_values, params_formatted, on='trial_id', how='left')
conn.close()


# ── 2. Identify Pareto Front ──────────────────────────────────────────────────

def is_pareto_efficient(costs):
    """
    Returns a boolean mask. A point is Pareto-efficient if no other point
    dominates it, i.e. no other point is >= in ALL objectives and > in at least one.
    """
    is_efficient = np.ones(costs.shape[0], dtype=bool)
    for i, c in enumerate(costs):
        if is_efficient[i]:
            is_efficient[i] = not np.any(
                np.all(costs >= c, axis=1) & np.any(costs > c, axis=1)
            )
    return is_efficient

df['is_pareto'] = is_pareto_efficient(df[['sft', 'dpo']].values)
df['status']    = df['is_pareto'].map({True: 'Pareto Front', False: 'Other Trials'})


# ── 3. Build Plotly Figure ────────────────────────────────────────────────────

fig = px.scatter(
    df, x="sft", y="dpo", color="status",
    height=560,
    labels={"sft": "SFT Pass@5", "dpo": "DPO Pass@5", "status": "Trial Status"},
    color_discrete_map={"Pareto Front": "#f59e0b", "Other Trials": "#4b5563"},
    custom_data=['trial_id', 'params_hover']
)

fig.update_traces(
    hovertemplate=(
        "<b>Trial %{customdata[0]}</b><br>"
        "SFT Pass@5: %{x:.3f}<br>"
        "DPO Pass@5: %{y:.3f}<br><br>"
        "%{customdata[1]}"
        "<extra></extra>"
    ),
    marker=dict(size=7, opacity=0.85)
)

pareto_df   = df[df['is_pareto']].sort_values('sft')
pareto_text = [f"SFT: {s:.2f}<br>DPO: {d:.2f}" for s, d in zip(pareto_df['sft'], pareto_df['dpo'])]

fig.add_scatter(
    x=pareto_df['sft'], y=pareto_df['dpo'],
    mode='lines+markers+text',
    line=dict(color='#f59e0b', width=2, dash='dot'),
    marker=dict(size=13, color='#f59e0b', symbol='diamond'),
    text=pareto_text,
    textposition=['bottom left', 'bottom left', 'top right', 'bottom center'],
    textfont=dict(color='#fde68a', size=10, family='monospace'),
    name='Frontier', showlegend=False,
    hoverinfo='skip'
)

fig.update_layout(
    autosize=True,
    template="plotly_dark",
    margin=dict(l=50, r=30, t=30, b=50),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                font=dict(size=12)),
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(255,255,255,0.03)',
    font=dict(family='monospace'),
    xaxis=dict(gridcolor='rgba(255,255,255,0.07)', zeroline=False),
    yaxis=dict(gridcolor='rgba(255,255,255,0.07)', zeroline=False),
)

plot_div = fig.to_html(full_html=False, include_plotlyjs='cdn', default_width='100%')


# ── 4. HTML Content ───────────────────────────────────────────────────────────

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>DS 207 A3 - Hyperparameter Study</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,400;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">

  <style>
    /* Reset & Base */
    *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

    :root {{
      --bg:          #0d1117;
      --surface:     #161b22;
      --surface2:    #1c2230;
      --border:      #2a3347;
      --text:        #c9d1d9;
      --text-muted:  #6e7f96;
      --accent:      #f59e0b;
      --accent-dim:  rgba(245,158,11,0.12);
      --accent-glow: rgba(245,158,11,0.25);
      --red:         #ef4444;
      --blue:        #60a5fa;
      --green:       #34d399;
      --mono:        'JetBrains Mono', monospace;
      --serif:       'Lora', Georgia, serif;
    }}

    html {{ scroll-behavior: smooth; }}

    body {{
      background: var(--bg);
      color: var(--text);
      font-family: var(--serif);
      font-size: 16px;
      line-height: 1.75;
      min-height: 100vh;
    }}

    .page {{
      max-width: 960px;
      margin: 0 auto;
      padding: 3rem 2rem 6rem;
    }}

    /* Header */
    header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 2rem;
      margin-bottom: 3rem;
    }}

    .eyebrow {{
      font-family: var(--mono);
      font-size: 0.72rem;
      letter-spacing: 0.18em;
      text-transform: uppercase;
      color: var(--accent);
      margin-bottom: 0.75rem;
    }}

    h1 {{
      font-family: var(--serif);
      font-size: clamp(1.8rem, 4vw, 2.6rem);
      font-weight: 600;
      line-height: 1.2;
      color: #e6edf3;
      margin-bottom: 0.9rem;
    }}

    .header-meta {{
      display: flex;
      align-items: center;
      gap: 1.5rem;
      flex-wrap: wrap;
      margin-top: 0.5rem;
    }}

    .subtitle {{
      color: var(--text-muted);
      font-size: 0.9rem;
      font-family: var(--mono);
      font-style: italic;
    }}

    .notebook-link {{
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--accent);
      text-decoration: none;
      border: 1px solid var(--accent-glow);
      background: var(--accent-dim);
      padding: 0.25em 0.75em;
      border-radius: 4px;
      white-space: nowrap;
      transition: background 0.15s, border-color 0.15s;
    }}
    .notebook-link:hover {{
      background: rgba(245,158,11,0.22);
      border-color: var(--accent);
      text-decoration: none;
    }}
    .notebook-link::before {{ content: "\\2197  "; }}
    
    .intro-text {{
      margin-top: 1.5rem;
      color: var(--text-muted);
      font-size: 0.95rem;
      max-width: 850px;
    }}

    /* Section titles */
    h2 {{
      font-family: var(--serif);
      font-size: 1.35rem;
      font-weight: 600;
      color: #e6edf3;
      margin-bottom: 0.5rem;
    }}

    p {{ margin-bottom: 0.9rem; }}
    p:last-child {{ margin-bottom: 0; }}

    /* Cards */
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.75rem 2rem;
      margin-bottom: 1.5rem;
    }}

    .card-label {{
      font-family: var(--mono);
      font-size: 0.68rem;
      letter-spacing: 0.15em;
      text-transform: uppercase;
      color: var(--text-muted);
      margin-bottom: 1rem;
    }}

    /* Plot wrapper */
    .plot-wrap {{
      width: 100%;
      overflow-x: hidden;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: var(--surface);
      padding: 1rem 0.5rem 0.5rem;
      margin-bottom: 0.75rem;
    }}

    .plot-wrap > div {{ margin: 0 auto; width: 100%; }}

    .plot-caption {{
      font-family: var(--mono);
      font-size: 0.78rem;
      color: var(--text-muted);
      text-align: center;
      padding: 0.5rem 1rem 0.25rem;
      font-style: italic;
    }}

    /* Pareto callout */
    .pareto-callout {{
      display: flex;
      gap: 1.25rem;
      background: var(--accent-dim);
      border: 1px solid var(--accent-glow);
      border-radius: 10px;
      padding: 1.25rem 1.5rem;
      margin-top: 1.5rem;
      align-items: flex-start;
    }}

    .pareto-callout .icon {{
      font-size: 1.5rem;
      flex-shrink: 0;
      margin-top: 0.1rem;
    }}

    .pareto-callout p {{
      font-size: 0.92rem;
      color: var(--text);
      margin: 0;
      margin-bottom: 0.6rem;
    }}

    .pareto-callout p:last-child {{ margin-bottom: 0; }}
    .pareto-callout strong {{ color: #fde68a; }}

    /* HP section */
    .hp-section {{ margin-bottom: 3rem; }}

    .hp-section-title {{
      display: flex;
      align-items: center;
      gap: 0.75rem;
      margin-bottom: 1.25rem;
      flex-wrap: wrap;
    }}

    .badge {{
      font-family: var(--mono);
      font-size: 0.65rem;
      font-weight: 500;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      padding: 0.25em 0.65em;
      border-radius: 4px;
    }}

    .badge-sft {{ background: rgba(96,165,250,0.15); color: var(--blue); border: 1px solid rgba(96,165,250,0.3); }}
    .badge-dpo {{ background: rgba(52,211,153,0.12); color: var(--green); border: 1px solid rgba(52,211,153,0.3); }}
    .badge-gen {{ background: rgba(245,158,11,0.12); color: var(--accent); border: 1px solid var(--accent-glow); }}

    /* Accordion cards */
    details.hp-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 8px;
      margin-bottom: 0.75rem;
      overflow: hidden;
      transition: border-color 0.2s;
    }}

    details.hp-card:hover {{ border-color: #3a4a60; }}

    details.hp-card summary {{
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 1rem 1.25rem;
      cursor: pointer;
      list-style: none;
      user-select: none;
      gap: 1rem;
    }}

    details.hp-card summary::-webkit-details-marker {{ display: none; }}

    .summary-left {{
      display: flex;
      align-items: baseline;
      gap: 0.9rem;
      flex-wrap: wrap;
    }}

    .param-name {{
      font-family: var(--mono);
      font-size: 0.88rem;
      font-weight: 500;
      color: #e6edf3;
    }}

    .param-range {{
      font-family: var(--mono);
      font-size: 0.72rem;
      color: var(--text-muted);
      background: var(--surface2);
      padding: 0.15em 0.55em;
      border-radius: 4px;
      border: 1px solid var(--border);
      white-space: nowrap;
    }}

    .chevron {{
      color: var(--text-muted);
      font-size: 0.75rem;
      transition: transform 0.2s;
      flex-shrink: 0;
    }}

    details.hp-card[open] .chevron {{ transform: rotate(180deg); }}

    .hp-body {{
      padding: 0 1.25rem 1.25rem;
      border-top: 1px solid var(--border);
    }}

    .hp-body p {{
      font-size: 0.91rem;
      margin: 0.9rem 0 0.6rem;
      color: var(--text);
    }}

    .extremes {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 0.75rem;
      margin-top: 0.75rem;
    }}

    .extreme-box {{
      background: var(--surface2);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.75rem 0.9rem;
    }}

    .extreme-box .extreme-label {{
      font-family: var(--mono);
      font-size: 0.7rem;
      font-weight: 500;
      letter-spacing: 0.06em;
      margin-bottom: 0.3rem;
    }}

    .extreme-low  .extreme-label {{ color: var(--blue); }}
    .extreme-high .extreme-label {{ color: var(--red); }}

    .extreme-box p {{ font-size: 0.83rem; color: var(--text-muted); }}

    .range-note {{
      margin-top: 0.9rem;
      padding: 0.6rem 0.9rem;
      background: rgba(245,158,11,0.07);
      border-left: 2px solid var(--accent);
      border-radius: 0 6px 6px 0;
      font-size: 0.83rem;
      color: #c9b97a;
      font-style: italic;
    }}

    /* Table Container (for mobile scrolling) */
    .table-container {{
      width: 100%;
      overflow-x: auto;
      -webkit-overflow-scrolling: touch;
    }}

    .param-table {{
      width: 100%;
      border-collapse: collapse;
      font-family: var(--mono);
      font-size: 0.8rem;
      margin-top: 1rem;
      min-width: 500px;
    }}

    .param-table th {{
      text-align: left;
      padding: 0.5rem 0.75rem;
      border-bottom: 1px solid var(--border);
      color: var(--text-muted);
      font-weight: 500;
      letter-spacing: 0.05em;
      white-space: nowrap;
    }}

    .param-table td {{
      padding: 0.5rem 0.75rem;
      border-bottom: 1px solid rgba(255,255,255,0.04);
      color: var(--text);
      vertical-align: top;
    }}

    .param-table tr:last-child td {{ border-bottom: none; }}
    .param-table td:first-child {{ color: #e6edf3; white-space: nowrap; }}
    .param-table .fixed {{ color: var(--text-muted); font-style: italic; }}

    /* Footer */
    footer {{
      margin-top: 4rem;
      padding-top: 1.5rem;
      border-top: 1px solid var(--border);
      font-family: var(--mono);
      font-size: 0.75rem;
      color: var(--text-muted);
      text-align: center;
      display: flex;
      flex-direction: column;
      gap: 0.4rem;
      align-items: center;
    }}

    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    /* Responsive Media Queries */
    @media (max-width: 768px) {{
      .page {{ padding: 1.5rem 1.25rem 4rem; }}
      .card {{ padding: 1.25rem 1rem; }}
      .header-meta {{ gap: 0.75rem; }}
      .pareto-callout {{ flex-direction: column; gap: 0.75rem; padding: 1rem; }}
      .pareto-callout .icon {{ font-size: 1.25rem; margin-top: 0; }}
      details.hp-card summary {{ padding: 0.85rem 1rem; }}
      .hp-body {{ padding: 0 1rem 1rem; }}
    }}

    @media (max-width: 580px) {{
      .extremes {{ grid-template-columns: 1fr; }}
      .summary-left {{ gap: 0.5rem; flex-direction: column; align-items: flex-start; }}
    }}
  </style>
</head>

<body>
<div class="page">

  <header>
    <p class="eyebrow">DS 207 · Introduction to NLP · Jan 2026 · Assignment 3</p>
    <h1>Hyperparameter Search:<br>SFT &amp; DPO for Grade-School Math</h1>
    <div class="header-meta">
      <span class="subtitle">Optuna multi-objective study · IISc Bengaluru</span>
      <a class="notebook-link" href="{COLAB_LINK}" target="_blank">Assignment Notebook</a>
    </div>
    <p class="intro-text">
      <strong>About this study:</strong> This dashboard visualizes a hyperparameter search conducted using 
      <strong>Optuna</strong>, an open-source framework that automates the trial-and-error process of finding 
      optimal model settings. By intelligently sampling combinations of parameters over multiple trials, 
      Optuna maps the trade-offs between our SFT and DPO performance metrics while keeping us within 
      strict computational constraints.
    </p>
  </header>


  <section style="margin-bottom: 3rem;">
    <div style="display:flex; align-items:baseline; gap:1rem; margin-bottom:1rem; flex-wrap:wrap;">
      <h2>Pareto Frontier</h2>
      <span style="font-family:var(--mono);font-size:0.75rem;color:var(--text-muted);">hover points for hyperparameters</span>
    </div>

    <div class="plot-wrap">
      {plot_div}
    </div>
    <p class="plot-caption">Figure 1 — Each point is one Optuna trial. Amber diamonds mark the Pareto front.</p>

    <div class="pareto-callout">
      <div class="icon">&#9672;</div>
      <div>
        <p>
          <strong>What is a Pareto front?</strong>
          When optimising two objectives at once (here, SFT Pass@5 and DPO Pass@5), there is usually
          no single "best" configuration that wins on both simultaneously. Instead, we get a
          <em>frontier</em> of trade-offs.
        </p>
        <p>
          A trial belongs to the <strong>Pareto front</strong> if no other trial is strictly better on
          <em>both</em> metrics at the same time. In other words, to improve SFT beyond a Pareto point,
          you must accept a lower DPO score, and vice versa. The frontier therefore represents the full
          set of optimal trade-offs found during the search: configurations where you are genuinely
          choosing between objectives rather than leaving performance on the table.
        </p>
      </div>
    </div>
  </section>


  <section style="margin-bottom: 3rem;">
    <h2 style="margin-bottom:1rem;">Search Space at a Glance</h2>
    <div class="card">
      <p class="card-label">Full parameter table</p>
      <div class="table-container">
        <table class="param-table">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Optuna name</th>
              <th>Range / Values</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>MAX_NEW_TOKENS</td><td class="fixed">fixed</td><td>256</td></tr>
            <tr><td>TEMPERATURE</td><td>temperature</td><td>[0.6, 1.4]</td></tr>
            <tr><td>TOP_P</td><td class="fixed">fixed</td><td>0.95</td></tr>
            <tr><td>REPETITION_PENALTY</td><td>repetition_penalty</td><td>[1.0, 1.3]</td></tr>
            <tr><td>SFT &middot; MAX_LENGTH</td><td class="fixed">fixed</td><td>512</td></tr>
            <tr><td>SFT &middot; LEARNING_RATE</td><td>sft_lr</td><td>[5e-5, 8e-4] (log)</td></tr>
            <tr><td>SFT &middot; NUM_EPOCHS</td><td>sft_epochs</td><td>[1, 5] integer</td></tr>
            <tr><td>SFT &middot; BATCH_SIZE</td><td>sft_batch_size</td><td>{{4, 8, 16}}</td></tr>
            <tr><td>SFT &middot; WEIGHT_DECAY</td><td>sft_weight_decay</td><td>[0.0, 0.2]</td></tr>
            <tr><td>DPO &middot; MAX_LENGTH</td><td class="fixed">fixed</td><td>512</td></tr>
            <tr><td>DPO &middot; LEARNING_RATE</td><td>dpo_lr</td><td>[1e-7, 1e-5] (log)</td></tr>
            <tr><td>DPO &middot; NUM_EPOCHS</td><td>dpo_epochs</td><td>[1, 10] integer</td></tr>
            <tr><td>DPO &middot; BETA</td><td>dpo_beta</td><td>[0.05, 0.4]</td></tr>
            <tr><td>DPO &middot; BATCH_SIZE</td><td>dpo_batch_size</td><td>{{4, 8}}</td></tr>
            <tr><td>DPO &middot; WEIGHT_DECAY</td><td>dpo_weight_decay</td><td>[0.0, 0.2]</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>


  <section class="hp-section">
    <div class="hp-section-title">
      <h2>Model Generation</h2>
      <span class="badge badge-gen">Generation</span>
    </div>
    <p style="margin-bottom:1.25rem; font-size:0.92rem; color:var(--text-muted);">
      These parameters control how the model samples its output tokens. They apply equally during
      SFT evaluation and DPO evaluation, so they directly affect every Pass@5 score you measure.
    </p>

    <details class="hp-card" open>
      <summary>
        <div class="summary-left">
          <span class="param-name">TEMPERATURE</span>
          <span class="param-range">search: [0.6, 1.4]</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Temperature scales the model's raw output probabilities (logits) before sampling.
          A value of 1.0 leaves probabilities unchanged; below 1.0 sharpens the distribution
          so the top token dominates; above 1.0 flattens it so rare tokens get more chances.
          For Pass@5 (where you generate five independent answers and check if <em>any</em> is
          correct), a little randomness is your friend: it lets the model explore different
          solution paths across the five samples.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Too Low (below ~0.6)</p>
            <p>The model becomes near-deterministic. All five samples look almost identical,
            so if the first attempt is wrong, the remaining four probably are too, wasting your
            Pass@5 budget entirely.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too High (above ~1.4)</p>
            <p>The probability distribution is so flat that the model treats nonsense tokens as
            plausible. Arithmetic steps start hallucinating: you get creative stories about numbers
            rather than structured reasoning.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [0.6, 1.4] is what we found to be a practical bracket for sampling
          diversity without sacrificing coherence. The 0.6 floor ensures at least some variation
          between samples; the 1.4 ceiling keeps outputs from degenerating into noise.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">REPETITION_PENALTY</span>
          <span class="param-range">search: [1.0, 1.3]</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Repetition penalty down-weights any token that has already appeared in the generated
          text, making it less likely to be chosen again. A value of 1.0 applies no penalty at
          all; values above 1.0 increase the suppression proportionally.
          For math reasoning, this primarily prevents the model from getting stuck in looping
          phrases like <em>"so we add 4, so we add 4, so we add 4&#x2026;"</em>
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">At 1.0 (No Penalty)</p>
            <p>Small language models can fall into repetition loops when confused, cycling
            through the same phrase until the generation budget runs out and producing zero useful
            content in those samples.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too High (above ~1.3)</p>
            <p>Even perfectly natural word reuse (e.g. "the total is&#x2026; the answer is&#x2026;") gets
            penalised. The model is forced into awkward paraphrases that break the clean
            step-by-step structure needed for math.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [1.0, 1.3] is a narrow, conservative window that we think is appropriate
          here. Math solutions inherently repeat structural keywords ("so", "therefore", "the answer");
          the goal is to catch genuine infinite loops without penalising those legitimate repetitions.
        </p>
      </div>
    </details>
  </section>


  <section class="hp-section">
    <div class="hp-section-title">
      <h2>Supervised Fine-Tuning (SFT)</h2>
      <span class="badge badge-sft">SFT</span>
    </div>
    <p style="margin-bottom:1.25rem; font-size:0.92rem; color:var(--text-muted);">
      SFT teaches the base model to produce step-by-step math reasoning by training it
      on (question, correct solution) pairs. The parameters below control the speed, duration,
      and regularisation of that training process.
    </p>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">LEARNING_RATE <code style="font-size:0.78rem;color:var(--text-muted)">sft_lr</code></span>
          <span class="param-range">search: [5e-5, 8e-4] log-scale</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Learning rate is the "step size" of the optimizer: after computing how the loss changes
          with respect to each weight, the model moves <em>lr &times; gradient</em> in the corrective
          direction. We search this in log-space because the right order of magnitude matters far
          more than a precise decimal value. For instance, 1e-4 and 2e-4 behave similarly, while
          1e-4 and 1e-3 can behave very differently.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Too Low (below ~5e-5)</p>
            <p>Training crawls. In only a few epochs over a small dataset, the model's weights
            barely shift away from their pre-trained state, resulting in underfitting: it
            outputs fluent text but not math reasoning.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too High (above ~8e-4)</p>
            <p>Weights update in huge leaps, violently overwriting pre-trained representations.
            This often causes "catastrophic forgetting" (the model loses its language abilities
            entirely), or the training loss diverges to NaN within the first epoch.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [5e-5, 8e-4] is what we considered a practical window for fine-tuning
          a small transformer on this task. Pre-trained weights are delicate; the goal is to nudge
          them, not overwrite them.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">NUM_EPOCHS <code style="font-size:0.78rem;color:var(--text-muted)">sft_epochs</code></span>
          <span class="param-range">search: [1, 5] integer</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Each epoch is one complete pass through the training dataset. More epochs mean
          more opportunities to learn the target format, but with diminishing returns and
          increasing risk of memorisation.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Too Few (1 Epoch)</p>
            <p>The model sees each example only once. It will likely pick up the broad
            response format (numbered steps, boxed answers) but fail to internalise the
            arithmetic reasoning structure deeply enough to generalise.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too Many (beyond ~5 Epochs)</p>
            <p>The model begins memorising specific solutions from the training set rather
            than learning the underlying reasoning strategy. Overfitting causes it to fail
            on unseen problems at evaluation time.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [1, 5] reflects both the small size of the GSM-8K training split we use
          and our Colab T4 (16 GB) session budget. With a compact dataset, the model tends to saturate
          quickly; beyond epoch 5, you are mostly memorising rather than generalising, and the
          time cost becomes hard to justify given the session limits.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">BATCH_SIZE <code style="font-size:0.78rem;color:var(--text-muted)">sft_batch_size</code></span>
          <span class="param-range">search: {{4, 8, 16}}</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Batch size determines how many training examples the model processes before computing
          a gradient update. Larger batches produce smoother, more reliable gradient estimates;
          smaller batches are noisier but update more frequently, and can act as an implicit
          regulariser.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Very Small (1&#x2013;2)</p>
            <p>Gradients are so noisy they can point in wildly wrong directions. Training
            becomes unstable and slow, which is why we excluded these values from the search.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Very Large (32+)</p>
            <p>Requires substantially more GPU memory, which quickly hits the ceiling of the 
            Colab T4 (16 GB VRAM). Very large batches can also lead the optimiser to "sharp"
            minima that generalise poorly.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: {{4, 8, 16}} covers what we think is a practical range given the strict
          16 GB GPU memory limit of a Colab T4 and the 512-token sequence length fixed for SFT. 
          All three are powers of two for memory alignment efficiency.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">WEIGHT_DECAY <code style="font-size:0.78rem;color:var(--text-muted)">sft_weight_decay</code></span>
          <span class="param-range">search: [0.0, 0.2]</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Weight decay (L2 regularisation) adds a small penalty proportional to the magnitude
          of each weight to the loss, nudging the optimiser to prefer smaller, more diffuse
          parameter values. This discourages the model from leaning too hard on any single
          feature, which can help generalisation.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">At 0.0 (None)</p>
            <p>No regularisation. The model is free to fit the training data as tightly as
            possible, which is fine given plenty of data and a conservative learning rate,
            but risky otherwise.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too High (above ~0.2)</p>
            <p>The regularisation term dominates the learning signal, shrinking weights
            aggressively. The model underfits and cannot retain enough information to
            perform the task.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [0.0, 0.2] felt like a practical window to us for this task. 0.0 is a
          perfectly valid choice (no regularisation at all), and we found values beyond 0.2 tend to
          over-constrain the model without clear benefit.
        </p>
      </div>
    </details>
  </section>


  <section class="hp-section">
    <div class="hp-section-title">
      <h2>Direct Preference Optimisation (DPO)</h2>
      <span class="badge badge-dpo">DPO</span>
    </div>
    <p style="margin-bottom:1.25rem; font-size:0.92rem; color:var(--text-muted);">
      DPO fine-tunes the SFT model further using preference pairs (question, chosen answer,
      rejected answer), nudging it towards solutions that are more likely to be correct.
      Because we start from an already-adapted model, the updates here need to be
      <em>much smaller and more careful</em> than during SFT.
    </p>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">LEARNING_RATE <code style="font-size:0.78rem;color:var(--text-muted)">dpo_lr</code></span>
          <span class="param-range">search: [1e-7, 1e-5] log-scale</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          DPO uses a learning rate orders of magnitude smaller than SFT, typically somewhere
          in the 1e-7 to 1e-5 range rather than 1e-4 to 1e-3. This is intentional: DPO is
          meant to make subtle preference-driven adjustments on top of an already capable model,
          not rewrite it from scratch.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Too Low (at or below 1e-8)</p>
            <p>At 1e-8 or below, the weight updates per step become so tiny that the model
            weights are effectively frozen; you are training for epochs and achieving almost
            nothing. The DPO model ends up indistinguishable from the SFT checkpoint it
            started from.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too High (above ~1e-5)</p>
            <p>The preference signal is applied too forcefully. The model can "forget" the
            step-by-step reasoning structure that SFT painstakingly instilled, and often
            collapses to a single response style regardless of the input.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [1e-7, 1e-5] spans three orders of magnitude specifically to explore
          the boundary between "barely moving" and "moving enough to matter". Because any
          individual step is so small at the lower end, the model needs more passes to accumulate
          a meaningful signal, which is why the DPO epoch range extends to 10 rather than 5.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">NUM_EPOCHS <code style="font-size:0.78rem;color:var(--text-muted)">dpo_epochs</code></span>
          <span class="param-range">search: [1, 10] integer</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          The DPO epoch range is intentionally wider than SFT's [1, 5] to compensate for
          the much lower learning rate. When each individual update is tiny (e.g. at lr=1e-7),
          the model needs many more passes through the preference data before the
          signal accumulates into a meaningful shift in behaviour.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Too Few (1 Epoch)</p>
            <p>With a low learning rate, a single epoch barely moves the policy. The DPO model
            behaves almost identically to the SFT model, offering no improvement from
            preference learning.</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too Many (beyond ~10 Epochs)</p>
            <p>Extended DPO training can over-optimise for the specific preference pairs in
            the dataset, causing reward hacking: the model learns to "look like" a correct
            answer superficially without actually getting the arithmetic right.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [1, 10] is set wide to cover both ends of the LR spectrum. At a
          higher LR (1e-5), a single epoch may already be enough; at a lower LR (1e-7), you
          need closer to 10 epochs for meaningful change. Keeping the upper bound at 10 also
          kept total DPO training time within our Colab T4 (16 GB) session budget.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">BETA <code style="font-size:0.78rem;color:var(--text-muted)">dpo_beta</code></span>
          <span class="param-range">search: [0.05, 0.4]</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Beta (&beta;) is the KL-regularisation coefficient in the DPO objective. It controls
          how strongly the training penalises the policy model for drifting too far from
          the reference model (the SFT checkpoint). A higher &beta; keeps the new policy close
          to the reference; a lower &beta; allows larger deviations in pursuit of the preference signal.
        </p>
        <div class="extremes">
          <div class="extreme-box extreme-low">
            <p class="extreme-label">Too Low (&beta; close to 0)</p>
            <p>The KL penalty effectively vanishes. The model is free to stray arbitrarily far from
            the SFT checkpoint chasing the preference signal, often collapsing to degenerate
            outputs or mode-dropping (generating only a narrow style of answer).</p>
          </div>
          <div class="extreme-box extreme-high">
            <p class="extreme-label">Too High (&beta; close to 1+)</p>
            <p>The KL penalty dominates. The model is so strongly anchored to the reference
            that it can barely incorporate the preference signal at all; DPO training
            becomes a no-op.</p>
          </div>
        </div>
        <p class="range-note">
          Range rationale: [0.05, 0.4] is what we considered a practical range where the KL
          constraint is meaningful but not overwhelming. Values around 0.1&#x2013;0.2 appear
          frequently in DPO literature for small-scale experiments, which informed our choice
          of upper bound.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">BATCH_SIZE <code style="font-size:0.78rem;color:var(--text-muted)">dpo_batch_size</code></span>
          <span class="param-range">search: {{4, 8}}</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          DPO requires both the live policy model <em>and</em> the frozen reference (SFT)
          model to be in memory simultaneously during training, roughly doubling the GPU
          footprint compared to SFT. This is why the batch size options here are smaller
          than in SFT; 16 would exceed the strict 16 GB VRAM limit of the Colab T4 under 
          the dual-model load.
        </p>
        <p class="range-note">
          Range rationale: {{4, 8}} are the options we found fit comfortably within the Colab 
          T4's 16 GB memory budget given the dual-model overhead of DPO and the 512-token sequence length.
        </p>
      </div>
    </details>

    <details class="hp-card">
      <summary>
        <div class="summary-left">
          <span class="param-name">WEIGHT_DECAY <code style="font-size:0.78rem;color:var(--text-muted)">dpo_weight_decay</code></span>
          <span class="param-range">search: [0.0, 0.2]</span>
        </div>
        <span class="chevron">&#9660;</span>
      </summary>
      <div class="hp-body">
        <p>
          Same L2 regularisation mechanism as in SFT. During DPO, with such a small learning
          rate, weight decay plays a more prominent relative role; even a modest value of 0.05
          can meaningfully constrain the magnitude of the preference-driven updates.
        </p>
        <p class="range-note">
          Range rationale: [0.0, 0.2] mirrors the SFT range. 0.0 is a perfectly reasonable
          default when the learning rate alone provides sufficient implicit regularisation,
          and we saw little benefit from going beyond 0.2.
        </p>
      </div>
    </details>
  </section>


  <footer>
    <span>DS 207 &middot; Introduction to NLP &middot; Jan 2026 Semester &middot; IISc Bengaluru &middot; <a href="https://optuna.org" target="_blank">Optuna</a></span>
  </footer>
</div>
</body>
</html>
"""

# ── 5. Save ───────────────────────────────────────────────────────────────────
with open("dashboard.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("Saved -> dashboard.html")