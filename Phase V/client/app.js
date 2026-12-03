// NBA Home-Win Predictor: plain JavaScript client for the /api/v1 model service.
'use strict';

const API = '/api/v1';
const view = document.getElementById('view');

// ---- helpers -------------------------------------------------------------------

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
  { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

async function api(path, options = {}) {
  const res = await fetch(API + path, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  let body = null;
  try { body = await res.json(); } catch { /* empty body */ }
  if (!res.ok) {
    const detail = body && body.detail ? (typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)) : res.statusText;
    throw new Error(detail);
  }
  return body;
}

const pct = (p) => `${Math.round(p * 100)}%`;
const isoDay = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
const addDays = (s, n) => { const d = new Date(s + 'T12:00:00'); d.setDate(d.getDate() + n); return isoDay(d); };
const prettyDay = (s) => new Date(s + 'T12:00:00').toLocaleDateString(undefined, { weekday: 'long', month: 'long', day: 'numeric', year: 'numeric' });
const tipTime = (iso) => iso ? new Date(iso).toLocaleTimeString(undefined, { hour: 'numeric', minute: '2-digit' }) : '';
const teamName = (t) => [t.city, t.name].filter(Boolean).join(' ');
const sub = (t, side) => [teamName(t), side].filter(Boolean).join(' · ');

function ago(seconds) {
  if (seconds == null) return 'never';
  if (seconds < 90) return 'just now';
  if (seconds < 3600) return `${Math.round(seconds / 60)} min ago`;
  if (seconds < 86400) return `${Math.round(seconds / 3600)} h ago`;
  return `${Math.round(seconds / 86400)} days ago`;
}

function setFreshness(data) {
  const el = document.getElementById('freshness');
  if (!data) return;
  el.className = 'pill ' + (data.stale ? 'warn' : 'muted');
  el.textContent = data.stale ? `Data source unavailable · showing data from ${ago(data.age_seconds)}`
                              : `Data updated ${ago(data.age_seconds)}`;
  el.title = data.last_error || (data.source ? `Source: ${data.source}` : '');
}

function probBar(p, home, away, big = false) {
  return `
    <div class="bar ${big ? 'big' : ''}" role="img" aria-label="${esc(home)} ${pct(p)}, ${esc(away)} ${pct(1 - p)}">
      <div class="h" style="width:${(p * 100).toFixed(1)}%"></div>
      <div class="a" style="width:${((1 - p) * 100).toFixed(1)}%"></div>
    </div>
    <div class="barlabels"><span class="h">${esc(home)} ${pct(p)}</span><span class="a">${pct(1 - p)} ${esc(away)}</span></div>`;
}

const confChip = (c) => `<span class="chip ${esc(c.split(' ')[0])}">${esc(c)}</span>`;

function statusLine(g) {
  if (g.status === 'final') return '<span class="muted small">Final</span>';
  if (g.status === 'live') return '<span class="chip live">Live</span>';
  return `<span class="muted small">${esc(tipTime(g.tipoff))}</span>`;
}

function setActiveNav(name) {
  document.querySelectorAll('[data-nav]').forEach((a) => a.classList.toggle('active', a.dataset.nav === name));
}

// ---- games list -------------------------------------------------------------------

async function renderGames(day) {
  setActiveNav('games');
  view.innerHTML = '<div class="spinner">Loading games…</div>';
  let body;
  try {
    body = await api('/games' + (day ? `?date=${day}` : ''));
  } catch (e) {
    view.innerHTML = `<div class="notice err">Could not load games: ${esc(e.message)}</div>`;
    return;
  }
  setFreshness(body.data);
  const d = body.date;
  const cards = body.games.map((g) => {
    const p = g.prediction;
    const h = g.home, a = g.away;
    const scoreH = g.score ? `<span class="score ${g.winner === h.abbr ? 'winner' : ''}">${g.score.home}</span>` : '';
    const scoreA = g.score ? `<span class="score ${g.winner === a.abbr ? 'winner' : ''}">${g.score.away}</span>` : '';
    let verdict = '';
    if (g.prediction_correct === true) verdict = '<span class="chip right">Prediction right</span>';
    if (g.prediction_correct === false) verdict = '<span class="chip wrong">Prediction wrong</span>';
    return `
      <a class="card game" href="#/game/${esc(g.game_id)}">
        <div class="row spread">${statusLine(g)}${g.is_playoffs ? '<span class="chip">Playoffs</span>' : ''}</div>
        <div class="teams">
          <div class="team">${esc(a.abbr)} <span class="sub">${esc(sub(a, 'away'))}</span></div>${scoreA}
          <div class="team">${esc(h.abbr)} <span class="sub">${esc(sub(h, 'home'))}</span></div>${scoreH}
        </div>
        ${p ? probBar(p.home_win_probability, h.abbr, a.abbr) : '<div class="muted small">No prediction available</div>'}
        <div class="row spread" style="margin-top:.6rem">
          <span class="small">${p ? `Pick: <strong>${esc(p.predicted_winner)}</strong>` : ''}</span>
          <span class="row">${verdict}${p ? confChip(p.confidence) : ''}</span>
        </div>
      </a>`;
  }).join('');

  view.innerHTML = `
    <div class="stack">
      <div class="row spread">
        <h1>${esc(prettyDay(d))}</h1>
        <div class="row">
          <a class="btn" href="#/date/${addDays(d, -1)}" aria-label="Previous day">←</a>
          <input type="date" id="pick" value="${d}" aria-label="Pick a date">
          <a class="btn" href="#/date/${addDays(d, 1)}" aria-label="Next day">→</a>
          <a class="btn" href="#/">Today</a>
        </div>
      </div>
      <p class="muted small">Pick a game to see why the model favours one team, or to report who won.</p>
      ${body.games.length ? `<div class="grid">${cards}</div>` : '<div class="card empty">No games on this date.</div>'}
    </div>`;
  document.getElementById('pick').addEventListener('change', (e) => { location.hash = `#/date/${e.target.value}`; });
}

// ---- game detail ---------------------------------------------------------------------

function reasonRow(r, homeAbbr) {
  const side = r.favours === homeAbbr ? 'fav-home' : 'fav-away';
  const sign = r.effect_pp >= 0 ? '+' : '';
  return `
    <div class="reason">
      <div>${esc(r.text)}</div>
      <div class="eff ${side}" title="Change in ${esc(homeAbbr)}'s win probability from this factor">
        favours ${esc(r.favours)} · ${sign}${r.effect_pp.toFixed(1)} pts
      </div>
    </div>`;
}

function teamTable(g) {
  const s = g.team_state || {};
  if (!s.home || !s.away) return '';
  const rows = [
    ['Record this season', (t) => `${t.season_wins}-${t.season_losses}`],
    ['Elo rating', (t) => t.elo.toFixed(0)],
    ['Streak', (t) => t.streak > 0 ? `W${t.streak}` : t.streak < 0 ? `L${-t.streak}` : '–'],
    ['Wins in last 10', (t) => t.last10_wins ?? '–'],
    ['Point margin (season)', (t) => (t.season_avg_margin >= 0 ? '+' : '') + t.season_avg_margin.toFixed(1)],
    ['Last game', (t) => t.last_game_date || '–'],
  ];
  return `
    <div class="card">
      <h2>Teams now</h2>
      <p class="muted small">State after each team's latest completed game.</p>
      <table>
        <thead><tr><th></th><th class="num">${esc(g.away.abbr)}</th><th class="num">${esc(g.home.abbr)}</th></tr></thead>
        <tbody>${rows.map(([label, f]) => `<tr><td>${label}</td><td class="num">${esc(f(s.away))}</td><td class="num">${esc(f(s.home))}</td></tr>`).join('')}</tbody>
      </table>
    </div>`;
}

function feedbackBox(g) {
  const reported = g.reported_result
    ? `<p class="small">A user reported <strong>${esc(g.reported_result.winner)}</strong> won. That first report is this game's training label.</p>` : '';
  if (!g.can_report_result) {
    return `<div class="card feedback"><h2>Who actually won?</h2>
      <p class="muted">You can report the result once the game has tipped off.</p></div>`;
  }
  return `
    <div class="card feedback" id="feedback">
      <h2>Who actually won?</h2>
      <p class="muted small">Your answer is stored as a new labelled example. The model learns from it at the next retraining.</p>
      ${reported}
      <div class="choices">
        <button data-winner="away">${esc(g.away.abbr)} won</button>
        <button data-winner="home">${esc(g.home.abbr)} won</button>
      </div>
      <div id="fb-msg" style="margin-top:.7rem"></div>
    </div>`;
}

async function renderGame(id) {
  setActiveNav('games');
  view.innerHTML = '<div class="spinner">Loading prediction…</div>';
  let g;
  try {
    g = await api(`/games/${encodeURIComponent(id)}/prediction`);
  } catch (e) {
    view.innerHTML = `<div class="notice err">Could not load this game: ${esc(e.message)}</div>`;
    return;
  }
  setFreshness(g.data);
  const p = g.prediction;
  const h = g.home, a = g.away;
  const result = g.score
    ? `<p><strong>Final:</strong> ${esc(a.abbr)} ${g.score.away} – ${g.score.home} ${esc(h.abbr)}
        ${g.prediction_correct === true ? '<span class="chip right">Prediction right</span>' : ''}
        ${g.prediction_correct === false ? '<span class="chip wrong">Prediction wrong</span>' : ''}</p>` : '';
  const reasons = p ? p.reasons : [];
  view.innerHTML = `
    <div class="stack">
      <a href="#/date/${esc(g.date)}" class="small">← ${esc(prettyDay(g.date))}</a>
      <div class="card">
        <div class="row spread small muted">
          <span>${esc(g.season)} ${g.is_playoffs ? 'playoffs' : 'regular season'} · ${esc(prettyDay(g.date))} ${esc(tipTime(g.tipoff))}</span>
          ${statusLine(g)}
        </div>
        <div class="matchup" style="margin:1rem 0">
          <div><div class="big fav-away">${esc(a.abbr)}</div><div class="muted">${esc(teamName(a))}${teamName(a) ? '<br>' : ''}away</div></div>
          <div class="vs">at</div>
          <div><div class="big fav-home">${esc(h.abbr)}</div><div class="muted">${esc(teamName(h))}${teamName(h) ? '<br>' : ''}home</div></div>
        </div>
        ${p ? `${probBar(p.home_win_probability, h.abbr, a.abbr, true)}
        <div class="row spread" style="margin-top:.8rem">
          <span>Predicted winner: <strong>${esc(p.predicted_winner)}</strong> (${pct(Math.max(p.home_win_probability, 1 - p.home_win_probability))})</span>
          ${confChip(p.confidence)}
        </div>` : '<p class="muted">No prediction available for this game.</p>'}
        ${result}
      </div>
      ${p ? `
      <div class="card">
        <h2>Why?</h2>
        <p class="muted small">How each factor moves ${esc(h.abbr)}'s win probability compared with an average matchup
          (an average home team wins ${pct(p.baseline)}). Largest effects first.</p>
        <div>${reasons.slice(0, 3).map((r) => reasonRow(r, h.abbr)).join('')}</div>
        ${reasons.length > 3 ? `<details style="margin-top:.4rem"><summary class="small">All ${reasons.length} factors</summary>
          ${reasons.slice(3).map((r) => reasonRow(r, h.abbr)).join('')}</details>` : ''}
        <p class="muted small" style="margin-top:.6rem">Model version ${p.model_version}. Prediction made ${esc(new Date(p.created_at).toLocaleString())}.</p>
      </div>` : ''}
      ${teamTable(g)}
      ${feedbackBox(g)}
    </div>`;

  document.querySelectorAll('#feedback [data-winner]').forEach((btn) => btn.addEventListener('click', async () => {
    const msg = document.getElementById('fb-msg');
    document.querySelectorAll('#feedback [data-winner]').forEach((b) => { b.disabled = true; });
    try {
      const r = await api(`/games/${encodeURIComponent(id)}/result`, { method: 'POST', body: JSON.stringify({ winner: btn.dataset.winner }) });
      let extra = '';
      if (r.agrees_with_official === false) extra = ' Note: it differs from the official result.';
      msg.innerHTML = `<div class="notice">${esc(r.message + extra)} Labels waiting for the next retraining: ${r.feedback.labels_since_last_training}.</div>`;
    } catch (e) {
      msg.innerHTML = `<div class="notice err">${esc(e.message)}</div>`;
      document.querySelectorAll('#feedback [data-winner]').forEach((b) => { b.disabled = false; });
    }
  }));
}

// ---- how it works ---------------------------------------------------------------------

const FEATURE_NAMES = {
  elo_diff: 'Elo difference (home − away)',
  elo_home: 'Home team Elo',
  elo_away: 'Away team Elo',
  diff_ewm5_win: 'Recent win rate difference',
  diff_last10_wins: 'Wins in last 10 difference',
  diff_streak: 'Streak difference',
  diff_ewm5_margin: 'Recent point margin difference',
  diff_season_avg_margin: 'Season point margin difference',
  diff_venue_win_pct: 'Home record vs road record',
  diff_rest_days: 'Rest days difference',
  home_back_to_back: 'Home team on back-to-back',
  away_back_to_back: 'Away team on back-to-back',
  diff_games_last7: 'Games in last 7 days difference',
  is_playoffs: 'Playoff game',
};

const fmt = (x, d = 3) => (x == null ? '–' : Number(x).toFixed(d));

async function renderHow() {
  setActiveNav('how');
  view.innerHTML = '<div class="spinner">Loading model card…</div>';
  let m;
  try { m = await api('/model'); } catch (e) {
    view.innerHTML = `<div class="notice err">${esc(e.message)}</div>`; return;
  }
  const act = m.active;
  const coefs = act.coefficients;
  const maxAbs = Math.max(...m.features.map((f) => Math.abs(coefs[f])), 0.01);
  const bars = m.features.map((f) => {
    const w = coefs[f];
    const width = (Math.abs(w) / maxAbs) * 50;
    return `<div class="coef"><span>${esc(FEATURE_NAMES[f] || f)}<br><code class="muted">${esc(f)}</code></span>
      <div class="track"><div class="fill ${w >= 0 ? 'pos' : 'neg'}" style="width:${width}%"></div></div>
      <span class="num small" style="text-align:right">${w === 0 ? 'dropped' : (w > 0 ? '+' : '') + w.toFixed(3)}</span></div>`;
  }).join('');
  const sc = act.metrics.season_check;
  const cur = m.current_season;
  const r = m.retraining;
  const days = (s) => (s == null ? '–' : s >= 86400 ? `${(s / 86400).toFixed(0)} days` : s >= 3600 ? `${(s / 3600).toFixed(1)} hours` : `${Math.round(s / 60)} min`);
  view.innerHTML = `
    <div class="stack">
      <h1>How it works</h1>
      <div class="card stack">
        <p>For every NBA game the server estimates the probability that the <strong>home team wins</strong>, using only what is known before tip-off.
          It reads the schedule and final scores from NBA.com (or the balldontlie backup) and keeps 14 numbers per game up to date:
          <strong>Elo ratings</strong> (team strength, updated after every game by result and margin), <strong>recent form</strong>
          (weighted win rate and point margin over about the last five games, wins in the last ten, current streak),
          <strong>season form</strong> (point margin, home record against road record) and <strong>schedule</strong> (rest days,
          back-to-backs, games in the last week).</p>
        <p>A <strong>logistic regression</strong> combines them. Each feature is standardised, multiplied by a learned weight and
          added up, and the sum becomes a probability. The L1 penalty sets unhelpful weights to zero. Training games from
          earlier seasons count for less (each season back × ${m.decay}), because the league changes over time. Because
          the model is a weighted sum, every prediction can be broken into the push from each factor: those are the reasons on each game page.</p>
        <p><strong>Confidence labels:</strong> ${Object.entries(m.confidence_bands).map(([k, v]) => `${esc(k)} (${esc(v)})`).join(', ')}, by the favourite's probability.</p>
      </div>

      <div class="card">
        <h2>Learned weights (model v${act.version})</h2>
        <p class="muted small">Per standard deviation of each feature. Blue pushes toward the home team, orange toward the away team.
          Several form features overlap with Elo, so their individual signs are less meaningful than Elo's. Baseline: an average home team wins
          ${pct(1 / (1 + Math.exp(-coefs.intercept)))}.</p>
        ${bars}
      </div>

      <div class="grid">
        <div class="card">
          <h2>How accurate is it?</h2>
          <table>
            <tr><td>Cross-validated AUC</td><td class="num">${fmt(act.metrics.cv_auc)}</td></tr>
            ${sc ? `<tr><td colspan="2" class="muted small">Trained on seasons before ${esc(sc.season)}, tested on ${esc(sc.season)} (${sc.n} games):</td></tr>
            <tr><td>Accuracy</td><td class="num">${pct(sc.accuracy)}</td></tr>
            <tr><td>AUC</td><td class="num">${fmt(sc.roc_auc)}</td></tr>
            <tr><td>Log loss</td><td class="num">${fmt(sc.log_loss)}</td></tr>
            <tr><td>Elo alone (accuracy)</td><td class="num">${pct(sc.elo_only_accuracy)}</td></tr>` : ''}
            ${cur ? `<tr><td colspan="2" class="muted small">Games since this model was trained (after ${esc(cur.since)}, ${cur.n} games, not seen in training):</td></tr>
            <tr><td>Accuracy</td><td class="num">${pct(cur.accuracy)}</td></tr>
            <tr><td>Log loss</td><td class="num">${fmt(cur.log_loss)}</td></tr>
            <tr><td>Elo alone (accuracy)</td><td class="num">${pct(cur.elo_only_accuracy)}</td></tr>` : ''}
          </table>
          <p class="muted small">Games are hard to call: even the best public models get about two in three right.</p>
        </div>
        <div class="card">
          <h2>Learning from you</h2>
          <table>
            <tr><td>Results reported by users</td><td class="num">${m.feedback.reports}</td></tr>
            <tr><td>Labels used for training (first report per game)</td><td class="num">${m.feedback.labels}</td></tr>
            <tr><td>New labels since the last training</td><td class="num">${m.feedback.labels_since_last_training}</td></tr>
            <tr><td>Retraining interval</td><td class="num">${days(r.interval_seconds)}</td></tr>
            <tr><td>Last retraining run</td><td class="num">${r.last_run_at ? esc(new Date(r.last_run_at).toLocaleString()) : '–'}</td></tr>
            <tr><td>Next run due in</td><td class="num">${days(r.next_due_in_seconds)}</td></tr>
          </table>
          <p class="muted small">On each run a new model is fitted on all labelled games, with reported results included. It replaces the current
            model only if its log loss on the newest games is no worse (within ${r.promotion_tolerance}).</p>
        </div>
      </div>
      ${historyTable(m.history)}
    </div>`;
}

function historyTable(history) {
  return `
    <div class="card">
      <h2>Model history</h2>
      <table>
        <thead><tr><th>Version</th><th>Trained</th><th>Trigger</th><th>Status</th><th class="num">Games</th><th class="num">User labels</th>
          <th class="num">Holdout log loss (new / old)</th></tr></thead>
        <tbody>${history.map((h) => {
          const pr = h.promotion;
          return `<tr><td>v${h.version}</td><td>${esc(new Date(h.trained_at).toLocaleString())}</td><td>${esc(h.trigger)}</td>
            <td>${esc(h.status)}</td><td class="num">${h.n_train?.toLocaleString() ?? '–'}</td><td class="num">${h.n_feedback ?? 0}</td>
            <td class="num">${pr ? `${fmt(pr.challenger.log_loss, 4)} / ${fmt(pr.champion.log_loss, 4)}` : '–'}</td></tr>`;
        }).join('')}</tbody>
      </table>
    </div>`;
}

// ---- admin --------------------------------------------------------------------------------

async function renderAdmin() {
  setActiveNav('admin');
  const saved = sessionStorage.getItem('adminToken') || '';
  view.innerHTML = `
    <div class="stack">
      <h1>Admin</h1>
      <div class="card stack">
        <p>Retraining runs automatically on a fixed interval. <strong>Retrain now</strong> runs the same job immediately: it refreshes the data,
          fits a new model on all labelled games (user reports included), runs the promotion check and activates the new model only if it passes.</p>
        <div class="row">
          <input type="password" id="token" placeholder="Admin token" value="${esc(saved)}" autocomplete="off" aria-label="Admin token">
          <button class="primary" id="retrain">Retrain now</button>
        </div>
        <div id="result"></div>
      </div>
      <div id="history"></div>
    </div>`;
  const loadHistory = async () => {
    try { document.getElementById('history').innerHTML = historyTable((await api('/model')).history); } catch { /* ignore */ }
  };
  loadHistory();
  document.getElementById('retrain').addEventListener('click', async (e) => {
    const token = document.getElementById('token').value.trim();
    sessionStorage.setItem('adminToken', token);
    const out = document.getElementById('result');
    e.target.disabled = true;
    out.innerHTML = '<div class="spinner">Retraining… (refresh, cross-validation, promotion check)</div>';
    try {
      const r = await api('/admin/retrain', { method: 'POST', headers: { 'X-Admin-Token': token } });
      const pr = r.promotion;
      out.innerHTML = pr ? `
        <div class="notice ${r.promoted ? '' : 'err'}">
          ${r.promoted ? `New model v${r.version} promoted and active.` : `Candidate v${r.version} rejected; v${r.active_version} stays active.`}
        </div>
        <table style="margin-top:.6rem">
          <tr><td>Holdout games (${esc(pr.holdout_from)} to ${esc(pr.holdout_to)})</td><td class="num">${pr.holdout_games}</td></tr>
          <tr><td>…of which labelled by users</td><td class="num">${pr.holdout_feedback_labels}</td></tr>
          <tr><td>Log loss: new model</td><td class="num">${fmt(pr.challenger.log_loss, 4)}</td></tr>
          <tr><td>Log loss: current model v${pr.champion_version}</td><td class="num">${fmt(pr.champion.log_loss, 4)}</td></tr>
          <tr><td>Accuracy: new / current</td><td class="num">${pct(pr.challenger.accuracy)} / ${pct(pr.champion.accuracy)}</td></tr>
          <tr><td>Chosen C</td><td class="num">${r.C}</td></tr>
        </table>
        ${pr.holdout_overlaps_active_training ? '<p class="muted small">Few new games since the last training, so the check used the most recent 200 games, which the current model has already seen. This makes the check harder for the new model to pass.</p>' : ''}`
        : `<div class="notice">Model v${r.version} trained (${esc(r.reason || '')}).</div>`;
      loadHistory();
    } catch (err) {
      out.innerHTML = `<div class="notice err">${esc(err.message)}</div>`;
    } finally {
      e.target.disabled = false;
    }
  });
}

// ---- router -------------------------------------------------------------------------------------

function route() {
  const hash = location.hash.replace(/^#/, '') || '/';
  const parts = hash.split('/').filter(Boolean);
  if (parts[0] === 'game' && parts[1]) return renderGame(parts[1]);
  if (parts[0] === 'date' && parts[1]) return renderGames(parts[1]);
  if (parts[0] === 'how') return renderHow();
  if (parts[0] === 'admin') return renderAdmin();
  return renderGames(null);
}

window.addEventListener('hashchange', () => { window.scrollTo(0, 0); route(); });
route();
