# AGENTS.md — Hydra (Opus-Deipseek)

Single-file (`bot.py`) multi-model Discord bot. EVA/MAGI-themed heuristic router over
**Codex (Balthasar) · DeepSeek (Melchior) · Gemini (Caspar)** plus open-weight heads
**Qwen (Rei) · GLM (Asuka)** on Fireworks and **Mistral (Mari)** on its own EU API. Two-tier memory,
prompt caching, bookclub mode, Mandarin (`!speak`) + French (`!french`) TTS,
research panel (`!research`), simulator mode (`!dummy` — base-model transcript completion),
and cost + carbon tracking.

This file is the working status + remaining-work tracker for the "Hydra Restructure"
spec. The full spec lives outside the repo (Sarah's Codex.ai artifact); this file is
self-contained — you don't need it to pick up the remaining work below.

## Opus 5.5 migration — 2026-10-05

- Claude uses `claude-opus-5-5`, $4/M input, $20/M output, $0.20/M cache reads.
  Five-minute cache writes cost $5/M; one-hour writes cost $8/M.
- `!summarize` uses adaptive-low and a 4096-token budget, selects text blocks,
  and refuses to store empty, refused or truncated output. Other Claude effort
  choices are retained; signed tool continuations keep their original context.
- `ModelProvider.total_token_cost` persists token dollars rather than repricing
  lifetime counters after a model upgrade. Old Claude saves retain their former
  $5/$25/$0.50 estimate. Cache-write surcharges are included for new calls.
- Qwen pricing correction (2026-12-02): Hydra's US-only Virginia workspace bills
  $0.15/M uncached input, $0.016/M implicit cache hits and $0.47/M output. The
  earlier $0.014/M cache estimate was the Global workspace rate.
- The sibling ISAIC and companion checkouts receive the corresponding migration.
  The older `E:\Documents\Stuff\isaic-slack-bot` checkout was removed at the user's
  request after verifying it was clean and its HEAD was in the retained checkout.
- FireRouter is a standalone, dry-run-first pilot in `scratchpad/eval_firerouter.py`;
  see `docs/firerouter-evaluation.md`. Production routing, personas and provider
  identities are unchanged. No live FireRouter evaluation has run.
- Offline migration regressions: `scratchpad/test_opus55.py`. The runner has
  separate no-network checks in `scratchpad/test_eval_firerouter.py`.
- Validation: migration/provider/panel/participation checks pass in Hydra and
  ISAIC; companion's full 67-test suite passes. Three synthetic live Opus 5.5
  checks passed (low, high, summary; $0.002104 total token cost). Windows startup
  validation below also confirmed Discord login; Slack remains offline-validated.

## Windows autostart — 2026-10-05

- Task `HydraOpusDeipseekAutostart` runs one minute after the user's Windows login,
  matching Ressapanda. It uses the interactive user's normal privileges, with no
  stored password, and permits battery operation.
- `tools/launch_bot.ps1` is the background launch entry point: correct `.venv` and
  working directory, hidden window, UTF-8/unbuffered logs under ignored `logs/`,
  a launcher mutex and a running-process check to avoid duplicate Discord clients.
- `tools/install_startup.ps1` installs/updates this checkout's task. The task is a
  logon launcher, not a crash-restarting service. `-CheckOnly` on the launcher
  validates prerequisites without starting the bot.
- Verified: task exit code 0, Discord login with Opus 5.5, and a second invocation
  kept the original Python parent/child pair without creating another log.

## Run / verify
- `python bot.py` — needs `.env` (`DISCORD_TOKEN` + ≥1 model key) and `config.json`
  (`allowed_channels`, `default_model`).
- Syntax gate (no deps): `python -c "import ast; ast.parse(open('bot.py',encoding='utf-8').read())"`
- Import/logic test: `python -c "import bot"` works (deps installed). On Windows console
  prefix `PYTHONIOENCODING=utf-8` when printing bot output (emoji/CJK/IPA).

## Editing rules (load-bearing — read before touching bot.py)
- **Graceful degradation:** a missing API key disables ONLY that provider. The gating key follows
  the *active backend* (`provider.api_key_env`): by default `FIREWORKS_API_KEY` gates Qwen+GLM
  together and **Mistral has its own `MISTRAL_API_KEY`** (`api.mistral.ai`) — its flagship (Large 3)
  is on-demand-only on Fireworks, not serverless. `self_hosted`/`vertex` backends have no key and aren't
  key-gated (operator owns the local server / GCP ADC). Absent keys disable exactly those providers.
- **Config-driven registry (Phase 0).** `ProviderRegistry.from_config()` (built once in `__init__`
  from `config.json`'s optional `providers` block) wires every provider's client + backend. The 6
  `ModelProvider(...)` constants are the code-side default spec (pricing/energy/quirks +
  `sdk_type`/`api_key_env`/`base_url`/`backend`/`backends`); config supplies operator overrides
  (`enabled`/`backend`/`model`/`routing_tags`) + the `platform` toggle. **No `providers` block ⇒
  byte-for-byte the old behavior.** `routing_tags` is present but INERT (routing stays in
  `_estimate_confidence`).
- **`provider.name` is the canonical routing key.** `_select_model`, `_estimate_confidence`,
  `panel_members`, cost, and persistence all branch on it. NEVER rename it. (`provider.id` — the
  lowercase config key — is separate; it keys `config.json` + `self.clients`.) Display names and
  command aliases are a separate theme layer on top (see naming below).
- **Dispatch** routes on `provider.sdk_type` (`anthropic` | `openai_compatible` | `gemini`), set by
  the registry. Codex → anthropic SDK; Gemini bookclub → native `cachedContents` (or Vertex
  `CachedContent` when `backend="vertex"`); everything else → the OpenAI-compatible shim
  (`_generate_openai_compatible_response`) via `self.clients[provider.id]`. Per-provider wiring lives
  in the registry, not `__init__`.
- **Prompt-cache discipline — the system prompt must stay byte-identical across turns.** Every head
  but Claude does AUTOMATIC prefix caching, and a prefix cache matches the LONGEST COMMON PREFIX, so
  anything that churns turn-to-turn must sit DOWNSTREAM of everything stable — a change near the front
  invalidates the cache for itself *and every token after it*, conversation history included.
  `_generate_response` therefore splits the prompt: `stable_system` (persona/server context/plurality)
  stays the cached prefix, and `volatile_context` (thread index — ages tick every MINUTE; memory —
  changes on every `[note:]`; the sparse-memory nudge — flips at the `<3` boundary) is appended to the
  newest user turn by `_append_volatile_context`. **Do NOT move those blocks back into the system
  message** (that was the bug fixed 2026-11-07). Claude is the exception — it caches ONLY what carries
  an explicit `cache_control`, so `_generate_claude_response(cache_system=True)` marks the stable
  prefix; the panel/judge pass `cache_system=False` because a one-shot prompt pays the cache-WRITE
  premium ($5/M) and is never read back. Guarded by `scratchpad/test_prompt_cache_order.py`.
- **Routing attribution rides a ContextVar, not a parameter.** `_SELECTION_MODE` (just after
  `GRID_GCO2_PER_KWH`) carries who chose the model for the turn being billed; `record_usage` reads
  it. It defaults to `"system"`, so a NEW utility call path needs no change — but a new **chat**
  path MUST `_SELECTION_MODE.set(...)`, or its turns bill as machinery. Anything reached from
  inside a chat turn that is not itself a model choice must `set` **and `reset`** (see
  `_panel_complete`), because a bare `set` leaks for the remainder of that Task. Guarded by
  `scratchpad/test_selection_attribution.py`.
- **Images are legal ONLY in user turns.** Anthropic, DeepSeek and the OpenAI content-part schema
  all reject an image outside a user message, and ONE such block 400s every subsequent turn in that
  channel until it scrolls out of history. `fetch_thread_history` roles by author and includes our
  own messages, so any image the BOT posts is a candidate — `_strip_assistant_images` (just before
  `_is_real_bot`) is the guard, and it must keep running at the end of history assembly. Do NOT
  rely on `_strip_images_from_messages`: that one only fires for `supports_vision=False` providers,
  which is exactly why enabling Deepseek vision exposed this. Guarded by
  `scratchpad/test_assistant_images.py`.
- **Model slugs drift** — verify in the live libraries. Fireworks (verified 2026-09-21):
  `glm-5p3`, `qwen3p8-max`, `deepseek-v4p1-flash` (under `accounts/fireworks/models/`); Qwen's
  default is now `qwen3.8-flash` on Alibaba US and DeepSeek's is `deepseek-flash` (see CLAUDE.md). Mistral on
  its own API uses `mistral-large-latest` (→ Mistral Large 3, released 2025-12, 675B/41B MoE,
  Apache-2.0; priced $0.50/$1.50 per Mtok as of 2026-06 — a ~4× drop from Large 2). ⚠️ Large 3 is
  on Fireworks only as **on-demand/dedicated** (`mistral-large-3-fp8`), NOT serverless — so the
  own-API route stays correct AND is now the cheap one, not just the green one.
- New-provider **pricing + energy constants are estimates** flagged `VERIFY` in comments —
  confirm against the Fireworks pricing page before trusting `!cost` $ figures.

## Naming theme — now a toggleable **theme layer** (`config.json` top-level `"theme"`)
Themes are a **display-only skin**: `Flavor`/`Theme`/`THEMES` (just after `SIM_PROVIDER`) map each
`provider.id` → themed display name + command aliases + a persona note. Read in
`ProviderRegistry.from_config` (mirrors the `platform` toggle), applied onto `provider.display_name`
and the `self.alias_to_flag` map built in `__init__`. **The canonical `provider.name`, the
`**[Codex]**` label, and `MODEL_LABEL_NAMES` never change** — a Judah/Gold-Head turn is still
labeled `[Codex]` on the wire. Canonical bare prefixes (`!Codex`/`!deepseek`/…) + `!think` work in
every theme; the theme only *adds* its flavor aliases. Three sets ship (default **`eva`** ⇒
byte-for-byte the old behavior):
- **`eva` — EVA/MAGI** (default). Trinity Balthasar/Melchior/Caspar; pilots Mistral=Mari (`!mari`),
  Qwen=Rei (`!rei`), GLM=Asuka (`!asuka`); sim=Dummy Plug (`!dummy`).
- **`isaic` — ISAIC** ("International System of AI Coopertition"), the twelve tribes: Judah=Codex
  (`!judah`), Joseph=Gemini (`!joseph`), Zebulun=DeepSeek (`!zebulun`), Naphtali=Mistral
  (`!naphtali`), Benjamin=Qwen (`!benjamin`), Gad=GLM (`!gad`), Levi=sim (`!levi`). **Now in code**
  (was docs-only); it's also the Slack bot's default skin (Phase 4).
- **`nightvale` — the five heads of Hiram McDaniels** (+ residents): Gold=Codex (`!gold`),
  Blue=Gemini (`!blue`), Green=DeepSeek (`!green`), Violet=Mistral (`!violet`/`!purple`), Gray=Qwen
  (`!gray`/`!grey`); plus Carlos=GLM (`!carlos`) and the Faceless Old Woman=sim (`!faceless`).

---

## Status — 2026-11-12
### 🔴→✅ High-effort Claude turns died before leaving the process (2026-11-12)
Full detail in CLAUDE.md. Found in the logs during a reboot; one lost turn on 2026-11-08 19:31:41
(the *"!claude did u die"* one).
- The SDK refuses a non-streaming request whose budget implies a >10-minute worst case
  (`3600 * max_tokens / 128_000 > 600`, so **above 21,333**) and raises **before sending**. The
  xhigh/max tier asks 64,000 — 3× the ceiling. Nothing was billed, so `!cost` showed no
  trace. Plain (8,192), `!think`/high (16,000), `!summarize` (4,096) and the gate (96) were always
  fine, which is why it stayed latent. Fires on the **auto-effort** heuristic too, not just
  `!think`.
- Fix: `_claude_message()` streams above `CLAUDE_NONSTREAM_MAX_TOKENS` and creates below;
  `get_final_message()` returns the same Message, so nothing downstream changed. Both call sites in
  `_generate_claude_response` (first request + tool-loop continuation) go through it.
- `scratchpad/test_claude_streaming.py` 22/22 in both repos — it pins the boundary against the
  **installed SDK**, not arithmetic. Mirrored to ISAIC, which had the identical bug.


### ✅ `!cost` split: per-provider detail is now `!costdetail` (2026-11-08)
Full detail in CLAUDE.md.
- **The italics in the pasted summary were wrong, and the running bot was already fixed** (paste
  9:44, restart 9:51:09 onto the 09:50:45 fix). `AMORTIZE_TRAINING`'s bare `_` opened an italic run
  that closed on the omission note's opening `_` two lines later, eating the underscore and
  orphaning the note's closing one.
- **The guard is now generic:** strip code spans and fences, assert `**` and `_` counts are both
  even, over every shape these commands emit. It immediately caught the same class of bug in the
  2,000-char backstop, which cut at a character position; it now drops whole **lines** and
  re-closes the fence.
- **`!costdetail`** (aliases `!breakdown` / `!detail`, optional single head) takes the per-provider
  rows out of `!cost`. `!cost` is the shape of the answer and must fit one message; detail is the
  precision half and grows with the fleet. `!cost` is now 1,283 chars at 8 heads and points at the
  new command, which is chunked — so all 8 rows render in full and nothing is omitted.
  `!costdetail rei` works via the router's alias map; a name prefix is the gate's only handle.
- `_cost_rows()` is shared by both commands so they cannot disagree; the two ranked lists are
  budgeted to 330 chars with a `+N more` tail.
- **US units for the car:** `CO2_G_PER_MILE_GAS_CAR` (400, the EPA's own per-mile figure) replaces
  the g/km conversion; feet below a mile; "gasoline". Energy and mass stay metric.
- `test_cost_summary_format.py` 65 → 85/85, `test_selection_attribution.py` → 35.
- **Ported to ISAIC in full** (Sarah's call): it had none of the stack. Extracted verbatim from
  `bot.py` so the copies cannot drift. Three adaptations — a lone `~` is Slack
  **strikethrough** so every tilde became `≈` (the underscore bug, different character);
  the 1,990 budget stays, to keep the fenced table in one chunk and one harness for both repos;
  and `cost_mode="plan"` had to come along because the summary references it. `**bold**` needs
  nothing — `md_to_mrkdwn` converts on send. Verified through the real converter: one chunk,
  fence intact, no leftover `**`. Three harnesses now shared via `BOT_MODULE=isaic.core`
  (cost format 90/90 there, attribution 35/35, prompt cache 32/32); ISAIC's 13 harnesses green.
  ⚠️ Offline-only — that checkout has no live `config.json`.
- ✅ **Live-confirmed 2026-11-08 18:31** on the real 8-head fleet: all three commands
  correct, rows aligned, no orphaned `_`, 20 miles of gasoline car, all eight Detail rows, gate
  reached by name prefix. `!cost` and `!costdetail` agree on Gemini ($15.59 = $3.81 tokens +
  $11.78 storage). That storage is **3.1× Gemini's token spend and 26% of the lifetime bill**,
  settled rather than accruing — the receipt for the inline default.
- ✅ **Attribution live-confirmed 20:12**: three plain turns (auto→Deepseek) + two
  `!claude` overrides moved the line `auto 35% · yours 65%` → `auto 53% · yours
  47%`, `63.8M unattributed` unchanged. The swing reproduces exactly from the measured
  per-request token sizes (`scratchpad/check_attrib.py`) — and it vindicates **tokens** as
  the unit: all $0.1813 of the spend delta is Claude's, the three Deepseek turns cost ~$0.0075
  and moved no other column. Requests would have read 60/40, dollars 1/99. ⚠️
  `machinery` still unexercised (needs a `!research` or an ambient turn). Also: a model reading
  the channel reports **fixed** bugs as current — Deepseek cited the old "31 km" and the
  collided rows, which are pre-fix messages still in its context window.

### ✅ First live 8-provider `!cost` — confirmed working, three defects fixed (2026-11-08)
Full detail in CLAUDE.md. The channel recovered and `!cost` live-confirmed both new features
(`Chosen by: auto 35% · yours 65%`, `Per $ ... Deepseek 5.3k g`). It also exposed three things no
fixture had, because the real fleet is **eight** providers — seven heads plus the Haiku
participation gate.
- **Table alignment:** the gate's 24-char `provider.name` overflowed a `{:<9}` field and welded a
  row number onto a share (`<1%8 Mistral`). Display-only `short()` truncation; the canonical
  `provider.name` is untouched and the full name stays in the prose rankings and Detail.
- **Discord ate an underscore:** `AMORTIZETRAINING=0`. A bare `_` is an italics delimiter and this
  one paired across lines. Now a code span; mirrored to ISAIC, where Slack mrkdwn is the same.
  Anything printing an identifier to Discord or Slack needs backticks.
- **Detail vanished wholesale** at 8 providers. It now fills to the budget and declares what it
  dropped (Detail is spend-ordered, so the useful rows are first). A first attempt reserved 60
  chars for a 78-char note and produced a 2,002-char message — rejected by the very guard meant to
  prevent it — so the trim now shrinks until it fits, with a hard cut as a last resort.
- Not a bug: no `machinery` bucket appeared, because the gate's tokens all predate the counter and
  it had not billed since the restart. `test_cost_summary_format.py` 49 → 65/65.

### 🔴→✅ LIVE OUTAGE: an image in an assistant turn 400'd every turn (2026-11-08)
Full detail in CLAUDE.md. Both heads began failing on every message in a channel, including a plain
greeting with no image: Deepseek *"Image in assistant message is not supported"*, Claude
*"messages.9.content: 'image' blocks are not permitted within assistant turns"*.
- **Cause:** `fetch_thread_history` attaches an image block for any image attachment and roles by
  AUTHOR, and our own messages are in history — so a bot message carrying an image (a LaTeX render)
  becomes an illegal assistant image and every later turn in that channel 400s until it scrolls
  out. `messages.9` was ours.
- **Why now:** `_strip_images_from_messages` was an *accidental* shield covering Deepseek while it
  was `supports_vision=False`; the 2026-11-07 vision flip removed it. Claude never had it, so this
  was live for Claude all along. Both heads failing at once = the poison is in shared history.
- **Fix:** new `_strip_assistant_images(messages)` rewrites image blocks in non-user turns to a
  placeholder, called at the end of history assembly, so no route in survives. The loop also skips
  the fetch for bot messages (`[Image posted: <file>]`), saving a download and tokens. The
  constraint is universal — Anthropic, DeepSeek and the OpenAI schema all allow images in user
  turns only — so the guard belongs in assembly, not in a dispatch path.
- `scratchpad/test_assistant_images.py` 21/21 in both repos, including an end-to-end run of the
  real `fetch_thread_history` reproducing the outage's shape. Nothing poisoned is persisted, so the
  channel recovers as soon as history is re-fetched.


### ✅ `!cost` gained a per-dollar ranking — the third ordering (2026-11-07)
Full detail in CLAUDE.md. **`💵 Per $ (lower better): Mistral 12 · Gemini 64 · Claude 77 ·
Kimi 108 · Qwen 660 · Deepseek 5.3k g`** — a dollar on DeepSeek makes ~69× the emissions of a
dollar on Claude, because that dollar buys ~29M tokens (89% cache hits) on a 550 g/kWh grid.
- **The dual of per-Mtok**: per-Mtok is the metric when the WORK is fixed, per-$ when the BUDGET
  is. Opposite rankings, neither wrong. Alone, per-$ would say "buy the priciest model" — rational
  only under a fixed budget — so it ships *beside* per-Mtok, never instead of it.
- **Realised, not rate-card** (`co2 / cost`), so cache hits and peak surcharges are in it: a warmer
  cache buys more tokens per dollar, hence more waste. **Cache storage is excluded** from the
  denominator (those dollars bought no tokens). `local`/`plan` rows are **omitted as undefined**,
  not shown as clean.
- Paid for in characters (shorter Per Mtok label, trimmed caveat, Detail "requests" → "req"):
  worst case **1,895/2,000**, Detail intact. `test_cost_summary_format.py` 36 → 49/49.

### ✅ `!cost` now says WHO chose the model (2026-11-07)
Full detail in CLAUDE.md. The rankings are *volume × intensity* and say nothing about whether
anyone MEANT to send that volume. New **`🎲 Chosen by`** line: `auto 65% · yours 24% ·
machinery 11% · 61.5M unattributed`.
- **Buckets by who decided:** `auto` = the heuristic's argmax (and the only-head-up case — nobody
  chose it); `override` = a human pinned it (bare prefix, `!prefer`, `config.default_model`);
  `system` = not a choice at all (panel, judge, recaps, `!summarize`, G2P, classifier).
- **A ContextVar, not a threaded parameter.** `record_usage` has 11 call sites across five dispatch
  paths and the tool loop calls it repeatedly within one request, so threading would touch them
  all; asyncio gives each Discord event its own Task (children get a context **copy**), so a
  `contextvars.ContextVar` read inside `record_usage` is exact under concurrency at zero churn.
  Default `"system"`. `_panel_complete` is now a `set`/`try`/`reset` wrapper around
  `_panel_complete_dispatch` — the reset is load-bearing, or a `!research` would re-label the rest
  of its own chat turn as machinery.
- **Tokens, not requests** (requests are bumped at the call sites, one request can bill several
  times). **Legacy saves report as `unattributed`**, never folded into `auto`; the line is omitted
  while nothing is attributed.
- 7-head worst case **1,929/2,000**, paid for by dropping the duplicate equivalent from the
  amortized-training line. `scratchpad/test_selection_attribution.py` 34/34; full suite green.
- ⚠️ Not ported here. Owes one live check: a plain turn + a `!claude` turn, then `!cost`.

### ✅ Carbon constants corrected + a volume-free per-token ranking (2026-11-07)
Full detail in CLAUDE.md. Sarah challenged the `!cost` headline and was right three ways.
- **Claude grid 250 → 400.** The old 250 leaned on "RECs + clean anchors" — **market**-based
  accounting, while the field means the grid the endpoint *physically* runs on. And the fleet moved
  the wrong way: **Anthropic leased ALL of Colossus 1** (Memphis, 300+ MW, 2026-05-06, to serve
  Claude Pro/Max — so *inference*), a site running mostly on **~35 on-site simple-cycle methane
  turbines** (~422 MW, 15 permitted) plus TVA at **~327 g/kWh**. 400 = US average = global fallback.
  ⚠️ If Memphis carries more serving load than the rest of the fleet, 400 is still LOW.
- **China stays 550, but the contrast was wrong.** National average is ~530 g/kWh (MEE/NBS 2023),
  ~526 (Ember 2025), ~589 (IEA 2025) — the renewables build-out is real. So the gap to a US
  endpoint is **~1.3×, not the ~2×** our old Claude figure implied.
- **Headline moves:** DeepSeek 83% → 76% of emissions, Claude 15% → 22%, same traffic.
- **New `⚖️ Per Mtok` line** (volume-free): cumulative CO₂e is *volume × intensity*, and volume is
  a routing artifact, not a property of a model. Computed as `est_wh_per_1k_tokens × grid` (Wh/1k is
  numerically kWh/Mtok). Live fleet: **Mistral 7 · Qwen 60 · Gemini 65 · Deepseek 110 · GLM 180 ·
  Kimi 200 · Claude 240 g/Mtok** — per token Claude is ~2.2× DeepSeek, inverting the table above.
  Amortized training agrees (8,000 vs 1,000 tCO₂e): counting the train makes Claude look *worse*.
  ⚠️ Those are the figures for the LIVE backends: Kimi reads 275 on the bare Moonshot
  constant (grid 550) but the live config pins `backend="fireworks"` (grid 400) → 200.
- **New 2,000-char guard.** The 7-head worst case is 1,908; an over-length Discord message is
  REJECTED, not truncated, so Detail now gives way above 1,990 — never the rankings or totals.
- `scratchpad/test_cost_summary_format.py` 23 → 36/36. ⚠️ Gemini's 130 is CFE-derived, i.e. partly
  market-based — the same critique as the old Claude number, left pending a location-based source.

### ✅ `!cost` rewritten: ranked by cost AND carbon, with everyday equivalents (2026-11-07)
Full detail in CLAUDE.md. The old layout listed providers in **registry order**, three lines each,
which buried the one surprising thing in the data: **cost and carbon rank differently.** On real
figures Claude is 59% of spend but 15% of emissions; DeepSeek is 3% of spend and **83% of
emissions** — cheap head, dirty grid, far more tokens.
- **Two rankings side by side** in a fenced block (Discord preserves the alignment), then the total,
  then the carbon line, then a per-provider **Detail** section. Insight first, precision after.
  Nothing from the old format was dropped — tokens, cache hit rates, Gemini cache storage, the
  `local` label, the prepaid-plan footer, peak surcharge and per-request tool spend all live in
  Detail, each pinned by the harness.
- **`_co2_equivalents()`** renders km in an average petrol car (renamed to miles/gasoline 2026-11-08, see above; then `CO2_G_PER_KM_PETROL_CAR` 250 g/km,
  from the EPA's ~400 g/mile — **tailpipe only**, so it understates driving, the conservative
  direction here) and hours of PC gaming on a coal grid (`GAMING_PC_WATTS` 400 W ×
  `COAL_GRID_GCO2_PER_KWH` 820, IPCC AR5 coal median). Two anchors deliberately — a longer list
  reads as precision the estimate doesn't have. All three are `.env`-overridable.
- Rankings use 2dp (`<$0.01` below that); Detail keeps 4dp. A sub-1% share renders `<1%` and a
  sub-gram mass `<1 g`, because `0%`/`0 g` read as *nothing* rather than *negligible*.
- Offline: `scratchpad/test_cost_summary_format.py` (23/23 — the rankings really do come out in
  different orders, equivalents degrade to minutes/metres, every old field survives, all seven heads
  render in **1,743 chars** against Discord's 2,000).

### ✅ web_search tool upgraded to the current variant (2026-11-07)
All three Claude `web_search` sites moved `web_search_20250305` → **`web_search_20260209`** (dynamic
filtering; supported on our `claude-opus-5-5`). Do NOT also declare a `code_execution` tool — dynamic
filtering runs code execution server-side already. ⚠️ **Tools render BEFORE `system`**, so the tool
definition is inside the `cache_system` breakpoint and gets cached with the prefix (grayson-bot
measured `web_search`'s definition at 2,794 tokens) — keep the tool list a byte-identical literal per
call or it invalidates the whole prefix.

### ✅ Kimi → K3.1 Pro, DeepSeek vision on, prepaid-plan cost mode (2026-11-07)
Full detail in CLAUDE.md.
- **Kimi `kimi-k3` → `kimi-k3.1-pro`**: $2.00/$10.00/$0.20 cached vs K3's $3/$15/$0.30 — better and
  cheaper. Read off platform.kimi.ai in a BROWSER (the table renders client-side; aggregators quote
  reseller rates). Context exactly 1,048,576. Cache hits confirmed in the standard
  `prompt_tokens_details.cached_tokens`. ⚠️ **Inert on the live config**, which pins
  `providers.kimi.backend="fireworks"`, and Fireworks has no serverless `kimi-k3.1-pro` — enabling it
  means dropping the override + `MOONSHOT_API_KEY`, i.e. China egress and a second bill. ⚠️ Cache
  WRITES ($2/MTok at 5m, $4/MTok at 1h) are unmodelled, so `!cost` under-reports a cold Kimi prefix.
- **DeepSeek `supports_vision=True`**: native multimodal since 2026-09-10; 1024-token cap per image,
  ≤600 images, user messages only. No new wiring —
  `_convert_messages_to_openai_format` already emits OpenAI `image_url`. Routing effect: `vision_pool`
  now includes Melchior, so image turns are no longer forced to Claude/Gemini.
- **New `cost_mode="plan"`** for prepaid subscriptions (Alibaba Token Plan). Energy/CO₂ and token
  counts come out byte-identical to metered, because they read the token counters and never consult
  `cost_mode` — only the per-token $ drops, since usage draws a prepaid allowance. `plan_monthly_usd`
  footers below the usage total. Config: `providers.qwen = {"cost_mode":"plan","plan_monthly_usd":3}`.
  No credits counter on purpose (the endpoint returns tokens, not Credits).
  `scratchpad/test_plan_cost_mode.py` (26/26).
- **Gemini Argon vs 3.1 Pro**: Argon is cheaper today ($2/$10 vs $2/$12) and dearer from 2026-12-01
  ($4/$20). But **Argon has no explicit caching**, which kills the bookclub `cachedContents` path, so
  staying on `gemini-3.1-pro-preview` is correct.

### ✅ Provider-doc sweep + per-request tool cost bucket (2026-11-07)
Checked against providers' own docs/console, not inferred. Full detail in CLAUDE.md.
- **Rei is SAFE**: `qwen3.8-flash` is on neither Alibaba retirement list. Both notices were read in
  the browser pane (they render client-side; a plain fetch returns an empty shell). Notice 2009
  retires the old `qwen-flash` generation and recommends `qwen3.6-flash-us` — ours is newer than the
  replacement. Notice 2000 retires `qwen3-max`/`qwen3-vl-flash`/`qwen3-coder-plus` and Alibaba-hosted
  `deepseek-v3.x`/`glm-4.x`/`kimi-k2-*`, none of which we reach through Alibaba.
- **New per-request tool cost bucket**: DeepSeek Search & Fetch bill **$0.75/1,000 successful requests
  each, separately**, live 2026-10-31 16:00 UTC. `search_cost_per_1k_requests` /
  `fetch_cost_per_1k_requests` (0.0 elsewhere) + counters + `record_tool_requests()` — kept out of
  `record_usage` so request-priced spend never enters the token buckets or the per-token energy/CO₂
  estimate. Dollars metered at record time; `!cost` gets its own clause; bills even under
  `cost_mode="local"`. Nothing calls it yet (Tavily does our search) — it exists so enabling native
  search can't silently under-report. `scratchpad/test_tool_request_cost.py` (31/31).
- **Stale but deliberately unchanged**: `DEEPSEEK_PROVIDER.supports_vision=False` is now wrong
  (native vision since 2026-09-10); flipping it changes routing, so it's a product call, documented at
  the constant.
- **Fixed: Kimi plain turns no longer bill max effort.** The K3 series always thinks and defaults to
  `reasoning_effort="max"`, and the shim only sent the field under `!think`, so plain `!kimi` ran at
  MAX reasoning since July. New `plain_reasoning_effort` tier (mirrors Claude's plain/thinking effort
  split); Moonshot gets `plain="low"`/`think="max"` ("low" is the floor — K3 can't stop thinking).
  ⚠️ Cleared on the `fireworks` backend, which the live config.json uses: the default is documented
  for Moonshot only, and a param Fireworks rejects fails the turn — so the fix is **inert on the live
  config** until one plain + one `!think` Kimi turn is smoke-tested there. Needed a new
  `_BACKEND_NULLABLE_FIELDS` list, since `_apply_backend` skips `None` overrides and the backend would
  otherwise inherit "low". `scratchpad/test_kimi_effort_tiers.py` (22/22, runs in both repos).

### ✅ Prompt-cache ordering: volatile context moved off the cached prefix (2026-11-07)
Every head but Claude does automatic prefix caching, matched on the longest common prefix — and
`_generate_response` was joining three CHURNING blocks into the system message ahead of the history:
the thread index (per-thread ages are MINUTE-granular, so it changed every 60s while a thread was
fresh), the memory context (changes on every `[note:]`), and the sparse-memory nudge (appears/
disappears at the `<3` boundary). Because the system message is the head of the prompt
(`openai_messages.insert(0, ...)`), any tick invalidated the prefix cache for the *entire* prompt,
conversation history included — re-billing it at full input price. DeepSeek is $0.003/M cached vs
$0.15/M miss (50×), Kimi $0.30/M vs $3/M (10×), Qwen $0.016/M cached (US-only).
- **Fix: the prompt is split.** `stable_system` stays the cacheable prefix; `volatile_context` is
  appended to the newest user turn by the new `_append_volatile_context` helper, mirroring
  `_augment_with_url_extracts`. One change at the assembly site fixes all five chat dispatch paths at
  once — no signatures threaded. Falls back to the old system-prompt placement when the newest turn
  isn't a user message (correct, just uncached, exactly as before).
- **The simulator deliberately keeps it in the preamble** — the tail of a sim prompt is transcript
  body, so a memory block there would render inside a `<speaker> body` line as something a user said.
- **Claude now gets an explicit breakpoint.** New `cache_system` param (default True) marks the stable
  prefix; the panel/judge pass `cache_system=False` since their prompts are built per call and never
  read back, so a cache WRITE ($5/M) would cost more than plain input.
- **Deliberately NOT changed:** age strings stay minute-granular, the nudge keeps its `<3` boundary,
  and the `!research` judge keeps its `today` date. Once the block sits at the tail that churn is
  free — it was the PLACEMENT that was wrong, not the granularity. Invariant comments added at all
  three churn sites.
- Offline-validated: new `scratchpad/test_prompt_cache_order.py` (31/31). Syntax + import gates pass;
  all 9 pre-existing harnesses still green. ⚠️ Owes a live smoke test (`!claude` + `!deepseek` in a
  channel with a live thread, watching `!cost` cache hits climb). Not yet mirrored to isaic-slack-bot.

### ✅ Speaker-aware session → ambient participation gate (2026-08-08)
The bot no longer commissions a model reply for every eligible human message. A channel-level social
gate now runs **before** `_ensure_thread()` / typing / generation:
- **Automatic two-clock state:** one speaker keeps the old chatty `session` behavior. A second
  distinct speaker within 15 minutes — or any explicit human→human Discord reply — switches the
  parent channel and its threads to `ambient`. Later speaker switches renew a 6h hold; continued
  turns from the same lone speaker do **not**, so session mode returns after 6h without multi-speaker
  evidence. Normal users key by Discord id; webhook/PluralKit speakers key by webhook id + normalized
  display name, so separate proxied members count as separate conversational voices.
- **Structural invitations always pass:** bot mentions, replies to the bot, commands, and stacked
  model/`!think` prefixes bypass the quiet gate. Replies to another human and obvious short
  acknowledgements close deterministically. Genuine bot accounts are ignored; webhook proxies remain
  human turns.
- **Haiku only sees ambiguous ambient turns.** `claude-haiku-4-5` gets the latest 12 local turns and
  returns `{action, intervention_value, reason}`; reply threshold defaults to 0.90, false positives are
  explicitly costed 5× worse than silence, and API/parse failures fail closed. One unsolicited reply
  per 15m max; concurrent decisions serialize and are dropped if the conversation advances while
  Haiku is deciding. No suppressed turn creates a thread or typing indicator.
- **Reboot-safe + configurable:** state persists under `_participation_states` in `memories.json` and
  lazily merges the previous hold window from the parent plus recent active/archived thread histories
  after restart. `config.json`'s optional `participation` block controls activation/hold/cooldown/model/
  threshold/history, and `!presence auto|session|ambient|tags` provides persisted admin overrides plus
  live state/status. No config block ⇒ the new automatic defaults.
- **Honest accounting:** classifier calls use a non-routing `Haiku participation gate` pseudo-provider,
  separately persisted and shown in `!cost` at Haiku pricing; it can never enter `_select_model`.
- Offline-validated: `scratchpad/test_participation_gate.py` (**38/38**), existing panel (**31/31**),
  Kimi/provider (**28/28**), PDF (**16/16**), syntax/import/config gates all pass. A synthetic live
  `claude-haiku-4-5` round-trip also passed (correct SILENT verdict + real usage counters). ⚠️ Owes one
  live **Discord** smoke test: second speaker triggers ambient before their first turn, and
  `!presence`/`!cost` reflect the transition and classifier call.

### ✅ `!research` panel: Gemini `thought_signature` 400 + DeepSeek tool-call dump (2026-07-10)
Two failures, both in the **shared tool loop** of `_generate_openai_compatible_response` — which
Gemini uses more than you'd think: `_panel_complete` routes everything non-Codex through the shim,
and `_generate_response` only picks the native Gemini path when reading material is loaded or
`backend="vertex"`. **Plain `!gemini` chat goes through the shim too.**
- **Gemini 400 "Function call is missing a thought_signature" (fixed).** Gemini 3 thinking models
  attach an encrypted per-call signature and reject the FOLLOW-UP request unless it's echoed back
  verbatim. Over the OpenAI shim it rides at `tool_calls[i].extra_content.google.thought_signature`;
  the loop rebuilt the assistant turn keeping only `{id,type,function}` and dropped it. So *any*
  Gemini turn that tool-called died on the second request — every `!research`, and every `!gemini`
  chat that decided to search. Bookclub was immune (native path). Now `_tool_call_extra_content()`
  reads it (typed attr → `model_dump()` → nested pydantic) and the rebuild echoes it back per call,
  never synthesizing one for a call that had none. ⚠️ Lowering `thinking_level`/`reasoning_effort`
  does NOT lift the requirement — don't "fix" it that way. Fallback if the shim ever returns no
  `extra_content`: stop attaching `web_search` to Gemini (it has native `google_search` grounding
  via `_search_for`). The outer `except` now prints that hint when it sees the string.
- **DeepSeek "no actual content (only unexecuted tool calls)" (fixed).** Live DeepSeek V4-Pro server
  bug (`deepseek-ai/DeepSeek-V3` issue #1244, open, ~2/19 completions): it serializes the call into
  `content` (`finish_reason="stop"`, `tool_calls=null`). Non-empty ⇒ sailed past
  `_is_provider_error`, counted as a surviving panelist, and reached the judge as an "answer". New
  `_looks_like_tool_call_dump()` catches the chat-template tokens (`<|tool▁…|>`, U+2581) / a tool
  name welded onto a JSON object / a whole-message tool-call object, deliberately high-precision so
  prose *about* `web_search` or JSON doesn't trip it. On detection (or on an empty completion) it
  retries once and, if still degraded, returns a real `Deepseek Error:` sentinel so the panel DROPS
  the member. The forced-text retry now **drops the `tools` array** instead of setting
  `tool_choice="none"` — a model that already decided to call a tool verbalizes the call when merely
  forbidden from emitting it. A blank with *no* tool intent keeps its tools (that retry is a re-roll).
- **Latent tool-loop bug also fixed:** only `web_search` calls got a `tool` reply, so any other tool
  name left a dangling `tool_call` id → malformed follow-up → 400. Every id now gets exactly one reply.
- **Panel/judge hardening:** `_run_panel` returns `(survivors, failures)` and logs the **full** error
  (the old `text[:120]` truncation is what hid this outage); the footer **names** failed members
  instead of `1 member(s) failed`; the judge's own output is now checked with `_is_provider_error`
  and a judge failure falls back to posting the raw panel answers instead of publishing
  `Codex Error 529: overloaded` as the synthesis; `_panel_complete` finally forwards `thinking=` on
  the openai path; the cost multiplier counts members *attempted*, not survivors.
- Offline-validated: `scratchpad/test_panel_fixes.py` (31/31 — true positives, false-positive guards,
  signature round-trip incl. `_strip_internal_keys` + JSON serialization); syntax + import gates pass.
  ⚠️ **Owes two live smoke tests:** (1) `!research` → Gemini survives a `web_search` round-trip;
  (2) grep the 7/9 logs for `⚠️ Deepseek returned empty content` — if that line is ABSENT, #1244 (not
  our own retry) was the cause, which is what the evidence says.

### ✅ Gemini bookclub cache — inline by default + real cost accounting (2026-07-08)
Root-caused a recurring Gemini prepay depletion (a persistent 452k-token bookclub cache). Fixes,
all offline-validated (`scratchpad/test_cache_fixes.py`, 20/20; import/syntax gates pass):
- **Inline is now the DEFAULT for Gemini bookclub.** `self.gemini_explicit_cache` (init in `__init__`
  from `providers.gemini.explicit_cache`, default **False**) gates BOTH `_ensure_gemini_cache` (native)
  and `_ensure_gemini_vertex_cache`. Off ⇒ the fic is inlined each turn (existing no-cache branch) and
  Google's **implicit** caching gives the read discount with **no per-hour storage bill** — no
  cachedContents to create/refresh/leak/`!uncache`. This CHANGES the old default (was explicit
  caching). Explicit stays fully intact behind the toggle. **`!explicitcache on|off`** (admin, persists
  via `_save_config`) flips it — `on` for a sustained back-to-back marathon (guaranteed discount, bills
  ~$0.45/hr storage for the 452k fic), `off` returns to inline AND drops any live cache. Startup prints
  the active mode.
- **Timezone bug fixed.** Cache expiry math mixed naive-UTC (`expireTime`, tzinfo stripped) with
  naive-LOCAL `datetime.now()` — on the UTC−4 host this made the code think a Google-expired cache was
  alive ~4h longer (dead-zone of full-price inline re-uploads; the sliding refresh also never fired).
  Now ONE aware-UTC clock: `_utcnow()` / `_as_utc()` everywhere in the cache path; `from_dict` coerces
  old (naive/mixed) persisted timestamps so nothing raises offset-naive-vs-aware.
- **`!cost` no longer under-reports storage.** Was a one-shot creation-time estimate (one 6h TTL,
  frozen) — a cache alive for days still showed ~$2.71. Now metered by REAL lifetime: `cache_created_at`
  per handle; live caches accrue on the fly in `get_cost_summary` (created→now, capped at expiry) and
  settle into `total_cache_storage_cost_est` at teardown (`_settle_gemini_storage`, idempotent, no
  double-count). `_gemini_storage_cost` is the shared helper.
- **`!uncache` no longer lies.** `_delete_gemini_cache` now returns success ONLY when actually gone
  (200/204/404, or a 403 whose body says "not found"); a bare billing/permission 403 → failure.
  `_drop_gemini_cache` deletes BEFORE clearing the handle and KEEPS it on failure (returns
  `(attempted, deleted)`), so a still-billing cache stays targetable instead of being orphaned.
  `!uncache` reports the real count and warns when a delete couldn't be confirmed.
- ⚠️ **Owes one live smoke test:** confirm Gemini implicit caching actually discounts a 452k prefix on
  `gemini-3.1-pro` (once the balance is topped up) — inline's whole premise. Worst case (no implicit
  hit) is ~$1.81/turn full input but still **no storage bleed**. Also verify `!explicitcache on` still
  creates/refreshes/deletes cleanly end-to-end.

### ✅ `!research` judge now verifies instead of dismissing post-cutoff facts (2026-07-08)
The Codex judge (`_judge`) was called with `claude_tools=[]` (web search **off** — "synthesise from
answers given") and a prompt telling it to "flag claims that look unsupported", with no cutoff
awareness. Result: real products released after its training cutoff (e.g. a June-2026 model) looked
"unsupported" → it declared them fabricated ("confirmed vapor") with false confidence. Fix:
- **Judge keeps web search** — dropped the `claude_tools=[]` (now defaults to the `web_search` tool),
  so it can VERIFY decision-critical / post-cutoff claims before ruling (selectively, not re-research).
- **Rewrote the judge system prompt** with an EPISTEMICS block: states today's date; "absence from
  memory is NOT evidence something is fake"; search to verify named products/versions/prices/dates/
  events that could postdate the cutoff; calibrated verdicts (CONFIRMED / CONTRADICTED / UNVERIFIED);
  NEVER say "fabricated/vapor" unless search *actively* contradicts it.
- **Judge now runs with `thinking=True`** (threaded through `_panel_complete`) — adjudicating conflicts
  + deciding what to verify is real reasoning, not a formatting pass. Other `_panel_complete` callers
  keep `thinking=False`.
- **Panel-member prompt** hardened against citation fabrication: URLs/quotes/dates/hashes may be cited
  ONLY from an actual `web_search` result in-conversation, never invented/reconstructed from memory; if
  it didn't search, attach no citations and flag the claim as from-memory. (DeepSeek *is* offered the
  Tavily `web_search` tool in the panel but chose not to call it, then fabricated URLs+hashes to satisfy
  "cite sources" — this is the source-side fix; the searching judge is the downstream catch.)
- **Empty-completion robustness** in `_generate_openai_compatible_response`: an empty `content` used to
  surface as a silent `''` → a dropped panel member with no retry (why a first `!research` could lose
  DeepSeek while the next worked). Now it logs `finish_reason` + `pending_tool_calls` and retries once
  (forcing `tool_choice="none"` if the 3-round tool cap was hit) — self-heals a transient blank and
  makes a persistent one diagnosable.
- Syntax/import gates pass. ⚠️ Owes a live smoke test (the exact failure query, once credits are up).

### ✅ Built (validated offline, needs live-key smoke tests)
- **Phase 7 — simulator mode, rung 1 (2026-06-27).** The **Dummy Plug** (`!dummy`/`!sim`): a base
  model continues the channel as an IRC/script transcript via `/completions` instead of chatting.
  `ModelProvider.completions_mode` + `sim_sampler` (§9.1/9.3); `_format_transcript` /
  `_parse_transcript_turn` / `_generate_simulator_response` (one dispatch branch ahead of the
  `sdk_type` cases); cost **and** carbon ride the same `record_usage` path as the chat heads (§9.2).
  Config-driven (`providers.sim.{enabled,base_url,model,api_key_env,sampler,search}`); **off by
  default** and **override-only** (excluded from the argmax; reachable via `!dummy` or `!prefer sim`
  — the spec's "designated channel"). Behavior-preserving on the default config (46-check offline
  harness + adversarial multi-agent review, findings folded in). **Scope (Sarah's call):** rung 1
  only — rungs 2–3 (ambient turn-taking, webhook personas; "the loom") were deliberately NOT built,
  and simulator mode is intentionally kept out of Phase 4 / lab planning. ⚠️ Owes one live smoke
  test against a real base endpoint.
  - **Query-driven search grounding (§9.2/§9.5, wired 2026-06-27).** A base model can't tool-call,
    so `_generate_simulator_response` now detects a search intent in the latest user turn
    (`_sim_search_query`: explicit `[search: …]` directive or a leading-question/lookup-cue
    heuristic) and **prepends** `_search_for(provider, query).text` to the transcript preamble —
    the sim analogue of the chat heads' tool-result append. **Off by default** (`sim_search`,
    flip via `providers.sim.search=true`) and gated on a real backend being available
    (`_search_backend_available`), so the default Dummy Plug never auto-searches. `SIM_PROVIDER`'s
    `search_backend` is back to `"tavily"`. Pasted-URL grounding still folds in regardless via
    `_augment_with_url_extracts`. Offline-validated (31-check `test_sim_search.py`).
- **Phases 0 + 2 + 3 — registry + Gemini Vertex + DeepSeek/Mistral backend toggles (2026-06-24).**
  Config-driven `ProviderRegistry` (`sdk_type` dispatch; `config.json` `providers`+`platform`),
  behavior-preserving on the default config (24-check offline harness passes). Gemini `vertex`
  backend + DeepSeek `fireworks`/`self_hosted` + Mistral `together`/`self_hosted` are code-complete
  with a `local` cost mode; the non-default backends ⚠️ owe live smoke tests. See the table +
  per-phase sections above.
- **Bookclub Gemini cache cost controls (2026-06-24).** Context-cache storage bills per token-hour
  for the whole TTL (~$11.6 for a 452k-token fic at the old fixed 24h), so: TTL is now a **6h
  sliding window** (`GEMINI_CACHE_TTL_HOURS` env knob; `_refresh_gemini_cache` PATCHes the expiry
  forward once past halfway → active discussion never expires mid-conversation, idle dies ~6h after
  last use), and **`!uncache`** drops just the Gemini cache while keeping the book loaded for all
  models (vs `!unload`, which removes the shared `ReadingMaterial` for everyone). Idle caches also
  self-expire, so day-to-day neither is needed.
- **Phase 1 — Qwen/GLM on Fireworks, Mistral on `api.mistral.ai`.** Qwen+GLM share one
  Fireworks key (cached input = 0.5×input); Mistral is on its own EU API (`MISTRAL_API_KEY`)
  because Mistral Large 3 isn't on Fireworks serverless — a happy accident: EU-resident + France
  ~nuclear grid (grid≈20 in `!cost`). Graceful degradation, EVA aliases, per-provider personas,
  in `!cost` and the `!research all` panel.
- **Routing — intentional deviation from the spec.** The spec said new heads "override-only."
  Per Sarah's call that cheap models should earn routing: **Qwen is in the auto-router as the
  cheap coder/mathematician** (wins routine code/math, hands complex/careful work back to
  Codex), **Mistral gets a narrow French-intent nudge**, **GLM stays override-only**.
  ⚠️ Do NOT "fix" this back to all-override-only — it's deliberate.
- **Beyond the spec (Sarah's additions):**
  - `!research all` — opt-in 6-model panel (plain `!research` stays the lean core trio).
  - **Energy/CO₂ in `!cost`** — per-provider Wh (`est_wh_per_1k_tokens`) × per-provider grid
    intensity (`grid_gco2_per_kwh`, follows the *endpoint* not the brand), plus a separate
    amortized-training line (`train_tco2e` over `MODEL_LIFETIME_TOKENS`). Env knobs:
    `GRID_GCO2_PER_KWH`, `MODEL_LIFETIME_TOKENS`, `AMORTIZE_TRAINING`. All flagged
    order-of-magnitude; never used for routing.
  - **`!french` tutor** — inverse of the Mandarin path: Azure `fr-FR-DeniseNeural`, Mistral-native
    G2P returning text+IPA+liaison note, IPA is display-only (no forced phonemes — Azure infers),
    inline `[[french:..]]` for models. Shares Azure config with `!speak`.
  - **Per-server system prompts (config.json `servers`, keyed by guild id) + runtime editors.** The
    system-prompt template has two placeholders filled per guild in `_build_system_prompt(...,
    guild_id=)`: `{server_context}` (the "context about this server" block) and `{plurality_section}`
    (the whole PluralKit block, dropped when a server sets `pluralkit: false`). Lookup order:
    `servers[<guild_id>]` → `server_default` → the `BotConfig` defaults. **The committed
    `default_server_context` is now GENERIC** — it tells the model it knows nothing about who's
    there and must not invent facts (secrets hygiene: no real names/servers in the repo; personal
    context lives only in git-ignored config.json or is set at runtime). `default_plurality_section`
    default is still `pluralkit=true`. The tidy-spacing `re.sub` runs whenever a guild deviates from
    the default. Config entries are validated/normalized by `_coerce_server_cfg` (non-dict → `{}` +
    warn; a quoted `"pluralkit"` → real bool + warn) so a config typo warns at startup instead of
    crashing `_build_system_prompt` on every message and silently muting the guild. `{server_context}`
    is substituted LAST so a custom context can't re-expand a placeholder token. `on_ready` prints
    each joined guild's name+id. **Runtime editors** (`!channels`, `!server_context`; admin/owner-only
    via `_can_edit_config`) mutate the in-memory state AND persist through `_save_config()`, which
    re-dumps `self._raw_config` to config.json (git-ignored) preserving all other keys — so a Discord
    edit and a hand-edit stay in sync. Rationale: the *old* prompt hardcoded "Sarah's projects /
    neuroscience / distributed databases" + an always-on PluralKit section, which made the bot invent
    plural-alter histories on servers that don't use PluralKit.
  - **Working-note extraction hardened.** All 5 generators + both web-search paths now call one
    `_extract_notes(text, guild_id)` helper (compiled `_NOTE_RE`, **case-insensitive** so
    `[Note:]`/`[NOTE:]` are caught, idempotent so it doubles as a safety net). Fixes a real leak:
    `_web_search` (Codex native) and the grounded-Gemini `!search` branch returned model text
    straight to Discord WITHOUT stripping `[note:]`, so a note tacked onto a `!search` answer leaked
    into the message.

### Remaining from the restructure spec
| Phase | Status | Priority |
|---|---|---|
| 0 — Provider registry refactor (`sdk_type`, config-driven) | ✅ **done** — `ProviderRegistry`, config `providers`+`platform`, `sdk_type` dispatch (behavior-preserving; offline-validated) | — |
| 1 — Mistral/Qwen/GLM on Fireworks | ✅ done (with routing deviation) | — |
| 2 — Gemini Developer-API default | ✅ already the default (operator: keep billing on) | — |
| 2 — Gemini **Vertex** backend | ✅ **code-complete** — `_generate_gemini_vertex_response` + `_ensure_gemini_vertex_cache` + backend-tagged caches; ⚠️ UNVERIFIED (needs GCP ADC) | Optional / lab-only |
| 3 — Provider backend toggles: DeepSeek (`api`/`fireworks`/`self_hosted`) **+ Mistral** (`api`/`together`/`self_hosted`) | ✅ **code-complete** — toggles in registry + `local` cost mode; `api` modes live, `fireworks`/`self_hosted`/`together` ⚠️ UNVERIFIED | Med — lab route |
| 4 — Slack platform abstraction | ❌ not built | **High — the big one** |
| 5 — Hermes delegation bridge | ❌ not built | Optional / lab-only |
| 6 — Ephemeral big-model co-op (405B base) | ❌ not built | Optional / lab-only |
| 7 — Simulator mode (§9, rung 1: transcript completion) | ✅ **code-complete** — Dummy Plug (`!dummy`/`!sim`), config-driven, override-only, cost+carbon tracked (offline-validated, 46-check harness); ⚠️ owes a live smoke test against a real `/completions` endpoint. Rungs 2–3 (ambient/personas) intentionally NOT built. | Done (fun) |

#### Phase 0 — Provider registry refactor — *✅ done (this session)*
`ProviderRegistry.from_config()` (right after the provider constants in `bot.py`) builds every
provider's client + backend from `config.json`. The 6 `ModelProvider(...)` constants stay as the
code-side default spec (pricing/energy/quirks + `sdk_type`/`api_key_env`/`base_url`/`backend`/
`backends`); config's optional `providers` block overrides `enabled`/`backend`/`model`/
`routing_tags`, and a top-level `platform` field is read+stored (Slack is Phase 4). **Hybrid by
design** — the richly-commented constants did NOT move into JSON; config is operator overrides only.
**No `providers` block ⇒ byte-for-byte the old behavior** (offline-validated: enabled set, dispatch,
cost, routing all unchanged). `__init__` is slimmed to bind registry results (`self.providers`,
`self.<id>_provider`, `self.clients`, `self.openai_compatible_clients`); dispatch switches on
`provider.sdk_type`; `pref_map`/`!prefer` are registry-built (so `!prefer qwen|glm|mistral` now work
— the one intentional additive change). `routing_tags` exists but is INERT. Package split deferred
to Phase 4.

#### Phase 2 (Vertex) — *✅ code-complete, ⚠️ unverified (this session)*
Developer API stays the default + no-train **as long as billing stays enabled on the Google project**
(operator setting — Sarah is paying). `gemini.backend = "vertex"` now routes to
`_generate_gemini_vertex_response()` + `_ensure_gemini_vertex_cache()` (lazy `vertexai` import;
`google-cloud-aiplatform` is an OPTIONAL, commented dep). **Cache handles are backend-tagged**
(`Gemini:developer_api` vs `Gemini:vertex` via `_gemini_cache_key()`) so a `cachedContents` id is
never reused against Vertex `CachedContent`; `_drop`/`_reconcile` handle both + the legacy untagged
key. ⚠️ **OWES A LIVE SMOKE TEST** — needs GCP ADC (`GOOGLE_APPLICATION_CREDENTIALS`) +
`GOOGLE_CLOUD_PROJECT`; the exact vertexai SDK surface (grounding ctor, `from_cached_content`) may
need a tweak per SDK version. `_reconcile_gemini_caches` still sweeps only developer-API caches
(Vertex orphans rely on the per-teardown drop — `TODO(vertex-reconcile)`).

#### Phase 3 — Provider backend toggles (DeepSeek + Mistral) — *✅ code-complete, ⚠️ unverified*
Both toggles are built in the registry (`backends` tables on the constants; selected via
`providers.<id>.backend`). `api` modes are live + unchanged; `fireworks`/`together`/`self_hosted`
are wired but ⚠️ **OWE LIVE SMOKE TESTS** (Fireworks/Together keys, a local vLLM). `self_hosted`
sets `cost_mode="local"` + `supports_server_cache=False` → `get_cost()` returns $0 and `!cost`
labels the line "local (electricity only)" while still showing the 🌱 energy/CO₂ (tokens counted on
the self-host grid). DeepSeek still defaults to its China `api` for the Discord bot (locked
deviation). The per-backend reference below still applies (values flagged `VERIFY` are estimates):

**DeepSeek** stays on its China `api` for the Discord bot (Sarah's call — cheap, and "the Chinese can
have the shitposts"). To add the toggle: `providers.deepseek.backend = api | fireworks | self_hosted`.
- `fireworks` → `accounts/fireworks/models/deepseek-v4-pro`, shares `FIREWORKS_API_KEY`, keep
  per-token cost at Fireworks rates (~1.74/3.48), server cache at 50%. Update its
  `grid_gco2_per_kwh` to ~400 (US) when on this backend.
- `self_hosted` → local vLLM/Ollama base_url; set `supports_server_cache=False`; add a `local`
  cost mode in `_record_*_usage()` (skip per-token $, label the turn `local`); V4-Flash or 4-bit
  for single-GPU.

**Mistral** is hardcoded to `api.mistral.ai` (set up this way because Mistral Large 3 isn't on
Fireworks *serverless* — `mistral-large-3-fp8` is on-demand/dedicated only). Same
toggle shape: `providers.mistral.backend = api | together | self_hosted`.
- `api` (current) → `api.mistral.ai`, `MISTRAL_API_KEY`, model `mistral-large-latest` (→ Large 3,
  $0.50/$1.50 per Mtok as of 2026-06). EU-resident + France ~nuclear grid (`grid_gco2_per_kwh=20`).
  **Best default for the Discord bot — keep it** (now the cheap route too, ~4× under Large 2).
- `together` → Together AI serverless (US) *does* host Mistral Large 3 — use for US residency / one
  fewer bill; set `grid_gco2_per_kwh≈400` + Together's rates. (Fireworks only has it on-demand —
  i.e. rent a dedicated GPU — not worth it for a chat bot.)
- `self_hosted` → Apache-2.0 weights, but Large 3 is 675B (multi-GPU). For single-GPU, self-host a
  smaller Mistral (Ministral 3B/8B/14B, Magistral Small 24B); reuse DeepSeek's `local` cost mode.

#### Phase 4 — Slack platform abstraction — *TODO, the big remaining chunk*
Introduce a `ChatPlatform` protocol; make `ClaudeBot`/`ConversationManager` depend on it instead
of `discord.py` directly. Extract `DiscordAdapter` (wrap existing logic, don't rewrite behavior);
build `SlackAdapter` on `slack_bolt` in **Socket Mode** (no public URL). Specifics:
- Threads → `thread_ts`; 👍/👎 calibration → `reaction_added`/`reaction_removed`; files →
  `files_upload_v2`; `!Codex`-style commands → slash commands or `app_mention` parse.
- **Re-key persistence** `memories.json` on `(platform, team/guild, channel)` + a migration that
  namespaces existing Discord keys under `discord:<guild>` (else Discord/Slack clobber each other).
- **Formatting:** Slack is mrkdwn + Block Kit, not Markdown — audit every emit (code fences, bold,
  links, `!help` tables). LaTeX→PNG and the TTS MP3 paths are fine (image/file upload).
- **De-dupe** Slack's event retries on `event_id`/`client_msg_id`.
- Ship a Slack app manifest (scopes + event subs + slash commands). Tokens: `SLACK_BOT_TOKEN`
  (`xoxb-`), `SLACK_APP_TOKEN` (`xapp-`).
- This is where the **ISAIC naming skin** activates (Slack = lab bot).

#### Phase 5 — Hermes delegation bridge — *optional, lab-only*
Co-located Hermes Agent (separate service, thin bridge — do NOT merge codebases). Route `!research`
or a new `/task` to a local Hermes instance, stream the trajectory back via existing `send_text`/
`send_file`. **Egress discipline is a security rule, not a convenience:** force Hermes onto the same
hardened endpoints (Fireworks US/ZDR, self-hosted DeepSeek, Vertex); gate genuinely patentable
prompts to self-hosted only. Optional cron delivery into the lab channel. Hydra must still run
fully with Hermes absent.
**2026-07 framework update** (full revision in spec §10): **Hermes Cloud** (Nous-hosted agents on
Nous Portal, 2026-07-08) is explicitly NOT the lab route — it moves the agent runtime (memory,
trajectories, prompts) onto Nous infra, and default onboarding now funnels to Portal (OAuth +
Portal inference + Tool Gateway). Phase 5 = self-hosted Hermes with hand-set provider config;
treat Portal/Cloud opt-ins as egress surface. **v0.18.0** (2026-07-01) meanwhile strengthens the
bridge: Vertex is now a first-class Hermes provider (ADC OAuth, no static key — same GCP prereq
as Hydra's Phase 2 backend), so all three hardened endpoints are natively supported; cron gained
native Slack (Block Kit) + Discord delivery (seam 2 is now mostly configuration) and blocks
`base_url` overrides; the `llm.oneshot` gateway RPC is a concrete seam-1 hand-off surface. MoA
virtual models (panel→aggregator ≈ `!research`+judge) and `/learn` (skills from directories/URLs)
are useful but token-hungry / egress-sensitive — the hardened-endpoint rule extends to whatever
they read. **v0.19.0 "Quicksilver"** (2026-07-20; full entry in spec §10) strengthens the bridge
further: Fireworks is now a first-class Hermes provider (the US/ZDR default no longer rides the
generic OpenAI-compatible path); providers can be hard-disabled (`enabled: false` /
`excluded_providers` — turn Portal/OpenRouter off outright); cron delivery is durable
(delivery-obligation ledger survives gateway crashes); delegation gained unified concurrency caps
(`max_async_children` deprecated); MoA got cost caps (`reference_max_tokens`, per-turn fanout
cadence). ⚠️ New caveat: an `api_content` sidecar persists exact API bytes on local disk — disk
encryption/retention on the Hermes host joins the egress surface. The Portal/Cloud funnel
meanwhile deepened (desktop Cloud connection mode, in-terminal billing, Portal usage tags on
aux/MoA/delegate calls), confirming the self-host ruling; v0.19.1 (2026-07-30) is a bug-fix wave.
Spec §10.5 (new) collects principles borrowed from Anima Labs' Connectome for Phases
4/7 + memory; Connectome itself is research-grade, not a dependency.

#### Phase 7 — Simulator mode (§9, rung 1) — *✅ code-complete, ⚠️ unverified (2026-06-27)*
A second **generation mode** behind the same dispatch (NOT a second bot): `completions_mode=True`
routes a provider to `_generate_simulator_response()` (transcript completion) instead of the chat
path. The whole feature is three methods (§9.3): `_format_transcript` renders channel history as a
`<speaker> body` IRC log (user turns carry `Name:`, bot turns `[Model]`; a leading `[replying to …]`
block is dropped at the block level so embedded `]`/newlines can't corrupt the speaker line) + a
dangling `<Dummy>` continuation cue; `client.completions.create` continues it; `_parse_transcript_turn`
cuts back to one line (server `stop` + a client-side `<name>`-only cut — deliberately NOT `[name]`,
which would eat code/citation lines). `SIM_PROVIDER` ("Dummy"/"Dummy Plug", `id="sim"`) ships
`enabled=False` + `api_key_env=""` (self-hosted, keyless), so the registry leaves it OFF unless
config opts in — the one place `config_enabled` now defaults to the constant's `enabled` instead of
`True` (a no-op for the 6 always-on heads). **Override-only** is enforced in `_select_model`
(`auto_pool` drops `completions_mode`), with one deliberate exception documented in code: if the
base model is the *only* enabled provider (a sim-only box), plain messages route to it via the
`len(enabled)==1` shortcut. Sampler knobs (§9.3) split standard params (on the call) vs
`top_k`/`min_p`/`top_a`/`repetition_penalty` (in `extra_body`); unknown `providers.sim.sampler` keys
warn at startup. ⚠️ **OWES A LIVE SMOKE TEST** — stand up any `/completions` base model (a small
GGUF/Ministral base on vLLM or llama.cpp suffices — no 405B), set
`providers.sim = {enabled:true, base_url, model}`, then `!dummy <prompt>`; confirm the `[Dummy]`
turn lands in `!cost` with tokens + 🌱. **Query-driven search grounding** (§9.2/§9.5) is now wired
behind `providers.sim.search=true` (off by default): `_sim_search_query` detects a `[search: …]`
directive or a leading-question/lookup cue and `_generate_simulator_response` prepends the
`_search_for` snippets to the preamble (gated on `_search_backend_available` so no sentinel leaks).
Rungs 2–3 (ambient turn-taking, webhook personas) and any Phase 4 / lab-adjacent simulator work are
intentionally out of scope.

### Cross-cutting follow-ups
- Verify **pricing**: Fireworks for `qwen3p7-plus` / `glm-5p2` (confirmed live 2026-06), and
  `console.mistral.ai` for `mistral-large-latest` (updated 2026-06 to Large 3 = $0.50/$1.50; reconfirm
  against the console). The **energy** constants (`est_wh_per_1k_tokens`, `train_tco2e`) are
  order-of-magnitude (Mistral `train_tco2e` is still the Large-2 LCA — Large-3's isn't published).
- Live smoke tests still owed: `!mari`/`!rei`/`!asuka` round-trips, `!french bonjour` (Azure
  fr-FR synth) and `!french how do you say …` (Mistral G2P), inline `[[french:..]]`. **Plus the
  new backends (Phase 2/3):** Gemini `vertex` (GCP ADC + `google-cloud-aiplatform`); DeepSeek
  `fireworks` (`!deepseek`) + `self_hosted` (local vLLM → shows `local` in `!cost`); Mistral
  `together` (Together key) + `self_hosted`. Verify the Together Mistral-Large-3 slug + Fireworks
  DeepSeek/Together pricing (flagged `VERIFY`).
- **Phase 7 simulator:** `!dummy <prompt>` against a real `/completions` base endpoint (transcript
  continuation, tokens + carbon in `!cost`); `SIM_PROVIDER` pricing/energy are `VERIFY` placeholders.
  Also smoke-test search grounding: `providers.sim.search=true` + a Tavily key, then a `!dummy`
  turn whose latest line is a question / `[search: …]` — confirm the snippets land in the preamble.
- Operator: keep Fireworks prepaid balance topped up (auto-reload) and Gemini billing current.
