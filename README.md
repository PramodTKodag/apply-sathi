# apply-sathi

A supervised job-application assistant that runs on your Mac. It searches job portals you
choose (Naukri and Internshala), filters and scores each job against your resume with
ChatGPT or Claude, sends every match to you on Telegram for Approve/Skip, and applies only to the jobs
you approve.
Application questions are answered from your own profile facts; anything uncertain is sent
to you instead of guessed.

## What it will never do

- Apply without your approval (unless you set `behaviour.approval_mode: auto_when_confident`).
- Solve captchas, OTPs or other verification. It pauses and tells you on Telegram.
- Answer a service bond question or tick a declaration ("I declare", "I agree") for you.
  Those always come to you on Telegram.
- Apply on company websites. Those jobs are listed in the daily summary for you.
- Store secrets in files. Tokens and keys live in macOS Keychain only.

## Before you use this

- It automates a third-party job site, and that site's terms may forbid automation.
- Your account can be restricted or banned. You use this at your own risk.
- It is supervised by design: you approve every application, and a daily cap applies. Do
  not use it to mass-apply.

## Requirements

- macOS, Google Chrome, [uv](https://docs.astral.sh/uv/)
- Platform: built and tested on macOS only (launchd service; headed Chrome needs a desktop
  session). Other systems are untested.
- A Telegram account
- ChatGPT Plus or Pro for the default testing provider, with Claude Code signed in for fallback.
  See [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source).
- When running on Claude, choose one of these options:
  - `claude_code` (default): Claude Code installed and logged in on this Mac with a Claude
    Pro or Max subscription
  - `anthropic_api`: an Anthropic API key (billed per use)

## Setup

```bash
uv sync --locked
uv run apply-sathi profile create <id>     # e.g. `me`; makes profiles/<id>/
```

Profile data lives in `profiles/<id>/`. Commands take `--profile <id>`; leave it out
to use the active profile. `profile create` does not activate anything, so until step 8's
`profile use` you must pass `--profile <id>`.

The browser is your installed Google Chrome. Only if you set `browser.channel: chromium`
in `profiles/<id>/config/search.yaml`, also run
`PLAYWRIGHT_BROWSERS_PATH=.playwright-browsers uv run playwright install chromium`.

1. **Fill in your facts.** Edit `profiles/<id>/config/profile.yaml` (experience,
   notice period, CTC, skill years, `resume_path`) and `profiles/<id>/config/search.yaml`
   (search URLs, role tracks, filters,
   schedule, caps). For Internshala, see [Internshala](#internshala). Paste Naukri search
   URLs without a salary filter (no `ctcFilter`); set
   `filters.salary_lpa` (`min` and `max`, in LPA) and the bot adds the salary filter to every
   search. Only `min` skips jobs; `max` just narrows the search. Internships can have their
   own floor; see [Freshers and early-career](#freshers-and-early-career). Both files are gitignored.
   Put your resume PDF where `resume_path` points (relative to `profiles/<id>/`). Set `reviewed: true` in `profile.yaml`
   once every fact is checked; `run` needs it, together with both CTC values. Facts listed
   under `never_disclose` are never sent to the AI provider; the bot may fill them on portal forms
   from your profile.
   New to work? See [Freshers and early-career](#freshers-and-early-career) first.
2. **AI provider.** Set `provider` in `config/ai.yaml`. This setting applies to all profiles
   and every AI request. Restart Apply Sathi after editing it.
   - **`chatgpt`** is the testing default. Run `uv run apply-sathi chatgpt login` once and allow
     plan usage in the browser. Eligible requests use your ChatGPT allowance. The shared session
     is stored in owner-only files under `data/chatgpt/`. Run `uv run apply-sathi chatgpt logout`
     to remove the local session. Revoke server-side access in ChatGPT settings.
   - ChatGPT switches to the existing Claude Code login on a usage limit or a temporary outage
     that persists after one retry. The bot sends a Telegram notice and stays on Claude Code
     until the next scheduled search. An expired or revoked ChatGPT login requires reconnecting.
     The profile's `claude.max_calls_per_day` cap is tracked separately for each provider.
     Use [ChatGPT Settings → Usage](https://chatgpt.com/#settings/Usage) to manage the app's allowance.
   - **`claude`** uses the existing `claude.backend` in each profile. Keep `claude_code` to
     reuse the current Claude Code login. For `anthropic_api`, use
     `uv run apply-sathi secrets set anthropic --profile <id>`.
3. **Telegram bot.** In Telegram, message @BotFather, send `/newbot`, copy the token, then:
   ```bash
   uv run apply-sathi secrets set telegram --profile <id>
   uv run apply-sathi telegram link --profile <id>   # then send any message to your bot
   ```
4. **Portal login.** `uv run apply-sathi login [portal] --profile <id>` opens a dedicated Chrome
   profile. Log in to the portal by hand (including any OTP) and press Enter in the terminal.
   Without a portal name it logs in to the first enabled one; run it once per enabled portal.
5. **Check.** `uv run apply-sathi check --profile <id>` must end with "Ready to run."
6. **Inspect.** `uv run apply-sathi inspect [portal] --profile <id>` checks that the page code
   still matches the portal. The lines for your account's layout (classic or TopTier) should
   say `ok`; the other layout's lines may say `MISSING`. Run it once per enabled portal.
7. **Dry run.** `uv run apply-sathi dry-run --profile <id>` searches and scores once.
   Telegram shows what would be sent for approval; nothing is applied.
8. **Run.** `uv run apply-sathi profile use <id>` makes the profile active. Then
   `uv run apply-sathi run` in a terminal, or `uv run apply-sathi install-service` to start
   it at login (launchd; it always runs the active profile). Stop it with
   `uv run apply-sathi uninstall-service`.

## Freshers and early-career

apply-sathi also works with 0-2 years of experience.

- **Search.** On Naukri, set the Experience filter to your years (0 for a fresher) before
  you copy the search URL. In `profiles/<id>/config/search.yaml`, set
  `filters.min_seniority: any`.
  While you have under 2 years, titles such as Senior, Lead, Architect or Manager are
  skipped.
- **Internships.** Add `internship` to `filters.employment_types`. A job whose title says
  Intern or Internship counts as an internship, even when Naukri marks it Full Time. Set
  `filters.internship_stipend_min_per_month` (rupees a month, for example `10000`) to skip
  internships that pay less, or `0` to include unpaid internships too; without it,
  internships use `salary_lpa.min`. Pay shown per month ("15,000/month") or in rupees a
  year ("70,000-90,000 PA") is read as well as lakhs.
- **Profile.** Set `work_status: fresher`, `current_ctc_lpa: 0` and `active_backlogs`, and
  fill in the `education` block. A graduation entry with degree, stream, passing year and
  score is required. Add post-graduation, diploma, class 12 or class 10 if you have them.
  Keep each `score` on the scale printed on your marksheet (`percent`, `cgpa_10` or
  `cgpa_4`). Add `percentage` only if your marksheet or university prints one; the bot never
  converts CGPA to a percentage. `config/profile.example.yaml` has a commented example.
- **Eligibility.** When a job states a batch, a marks cutoff, a backlog limit or a gap limit
  that you do not meet, it is skipped. Degree rules, service bonds and anything unclear
  show as `Check:` lines on the approval card. These `Check:` lines, and a fee skip found
  by Claude, apply to experienced users too.
- **Questions for you.** Once `education` is filled in, a marks, percentage or CGPA
  question that no rule can answer, and a passing-year, degree or stream question with an
  unclear level, come to you on Telegram. Once `active_backlogs` is filled in, a backlog
  question that does not ask only about active ones, such as a plain "any backlogs?" or
  one that mixes active and past backlogs, comes to you too. This holds for any work
  status.
- **Always your call.** Service bond or agreement questions, and declarations such as
  "I declare", "I certify", "I agree" or "I consent", always come to you on Telegram, for
  every user. A declaration is found in the question text or in an answer option written
  as a declaration sentence. A plain "I agree" option on a preference question, such as
  shifts, is not one. Your reply is never saved for next time.
- **Scams.** Naukri never charges you to apply for a job. A job is skipped before any
  Claude call when one sentence of its description names a registration, training,
  joining, processing, kit or interview-slot fee or charge, a security or refundable
  deposit, or "pay ... to apply", and the same sentence shows that you pay: an amount
  such as "Rs. 500", "₹5,000" or "INR 2000", or a word such as candidate, applicant, you,
  your, pay, payable, paid or collected. A fee phrase without that, such as "payment
  processing fees for merchants", is left to Claude's fee check, which skips the job if
  the description asks you to pay. A sentence that says there is no fee ("no registration
  fee") does not skip the job. If Claude's check still sees a fee mentioned in such a
  sentence, the card shows `Fee: job mentions a fee; see the job page`, so read the job
  page. A fake interview may ask for a face scan, bank details or an OTP: never share
  them.

### Experience gap (all users)

`filters.max_experience_gap_years` in `profiles/<id>/config/search.yaml` (default 1) skips a
job whose minimum experience is more than your `total_experience_years` plus that gap. This applies
to experienced users too: with 5 years, a job asking for 7+ is skipped. Set it to `-1` to
turn it off.

## Internshala

Turn it on in this order: `login` and `inspect` only accept an enabled portal, and they
refuse to start while the bot runs.

1. Stop the bot: `uv run apply-sathi uninstall-service`, or Ctrl-C in the terminal running
   `uv run apply-sathi run`.
2. Set `portals.internshala.enabled: true` and add `search_urls` (see **Search links**).
3. `uv run apply-sathi login internshala --profile <id>` (see **Login**).
4. `uv run apply-sathi inspect internshala --profile <id>` (see **Inspect**).
5. Start it again: `uv run apply-sathi install-service`, or `uv run apply-sathi run` in a
   terminal.

- **Search links.** In `profiles/<id>/config/search.yaml`, set `portals.internshala.enabled:
  true` and paste listing links into `search_urls`. Each link must be on internshala.com,
  sit under `/internships/`, `/jobs/` or `/fresher-jobs/`, and have no `?…` part: Internshala
  puts filters in the path, like `/stipend-10000/`. Internshala's Mumbai listing can also
  include nearby areas such as Navi Mumbai and Thane; work from home needs its own link. A link Internshala sends to a different listing
  gives no jobs and logs a warning.
- **Login.** `uv run apply-sathi login internshala --profile <id>`, then sign in by hand.
  The bot never fills in the login form or a captcha.
- **Inspect.** `uv run apply-sathi inspect internshala --profile <id>` checks the listing and
  job pages. If the first job is an easy apply, it also opens the form, counts its fields and
  leaves the page without submitting; otherwise it reports the form as not checked.
- **Applying.** Only jobs with an Apply now button are applied to; jobs with another kind of
  apply are listed in the daily summary, and PRO-locked jobs are skipped. The bot clicks Apply
  now, then Proceed to application on your Internshala resume page (it changes nothing there),
  and fills in the application form. Internshala sends the resume from your Internshala
  profile, so keep it up to date there.
- **Cover letters.** Claude writes a cover letter for each job from your profile facts. It
  is never saved for reuse.
- **Unpaid.** An internship that says "Unpaid" counts as zero pay, so it is skipped unless
  `filters.internship_stipend_min_per_month` is `0`.

## Daily use

- Tap **Approve** or **Skip** on each job. Unanswered requests expire after 48 hours
  (`limits.approval_expiry_hours`).
- When a question needs you, reply to the message (or tap **Use suggested**).
- `uv run apply-sathi status` shows today's progress for the active profile.
- A daily summary arrives at `schedule.digest_time`.

## Multiple people on one Mac

Each person gets their own profile: their own config, resume, job history, Chrome login and
Telegram link under `profiles/<id>/` (a real folder, not a symlink). Their secrets live in
macOS Keychain under the service `apply-sathi/<id>`; deleting the folder does not remove
them. The bot runs for **one profile at a time** — the active one. Only one bot runs on the
machine at once: `run`, `dry-run`, `login`, `inspect` and `telegram link` refuse to start
while another of them is running.

Add a person:

1. `uv run apply-sathi profile create <id>`
2. Fill in `profiles/<id>/config/profile.yaml` and `search.yaml`; put their resume where
   `resume_path` points. Add a 3-day posting-age filter to their search links, since their
   profile may not run every day.
3. They create their own Telegram bot with @BotFather, then:
   `uv run apply-sathi secrets set telegram --profile <id>` and
   `uv run apply-sathi telegram link --profile <id>` (they send any message to their bot, then confirm the link in the terminal).
4. `uv run apply-sathi login --profile <id>` — **they** type their own portal password and
   OTP in the Chrome window. apply-sathi never stores passwords.
5. `uv run apply-sathi check --profile <id>` must say "Ready to run."

Switch: `uv run apply-sathi profile use <id>`. It first checks the new profile is ready, and
refuses while a `run` started in a terminal is still going. It shows what the previous
profile still has waiting and asks first. If the background service is installed, it
restarts for the new profile; if that restart fails, it tells you to run
`uv run apply-sathi install-service`. `uv run apply-sathi profile list` shows every profile,
whether its config is filled in and Telegram linked, and its queue.

`install-service` and `uninstall-service` take no `--profile`: the service always runs the
active profile.

While a profile is not active:
- Approved jobs wait and are applied on its next turn.
- Cards waiting for approval still expire after `approval_expiry_hours` (48 h by default),
  and Telegram keeps button taps for only 24 h — approve on that profile's own day.

Only use a profile for someone who has agreed to it and logs in themselves. Job portals'
terms usually forbid sharing a login; any risk falls on that person's account.

## When it pauses

apply-sathi pauses and tells you on Telegram when the portal shows a captcha or OTP, when
you are logged out, when Claude's credential fails, or after 3 failed applications in a row.

1. Fix the cause in the apply-sathi Chrome window (solve the check or log in again).
2. Run `uv run apply-sathi resume` (add `--profile <id>` for a profile that is not active).

If Claude Code reports it is not logged in, run `claude` and `/login` again, then
`uv run apply-sathi resume`.

If applications keep failing, the portal's page layout probably changed. Run
`uv run apply-sathi inspect <portal>` (stop the service first) and update the selectors in
`src/apply_sathi/portals/<portal>.py`; HTML snapshots are saved in
`profiles/<id>/data/snapshots/`.

## Files and privacy

All personal data lives under `profiles/` (gitignored). Only the example files in `config/`
are tracked. Secrets live in macOS Keychain, never in files.

| Path | Contents |
|---|---|
| `profiles/active` | which profile the bot runs |
| `profiles/<id>/config/` | that person's `profile.yaml` and `search.yaml` (owner-only, 0600) |
| `profiles/<id>/data/apply-sathi.db` | jobs, decisions, answers you gave (owner-only, 0600) |
| `profiles/<id>/data/browser-profile/` | the dedicated Chrome profile with the portal login (0700) |
| `profiles/<id>/data/logs/` | logs with secrets redacted (0700); failure screenshots in `data/logs/screenshots/` are kept 30 days |
| `profiles/<id>/data/snapshots/` | HTML snapshots saved by `inspect` (0700) |
| macOS Keychain, service `apply-sathi/<id>` | that profile's Telegram token, plus the Anthropic API key only when `claude.backend` is `anthropic_api` |

Job descriptions are untrusted input. Claude never gets tools, files or a browser; its
output is validated in code, and answers may only use facts from your profile.

## Development

```bash
uv run pytest
uv run ruff format && uv run ruff check
```

Tests never call Naukri, Internshala, Claude or Telegram.

## License

Apache-2.0. See [LICENSE](LICENSE). Provided "as is", without warranty. You are responsible for how you use it and for following the job portal's terms.
