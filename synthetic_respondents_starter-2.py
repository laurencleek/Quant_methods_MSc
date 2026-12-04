"""
Synthetic respondents: starter script (Python)
Methods in Political Science, Quantitative Track, Assignment 2, Option C
(metric dependent variable, e.g. a 0-10 scale)

What this script does
  1. Loads your benchmark survey data (a CSV file)
  2. Draws a random sample of respondents
  3. Turns each respondent's predictor values into a text persona
  4. Asks an LLM to answer your dependent-variable item as that persona
  5. Parses the answers and saves them to a CSV, plus a metadata file
     documenting the model, settings and prompt (needed for your appendix)
  6. Merges the synthetic answers with the real survey answers and
     compares them (distributions, agreement, subgroups, regression)

Works with any provider that offers an OpenAI-compatible "chat completions"
endpoint: OpenAI itself, many other commercial providers (check their docs),
and local models via Ollama or LM Studio.

How to use it
  - First do the one-time setup in section 0 below: Python packages, and
    EITHER an API key (B, for OpenAI or OpenRouter) OR a local model via
    Ollama (C).
  - Run it first as is with DRY_RUN = True. It uses example_data.csv
    (fake data), prints a few prompts and calls no LLM.
  - Then edit every block marked EDIT for your own dataset and question.
  - Set DRY_RUN = False and run it for real.
  - If the run stops halfway (network error, rate limit), just run it
    again: respondents that already have an answer are skipped.

Requirements: Python 3.10 or newer,
              pip install pandas requests python-dotenv statsmodels matplotlib
              (see section 0A)
"""

# =============================================================================
# 0. ONE-TIME SETUP (read this once; nothing to edit here)
# =============================================================================
#
# --- A. Python, packages and project folder -----------------------------------
# 1. Check your Python version in a terminal: python3 --version
#    (on Windows: python --version). You need 3.10 or newer.
# 2. Put this script and your data CSV together in one folder. Open that
#    folder in a terminal (VS Code: File > Open Folder, then
#    Terminal > New Terminal) and create a virtual environment with the
#    packages, once:
#      python3 -m venv .venv               (Windows: python -m venv .venv)
#      source .venv/bin/activate           (Windows: .venv\Scripts\activate)
#      pip install pandas requests python-dotenv statsmodels matplotlib
#    In VS Code, select this .venv as the interpreter: Cmd/Ctrl+Shift+P >
#    "Python: Select Interpreter". Each time you open a new terminal, activate
#    it again with the `source` (or Windows) line above.
# 3. Run the script from that folder, so that DATA_PATH is found:
#      python synthetic_respondents_starter.py
#
# --- B. Commercial API (OpenAI etc.): keep your API key secret ----------------
# Skip this if you use Ollama (C). An API key works like a password linked
# to your payment details: anyone who has it can run up costs on your
# account. So NEVER paste it into this script, a chat or an email, and
# NEVER commit it to git/GitHub or include it in what you hand in.
# The script reads the key from an environment variable called LLM_API_KEY.
#
# 1. Create a key on your provider's website (OpenAI: platform.openai.com >
#    API keys). A ChatGPT subscription does NOT include API access: you add
#    prepaid credit on the API platform separately. Set a low budget limit
#    there. 300 short calls to a small model usually cost well under 1 euro.
# 2. In the same folder as this script, create a plain-text file called
#    .env (a leading dot and no extension) with this one line (no quotes,
#    no spaces around the =):
#      LLM_API_KEY=sk-...your-key...
#    The script loads it automatically (python-dotenv, see the code below
#    the imports). On Windows, check that Notepad did not save it as
#    ".env.txt": choose "Save as type: All files", or create it in VS Code.
# 3. If you use git: git-ignore the key file BEFORE your first commit. Open
#    (or create) the plain-text file .gitignore in your project folder and
#    add these lines:
#      .env
#      .venv/
#    Then run `git status` in the terminal: .env must NOT be listed.
#    Files starting with a dot are hidden. Show them with Cmd+Shift+. in the
#    Mac Finder, or View > Show > Hidden items in Windows File Explorer.
# 4. Check, without printing the key (should print True):
#      python -c "import dotenv, os; dotenv.load_dotenv(); print('LLM_API_KEY' in os.environ)"
#    Alternative to a .env file: set the variable in the terminal before
#    running the script. This lasts only until you close that terminal:
#      export LLM_API_KEY="sk-..."         (macOS/Linux)
#      $env:LLM_API_KEY = "sk-..."         (Windows PowerShell)
# If a key ever leaks (committed, emailed, shared), delete it on the
# provider's website straight away and create a new one. Removing the file
# from git afterwards is NOT enough: it stays in the git history.
#
# --- B2. OpenRouter: many models through one key ------------------------------
# OpenRouter (https://openrouter.ai) is a gateway: one account and one key give
# access to hundreds of models (OpenAI, Anthropic, Google, and open-weight
# models such as Llama, Qwen and Mistral). The code is the same as for OpenAI.
# 1. Make an account and buy a SMALL amount of credit (5-10 dollars is plenty).
#    OpenRouter charges a fee on each credit purchase (check its FAQ), so one
#    small top-up is cheaper than many tiny ones. Leave auto top-up OFF.
# 2. Create a key at https://openrouter.ai/settings/keys and give it a CREDIT
#    LIMIT (e.g. 2 dollars). When the limit is reached the key simply stops
#    working: no surprise bills.
# 3. In https://openrouter.ai/settings/privacy, turn off providers that may
#    train on your prompts. The script also asks for this per request.
# 4. Store the key in .env as LLM_API_KEY, exactly as in steps 2-4 of
#    section B above.
# 5. Pick a model at https://openrouter.ai/models and copy its full ID, e.g.
#    "openai/gpt-4o-mini" or "meta-llama/llama-3.1-8b-instruct". Check its
#    price per million input/output tokens before you run.
#    Models ending in ":free" cost nothing but have low daily request limits:
#    300 personas may not fit in one day.
#    Many ":free" models log or train on prompts, so with the privacy
#    settings of step 3 they are often unavailable (HTTP 404, see below).
# For reproducibility: the same model ID can be served by different providers
# (sometimes with different quantisation). Report the model ID and the date,
# and check which provider served your calls on the Activity page.
#
# --- C. Free local model with Ollama -------------------------------------------
# Ollama runs open-weight models on your own computer: no key, no costs,
# nothing leaves your laptop. It is slower than a commercial API, and small
# models follow instructions less well. Mention this in your paper.
# 1. Download and install Ollama from https://ollama.com/download (macOS,
#    Windows, Linux). After installing, it runs in the background (llama
#    icon in the Mac menu bar or the Windows system tray).
# 2. In a terminal, download a model:
#      ollama pull llama3.1    # about 5 GB, needs 8 GB of RAM or more
#      ollama pull llama3.2    # about 2 GB, for laptops with less memory
#    Other models: https://ollama.com/library
# 3. Test it:
#      ollama run llama3.1 "Reply with a single number: 2 + 2"
#    Then run `ollama list` and write down the exact name, tag and ID of the
#    model (e.g. llama3.1:latest) for your appendix.
# 4. In section 1 below, set PROVIDER = "ollama" and, in the ollama block,
#    set MODEL to the model you pulled. You can set PAUSE_SECONDS = 0:
#    there are no rate limits locally.
# Ollama must be running while the script runs. "Connection refused" or
# "Failed to establish a new connection" means it is not: open the Ollama
# app, or run `ollama serve` in a terminal and leave that window open.
#
# --- D. Common errors -----------------------------------------------------------
#   "No API key found"     -> the check in B4 prints False: fix the .env file
#   HTTP 401               -> the key is wrong, has a typo or was deleted
#   HTTP 429               -> too many requests (raise PAUSE_SECONDS) or no
#                             credit left on your account
#   HTTP 404               -> wrong MODEL name, or (Ollama) model not pulled,
#                             or (OpenRouter) no provider of this model meets
#                             your privacy settings: pick another model
#   HTTP 402 / 403         -> (OpenRouter) no credit left, or the key's credit
#                             limit is reached: that is the limit doing its job
#   On HTTP 400-404 the script stops at once. Answers so far are saved: fix
#   the problem and run again, and it carries on where it stopped.
#   ModuleNotFoundError    -> .venv not activated or not selected, see A2
#   FileNotFoundError      -> not running from the script's folder, or wrong
#                             DATA_PATH, see A3
# =============================================================================

import json
import os
import re
import time
from datetime import datetime, timezone

import matplotlib
import pandas as pd
import requests
import statsmodels.formula.api as smf
from scipy import stats

matplotlib.use("Agg")              # save charts to a file, no window needed
import matplotlib.pyplot as plt    # noqa: E402

# Load LLM_API_KEY from a .env file next to this script, if there is one
# (see section 0B). Without python-dotenv, set the key in the terminal.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# =============================================================================
# 1. SETTINGS (EDIT)
# =============================================================================

DATA_PATH = "example_data.csv"     # your benchmark data (cleaned, see below)
ID_VAR = "idno"                    # unique respondent ID column
N_SAMPLE = 300                     # at least 300 for the assignment
SEED = 2026                        # keep fixed so your sample is reproducible


DRY_RUN = False                     # True = print prompts, do not call the LLM

# --- Model and provider ------------------------------------------------------
# "openai"     = commercial API, needs a key (section 0B)
# "openrouter" = many models through one key, with spending caps (section 0B2)
# "ollama"     = free local model on your own computer (section 0C)
PROVIDER = "ollama"

if PROVIDER == "openai":
    BASE_URL = "https://api.openai.com/v1"
    MODEL = "gpt-4o-mini"          # write down the exact model name you use
    API_KEY = os.environ.get("LLM_API_KEY", "")  # from .env, see section 0B
elif PROVIDER == "openrouter":
    BASE_URL = "https://openrouter.ai/api/v1"
    MODEL = "openai/gpt-4o-mini"   # full model ID from openrouter.ai/models
    API_KEY = os.environ.get("LLM_API_KEY", "")  # from .env, see section 0B2
elif PROVIDER == "ollama":
    BASE_URL = "http://localhost:11434/v1"
    MODEL = "llama3.1"             # a model you pulled, see `ollama list`
    API_KEY = "ollama"             # any non-empty string works for Ollama
else:
    raise SystemExit('PROVIDER must be "openai", "openrouter" or "ollama".')
# Another provider with an OpenAI-compatible endpoint? Put its BASE_URL and
# MODEL (see its documentation) in the "openai" block.

TEMPERATURE = 1.0                  # report this; vary it in the robustness check
PAUSE_SECONDS = 0.5                # pause between calls to avoid rate limits

# =============================================================================
# 2. THE SURVEY QUESTION (EDIT)
# Use the original question wording and answer scale from the questionnaire.
# You may drop interviewer-only phrasing (e.g. "using this card") and fill in
# placeholders such as [country]; report any such changes.
# =============================================================================

QUESTION = (
    "Please tell me on a score of 0-10 how much you personally trust "
    "the parliament of your country. 0 means you do not trust it at all, "
    "and 10 means you have complete trust."
)

# The answer scale, as in the questionnaire.
SCALE_MIN, SCALE_MAX = 0, 10
MIN_LABEL = "No trust at all"
MAX_LABEL = "Complete trust"

# --- Robustness check ---------------------------------------------------------
# Main run: PROMPT_VERSION = "A", ROBUSTNESS_N = None.
# Robustness run: set PROMPT_VERSION = "B" (reworded prompt, see section 3)
# OR change TEMPERATURE, and set ROBUSTNESS_N = 100. Thanks to the fixed SEED,
# this re-asks the first 100 personas of your main sample. Results go to a
# separate file, so you can merge on the ID and count how many answers changed.
PROMPT_VERSION = "A"
ROBUSTNESS_N = None

# One output file per model, prompt version and temperature, so runs never mix.
MODEL_TAG = re.sub(r"[^A-Za-z0-9.-]", "-", MODEL)
OUTPUT_PATH = (f"synthetic_answers_{MODEL_TAG}_prompt{PROMPT_VERSION}"
               f"_temp{TEMPERATURE}.csv")
METADATA_PATH = OUTPUT_PATH.replace(".csv", "_metadata.json")

# =============================================================================
# 3. PERSONAS AND PROMPTS (EDIT)
# Recode missing-value codes (e.g. 77, 88, 99 in the ESS) to empty/NA
# BEFORE running this script. Missing values are simply left out of the persona.
# Do NOT include your dependent variable or closely related items.
# =============================================================================

GENDER = {1: "a man", 2: "a woman"}
DOMICILE = {
    1: "a big city",
    2: "the suburbs or outskirts of a big city",
    3: "a town or small city",
    4: "a country village",
    5: "a farm or home in the countryside",
}
COUNTRY = {"NL": "the Netherlands", "DE": "Germany", "PL": "Poland",
           "FR": "France", "IT": "Italy"}


def has(value):
    return value is not None and not pd.isna(value)


def build_persona(row):
    """Turn one respondent (a row of the data frame) into a text persona."""
    parts = []

    if has(row.get("agea")) and has(row.get("gndr")):
        parts.append(f"You are {GENDER[int(row['gndr'])]} aged {int(row['agea'])}.")
    if has(row.get("cntry")):
        country = COUNTRY.get(row["cntry"], row["cntry"])
        if has(row.get("domicil")):
            parts.append(f"You live in {DOMICILE[int(row['domicil'])]} in {country}.")
        else:
            parts.append(f"You live in {country}.")
    if has(row.get("eduyrs")):
        parts.append(f"You completed {int(row['eduyrs'])} years of full-time education.")
    if has(row.get("lrscale")):
        parts.append(
            "On a scale from 0 (left) to 10 (right), you place yourself "
            f"politically at {int(row['lrscale'])}."
        )

    return " ".join(parts)


def build_messages(persona):
    """The full prompt sent to the model. Report this template in your appendix."""
    options = (f"Answer on a scale from {SCALE_MIN} ({MIN_LABEL}) "
               f"to {SCALE_MAX} ({MAX_LABEL}).")

    if PROMPT_VERSION == "A":
        system = (
            f"{persona} You are taking part in a survey. Answer the question "
            "as this person would."
        )
        user = (
            f"{QUESTION}\n\n{options}\n\n"
            "Reply with a single number only."
        )
    else:  # PROMPT_VERSION == "B": reworded prompt for the robustness check
        system = (
            "Imagine you are the following person. "
            f"{persona} Respond to the survey question the way they would."
        )
        user = (
            f"Survey question: {QUESTION}\n\n{options}\n\n"
            "Give only the number you choose."
        )

    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]

# =============================================================================
# 4. CALLING THE MODEL AND PARSING ANSWERS (usually no need to edit)
# =============================================================================


# HTTP errors that retrying cannot fix (bad request, key, credit, model):
# stop the run instead of waiting and failing again for every respondent.
FATAL_STATUS = {400, 401, 402, 403, 404}

# OpenRouter: which providers actually served the calls (saved in metadata)
SERVED_BY = set()


def ask_llm(messages, max_retries=5):
    """Send one request; retry with increasing waits if something goes wrong."""
    url = BASE_URL.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {API_KEY}",
               "Content-Type": "application/json"}
    payload = {"model": MODEL, "messages": messages,
               "temperature": TEMPERATURE, "max_tokens": 10}
    if PROVIDER == "openrouter":
        # Only route to providers that do not train on your prompts
        payload["provider"] = {"data_collection": "deny"}

    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            if r.status_code == 200:
                data = r.json()
                if data.get("provider"):
                    SERVED_BY.add(data["provider"])
                return data["choices"][0]["message"]["content"]
            print(f"  HTTP {r.status_code}: {r.text[:200]}")
            if r.status_code in FATAL_STATUS:
                raise SystemExit(
                    f"Stopped: HTTP {r.status_code} will not go away by retrying. "
                    "See 'Common errors' in section 0D. Answers so far are saved; "
                    "run again after fixing it and the script resumes.")
        except requests.RequestException as e:
            print(f"  Request failed: {e}")
        wait = 2 ** attempt
        print(f"  Retrying in {wait}s...")
        time.sleep(wait)
    return None


def check_openrouter_credit():
    """OpenRouter only: show how much credit this key has left before a real run."""
    try:
        r = requests.get(BASE_URL.rstrip("/") + "/key",
                         headers={"Authorization": f"Bearer {API_KEY}"}, timeout=30)
        r.raise_for_status()
        d = r.json()["data"]
    except (requests.RequestException, KeyError, ValueError):
        print("Could not check OpenRouter credit (is the key correct?).")
        return
    limit = d.get("limit")
    remaining = d.get("limit_remaining")
    print(f"OpenRouter key: used {d.get('usage', 0):.4f} so far; "
          f"credit limit {'NONE SET (set one!)' if limit is None else limit}; "
          f"remaining {'unlimited' if remaining is None else remaining}.")


def parse_answer(raw):
    """Map the model's raw reply to a number on the scale (or None)."""
    if raw is None:
        return None
    # Take the first whole number in the reply, e.g. "7", "7." or "Answer: 7"
    for number in re.findall(r"\d+", raw):
        if SCALE_MIN <= int(number) <= SCALE_MAX:
            return int(number)
    return None


# =============================================================================
# 5. RUN
# =============================================================================


def main():
    data = pd.read_csv(DATA_PATH)
    n = min(N_SAMPLE, len(data))
    sample = data.sample(n=n, random_state=SEED)
    if ROBUSTNESS_N:
        sample = sample.head(ROBUSTNESS_N)
        n = len(sample)
    print(f"Sampled {n} of {len(data)} respondents. Output: {OUTPUT_PATH}")

    if DRY_RUN:
        for _, row in sample.head(3).iterrows():
            print("\n--- Respondent", row[ID_VAR], "---")
            for m in build_messages(build_persona(row)):
                print(f"[{m['role']}] {m['content']}")
        print("\nTest of parse_answer():",
              {s: parse_answer(s) for s in ["7", "3.", "Answer: 10", "15", "No idea"]})
        print("\nDRY_RUN is True: no LLM calls made. Set DRY_RUN = False to run.")
        return

    if not API_KEY:
        raise SystemExit("No API key found. Put LLM_API_KEY in a .env file "
                         "(see section 0B), or use Ollama (section 0C).")

    if PROVIDER == "openrouter":
        check_openrouter_credit()

    # Resume: skip respondents already answered in an earlier run
    done = set()
    if os.path.exists(OUTPUT_PATH):
        done = set(pd.read_csv(OUTPUT_PATH)[ID_VAR])
        print(f"Resuming: {len(done)} respondents already done.")

    for i, (_, row) in enumerate(sample.iterrows(), start=1):
        if row[ID_VAR] in done:
            continue
        persona = build_persona(row)
        raw = ask_llm(build_messages(persona))
        result = pd.DataFrame([{
            ID_VAR: row[ID_VAR],
            "persona": persona,
            "raw_answer": raw,
            "dv_synthetic": parse_answer(raw),
            "prompt_version": PROMPT_VERSION,
        }])
        result.to_csv(OUTPUT_PATH, mode="a", index=False,
                      header=not os.path.exists(OUTPUT_PATH))
        print(f"[{i}/{n}] {row[ID_VAR]}: {raw!r}")
        time.sleep(PAUSE_SECONDS)

    out = pd.read_csv(OUTPUT_PATH)
    unparsed = int(out["dv_synthetic"].isna().sum())
    print(f"\nDone. {len(out)} answers saved, {unparsed} could not be parsed.")
    print("Check the raw_answer column for unparsed cases and report how you handled them.")
    print("Section 6 below now compares these answers with the real ones.")

    metadata = {
        "date_generated": datetime.now(timezone.utc).isoformat(),
        "provider": PROVIDER,
        "base_url": BASE_URL,
        "model": MODEL,
        # OpenRouter only: providers that served the calls of this run
        "served_by": sorted(SERVED_BY) or None,
        "temperature": TEMPERATURE,
        "prompt_version": PROMPT_VERSION,
        "prompt_example": build_messages("<PERSONA>"),
        "n_sample": n,
        "robustness_n": ROBUSTNESS_N,
        "seed": SEED,
        "n_unparsed": unparsed,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {METADATA_PATH}.")


# =============================================================================
# 6. COMPARE SYNTHETIC AND REAL ANSWERS (EDIT the three settings below)
# Merges the synthetic answers with your benchmark data on ID_VAR and
# compares them. Runs whenever OUTPUT_PATH exists, so you can also re-run
# just this section after a (resumed) run.
# =============================================================================

DV_VAR = "trstprl"     # the REAL answer to your DV item in the benchmark data
GROUP_VAR = "cntry"    # variable for the subgroup comparison
# Right-hand side of your regression model (use the same predictors as in
# the personas; C() for categorical variables)
MODEL_RHS = "agea + C(gndr) + eduyrs + lrscale + C(cntry)"


def compare():
    if not os.path.exists(OUTPUT_PATH):
        print(f"\nNo synthetic answers yet ({OUTPUT_PATH}): skipping section 6.")
        return

    data = pd.read_csv(DATA_PATH)
    synth = pd.read_csv(OUTPUT_PATH)[[ID_VAR, "dv_synthetic"]]
    merged = data.merge(synth, on=ID_VAR, how="inner")
    merged["dv_real"] = merged[DV_VAR]
    # Compare only respondents with both a real and a synthetic answer
    both = merged.dropna(subset=["dv_real", "dv_synthetic"])
    real, synthetic = both["dv_real"], both["dv_synthetic"]
    print(f"\n=== 6. Comparison: {len(both)} respondents with a real and "
          "a synthetic answer ===")

    # --- 6a. Descriptives and the difference in means -------------------------
    print("\n-- 6a. Descriptives --")
    print(both[["dv_real", "dv_synthetic"]].describe().T.round(2))
    diff = synthetic - real
    t = stats.ttest_rel(synthetic, real)
    margin = stats.t.ppf(0.975, len(diff) - 1) * diff.std() / len(diff) ** 0.5
    print(f"Mean difference (synthetic - real): {diff.mean():.2f}, 95% CI "
          f"[{diff.mean() - margin:.2f}, {diff.mean() + margin:.2f}], "
          f"paired t-test p = {t.pvalue:.3f}")
    print(f"SD ratio (synthetic / real): {synthetic.std() / real.std():.2f} "
          "(below 1 = synthetic answers vary less)")

    # --- 6b. Distribution of answers (% per scale point) ----------------------
    scale_points = range(SCALE_MIN, SCALE_MAX + 1)
    dist_pct = pd.DataFrame({
        "real": real.round().astype(int).value_counts(normalize=True),
        "synthetic": synthetic.astype(int).value_counts(normalize=True),
    }).reindex(scale_points).fillna(0) * 100
    print("\n-- 6b. Distribution (% of respondents per answer) --")
    print(dist_pct.T.round(1))

    # --- 6c. Individual-level agreement ---------------------------------------
    # Does the model get each respondent right, not just the average?
    print("\n-- 6c. Individual-level agreement --")
    print(f"Correlation real vs synthetic: r = {real.corr(synthetic):.2f}")
    print(f"Mean absolute error: {diff.abs().mean():.2f} scale points")
    print(f"Exact match: {100 * (diff == 0).mean():.0f}%, "
          f"within 1 point: {100 * (diff.abs() <= 1).mean():.0f}%")

    # --- 6d. Subgroup means ---------------------------------------------------
    sub = both.groupby(GROUP_VAR).agg(n=("dv_real", "size"),
                                      real=("dv_real", "mean"),
                                      synthetic=("dv_synthetic", "mean"))
    sub["difference"] = sub["synthetic"] - sub["real"]
    print(f"\n-- 6d. Mean answer by {GROUP_VAR} --")
    print(sub.round(2))

    # --- 6e. Same regression model on real and synthetic answers --------------
    # Do the synthetic answers lead to the same substantive conclusions?
    fit_real = smf.ols(f"dv_real ~ {MODEL_RHS}", data=both).fit()
    fit_synth = smf.ols(f"dv_synthetic ~ {MODEL_RHS}", data=both).fit()
    coefs = pd.DataFrame({"real_b": fit_real.params, "real_se": fit_real.bse,
                          "synth_b": fit_synth.params,
                          "synth_se": fit_synth.bse})
    print("\n-- 6e. OLS coefficients (b) and standard errors (se) --")
    print(coefs.round(3))
    slopes = coefs.drop(index="Intercept")
    same_sign = (slopes["real_b"] > 0) == (slopes["synth_b"] > 0)
    print(f"Same sign: {same_sign.sum()} of {len(slopes)} coefficients. "
          f"R-squared: real {fit_real.rsquared:.2f}, "
          f"synthetic {fit_synth.rsquared:.2f}")

    # --- 6f. Save the merged data and a comparison chart ----------------------
    merged_path = OUTPUT_PATH.replace(".csv", "_merged.csv")
    merged.to_csv(merged_path, index=False)
    plot_path = OUTPUT_PATH.replace(".csv", "_comparison.png")
    ax = dist_pct.plot.bar(color=["dimgrey", "steelblue"], figsize=(9, 5),
                           rot=0)
    ax.legend(["Real", f"Synthetic: {MODEL}"], frameon=False)
    ax.set(xlabel="Answer", ylabel="% of respondents",
           title="Real vs synthetic answers")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=100)
    plt.close()
    print(f"\nMerged data saved to {merged_path}, chart to {plot_path}.")


if __name__ == "__main__":
    main()
    compare()