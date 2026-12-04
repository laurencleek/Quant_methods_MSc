# =============================================================================
# Synthetic respondents: starter script (R)
# Methods in Political Science, Quantitative Track, Assignment 2, Option C
# (metric dependent variable, e.g. a 0-10 scale)
#
# What this script does
#   1. Loads your benchmark survey data (a CSV file)
#   2. Draws a random sample of respondents
#   3. Turns each respondent's predictor values into a text persona
#   4. Asks an LLM to answer your dependent-variable item as that persona
#   5. Parses the answers and saves them to a CSV, plus a metadata file
#      documenting the model, settings and prompt (needed for your appendix)
#   6. Merges the synthetic answers with the real survey answers and
#      compares them (distributions, agreement, subgroups, regression)
#
# Works with any provider that offers an OpenAI-compatible "chat completions"
# endpoint: OpenAI itself, many other commercial providers (check their docs),
# and local models via Ollama or LM Studio.
#
# How to use it
#   - First do the one-time setup in section 0 below: packages, working
#     directory, and EITHER an API key (B, for OpenAI or OpenRouter) OR a
#     local model via Ollama (C).
#   - Run it first as is with DRY_RUN <- TRUE. It uses example_data.csv
#     (fake data), prints a few prompts and calls no LLM.
#   - Then edit every block marked EDIT for your own dataset and question.
#   - Set DRY_RUN <- FALSE and run it for real.
#   - If the run stops halfway (network error, rate limit), just run it
#     again: respondents that already have an answer are skipped.
#
# Requirements: R 4.1 or newer, packages httr2 and jsonlite (see section 0A)
# =============================================================================

# =============================================================================
# 0. ONE-TIME SETUP (read this once; nothing to edit here)
# =============================================================================
#
# --- A. Packages and working directory ----------------------------------------
# 1. Check your R version with R.version.string (you need 4.1 or newer),
#    then install the packages once:
#      install.packages(c("httr2", "jsonlite", "usethis"))
# 2. Put this script and your data CSV together in one folder.
# 3. Make that folder your working directory. Easiest: in RStudio choose
#    File > New Project > Existing Directory and pick the folder. Opening
#    the .Rproj file then always starts R in that folder (and R reads a
#    .Renviron file there, see B). Otherwise use
#    Session > Set Working Directory > To Source File Location.
#    Check: getwd() shows the folder and file.exists(DATA_PATH) is TRUE.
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
# 2. Store the key in a file called .Renviron (with the leading dot). R reads
#    this file automatically when it starts. Two options:
#      (a) Recommended: your personal .Renviron in your home folder. It lives
#          outside all your projects, so it can never end up in git:
#            usethis::edit_r_environ()
#      (b) A .Renviron inside the project folder. You MUST git-ignore it
#          (step 3). If this file exists, R reads it instead of (a).
#            usethis::edit_r_environ(scope = "project")
#    In the file that opens, add this one line (no quotes, no spaces around
#    the =), then save. The file must end with an empty line.
#      LLM_API_KEY=sk-...your-key...
# 3. If you use git: git-ignore the key files BEFORE your first commit. Open
#    (or create) the plain-text file .gitignore in your project folder and
#    add these two lines:
#      .Renviron
#      .env
#    Then run `git status` in the Terminal: .Renviron must NOT be listed.
#    Files starting with a dot are hidden. Show them with Cmd+Shift+. in the
#    Mac Finder, or View > Show > Hidden items in Windows File Explorer.
# 4. Restart R (Session > Restart R) and check without printing the key:
#      nchar(Sys.getenv("LLM_API_KEY")) > 0      # should be TRUE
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
# 4. Store the key in .Renviron as LLM_API_KEY, exactly as in steps 2-4 of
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
# 2. Open a terminal (RStudio: Tools > Terminal > New Terminal; or Terminal
#    on a Mac, PowerShell on Windows) and download a model:
#      ollama pull llama3.1    # about 5 GB, needs 8 GB of RAM or more
#      ollama pull llama3.2    # about 2 GB, for laptops with less memory
#    Other models: https://ollama.com/library
# 3. Test it:
#      ollama run llama3.1 "Reply with a single number: 2 + 2"
#    Then run `ollama list` and write down the exact name, tag and ID of the
#    model (e.g. llama3.1:latest) for your appendix.
# 4. In section 1 below, set PROVIDER <- "ollama" and, in the ollama block,
#    set MODEL to the model you pulled. You can set PAUSE_SECONDS <- 0:
#    there are no rate limits locally.
# Ollama must be running while the script runs. "Connection refused" or
# "Couldn't connect to server" means it is not: open the Ollama app, or run
# `ollama serve` in a terminal and leave that window open.
#
# --- D. Common errors -----------------------------------------------------------
#   "No API key found"   -> the check in B4 is FALSE: fix .Renviron, restart R
#   HTTP 401             -> the key is wrong, has a typo or was deleted
#   HTTP 429             -> too many requests (raise PAUSE_SECONDS) or no
#                           credit left on your account
#   HTTP 404             -> wrong MODEL name, or (Ollama) model not pulled yet,
#                           or (OpenRouter) no provider of this model meets
#                           your privacy settings: pick another model
#   HTTP 402 / 403       -> (OpenRouter) no credit left, or the key's credit
#                           limit is reached: that is the limit doing its job
#   On HTTP 400-404 the script stops at once. Answers so far are saved: fix
#   the problem and run again, and it carries on where it stopped.
#   "cannot open file"   -> wrong working directory or DATA_PATH, see A3
# =============================================================================

library(httr2)
library(jsonlite)

# =============================================================================
# 1. SETTINGS (EDIT)
# =============================================================================

DATA_PATH <- "example_data.csv"   # your benchmark data (cleaned, see below)
ID_VAR    <- "idno"               # unique respondent ID column
N_SAMPLE  <- 300                  # at least 300 for the assignment
SEED      <- 2026                 # keep fixed so your sample is reproducible

DRY_RUN <- FALSE                  # TRUE = print prompts, do not call the LLM

# --- Model and provider ------------------------------------------------------
# Also read a .Renviron in the working directory, in case R was started
# elsewhere (see section 0B).
if (file.exists(".Renviron")) readRenviron(".Renviron")

# "openai"     = commercial API, needs a key (section 0B)
# "openrouter" = many models through one key, with spending caps (section 0B2)
# "ollama"     = free local model on your own computer (section 0C)
PROVIDER <- "openai"

if (PROVIDER == "openai") {
  BASE_URL <- "https://api.openai.com/v1"
  MODEL    <- "gpt-4o-mini"       # write down the exact model name you use
  API_KEY  <- Sys.getenv("LLM_API_KEY")  # from .Renviron, see section 0B
} else if (PROVIDER == "openrouter") {
  BASE_URL <- "https://openrouter.ai/api/v1"
  MODEL    <- "openai/gpt-4o-mini"  # full model ID from openrouter.ai/models
  API_KEY  <- Sys.getenv("LLM_API_KEY")  # from .Renviron, see section 0B2
} else if (PROVIDER == "ollama") {
  BASE_URL <- "http://localhost:11434/v1"
  MODEL    <- "llama3.1"          # a model you pulled, see `ollama list`
  API_KEY  <- "ollama"            # any non-empty string works for Ollama
} else {
  stop('PROVIDER must be "openai", "openrouter" or "ollama".')
}
# Another provider with an OpenAI-compatible endpoint? Put its BASE_URL and
# MODEL (see its documentation) in the "openai" block.

TEMPERATURE   <- 1.0              # report this; vary it in the robustness check
PAUSE_SECONDS <- 0.5              # pause between calls to avoid rate limits

# =============================================================================
# 2. THE SURVEY QUESTION (EDIT)
# Use the original question wording and answer scale from the questionnaire.
# You may drop interviewer-only phrasing (e.g. "using this card") and fill in
# placeholders such as [country]; report any such changes.
# =============================================================================

QUESTION <- paste(
  "Please tell me on a score of 0-10 how much you personally trust",
  "the parliament of your country. 0 means you do not trust it at all,",
  "and 10 means you have complete trust."
)

# The answer scale, as in the questionnaire.
SCALE_MIN <- 0
SCALE_MAX <- 10
MIN_LABEL <- "No trust at all"
MAX_LABEL <- "Complete trust"

# --- Robustness check ---------------------------------------------------------
# Main run: PROMPT_VERSION <- "A", ROBUSTNESS_N <- NULL.
# Robustness run: set PROMPT_VERSION <- "B" (reworded prompt, see section 3)
# OR change TEMPERATURE, and set ROBUSTNESS_N <- 100. Thanks to the fixed SEED,
# this re-asks the first 100 personas of your main sample. Results go to a
# separate file, so you can merge on the ID and count how many answers changed.
PROMPT_VERSION <- "A"
ROBUSTNESS_N   <- NULL

# One output file per model, prompt version and temperature, so runs never mix.
OUTPUT_PATH   <- sprintf("synthetic_answers_%s_prompt%s_temp%s.csv",
                         gsub("[^A-Za-z0-9.-]", "-", MODEL),
                         PROMPT_VERSION, format(TEMPERATURE, nsmall = 1))
METADATA_PATH <- sub("\\.csv$", "_metadata.json", OUTPUT_PATH)

# =============================================================================
# 3. PERSONAS AND PROMPTS (EDIT)
# Recode missing-value codes (e.g. 77, 88, 99 in the ESS) to NA
# BEFORE running this script. Missing values are simply left out of the persona.
# Do NOT include your dependent variable or closely related items.
# =============================================================================

GENDER   <- c("1" = "a man", "2" = "a woman")
DOMICILE <- c("1" = "a big city",
              "2" = "the suburbs or outskirts of a big city",
              "3" = "a town or small city",
              "4" = "a country village",
              "5" = "a farm or home in the countryside")
COUNTRY  <- c(NL = "the Netherlands", DE = "Germany", PL = "Poland",
              FR = "France", IT = "Italy")

has <- function(x) length(x) == 1 && !is.na(x) && x != ""

build_persona <- function(row) {
  parts <- character(0)

  if (has(row$agea) && has(row$gndr)) {
    parts <- c(parts, sprintf("You are %s aged %d.",
                              GENDER[as.character(row$gndr)], as.integer(row$agea)))
  }
  if (has(row$cntry)) {
    country <- if (row$cntry %in% names(COUNTRY)) COUNTRY[[row$cntry]] else row$cntry
    if (has(row$domicil)) {
      parts <- c(parts, sprintf("You live in %s in %s.",
                                DOMICILE[as.character(row$domicil)], country))
    } else {
      parts <- c(parts, sprintf("You live in %s.", country))
    }
  }
  if (has(row$eduyrs)) {
    parts <- c(parts, sprintf("You completed %d years of full-time education.",
                              as.integer(row$eduyrs)))
  }
  if (has(row$lrscale)) {
    parts <- c(parts, sprintf(paste(
      "On a scale from 0 (left) to 10 (right), you place yourself",
      "politically at %d."), as.integer(row$lrscale)))
  }

  paste(parts, collapse = " ")
}

# The full prompt sent to the model. Report this template in your appendix.
build_messages <- function(persona) {
  options <- sprintf("Answer on a scale from %d (%s) to %d (%s).",
                     SCALE_MIN, MIN_LABEL, SCALE_MAX, MAX_LABEL)

  if (PROMPT_VERSION == "A") {
    system <- paste(persona, "You are taking part in a survey.",
                    "Answer the question as this person would.")
    user <- paste0(QUESTION, "\n\n", options, "\n\n",
                   "Reply with a single number only.")
  } else {  # PROMPT_VERSION == "B": reworded prompt for the robustness check
    system <- paste("Imagine you are the following person.", persona,
                    "Respond to the survey question the way they would.")
    user <- paste0("Survey question: ", QUESTION, "\n\n",
                   options, "\n\n",
                   "Give only the number you choose.")
  }

  list(list(role = "system", content = system),
       list(role = "user",   content = user))
}

# =============================================================================
# 4. CALLING THE MODEL AND PARSING ANSWERS (usually no need to edit)
# =============================================================================

# HTTP errors that retrying cannot fix (bad request, key, credit, model):
# stop the run instead of waiting and failing again for every respondent.
FATAL_STATUS <- c(400, 401, 402, 403, 404)

# OpenRouter: which providers actually served the calls (saved in metadata)
SERVED_BY <- character(0)

# Send one request; retry with increasing waits if something goes wrong.
ask_llm <- function(messages, max_retries = 5) {
  url <- paste0(sub("/$", "", BASE_URL), "/chat/completions")
  body <- list(model = MODEL, messages = messages,
               temperature = TEMPERATURE, max_tokens = 10)
  # OpenRouter: only route to providers that do not train on your prompts
  if (PROVIDER == "openrouter") body$provider <- list(data_collection = "deny")

  for (attempt in 0:(max_retries - 1)) {
    status <- NA
    result <- tryCatch({
      resp <- request(url) |>
        req_headers(Authorization = paste("Bearer", API_KEY)) |>
        req_body_json(body, auto_unbox = TRUE) |>
        req_timeout(60) |>
        req_error(is_error = function(resp) FALSE) |>
        req_perform()
      status <- resp_status(resp)
      if (status == 200) {
        data <- resp_body_json(resp)
        if (!is.null(data$provider))
          SERVED_BY <<- union(SERVED_BY, data$provider)
        data$choices[[1]]$message$content
      } else {
        message("  HTTP ", status, ": ",
                substr(resp_body_string(resp), 1, 200))
        NULL
      }
    }, error = function(e) {
      message("  Request failed: ", conditionMessage(e))
      NULL
    })
    if (!is.null(result)) return(result)
    if (status %in% FATAL_STATUS) {
      stop("Stopped: HTTP ", status, " will not go away by retrying. ",
           "See 'Common errors' in section 0D. Answers so far are saved; ",
           "run again after fixing it and the script resumes.", call. = FALSE)
    }
    wait <- 2^attempt
    message("  Retrying in ", wait, "s...")
    Sys.sleep(wait)
  }
  NA_character_
}

# OpenRouter only: show how much credit this key has left before a real run.
check_openrouter_credit <- function() {
  info <- tryCatch(
    request(paste0(sub("/$", "", BASE_URL), "/key")) |>
      req_headers(Authorization = paste("Bearer", API_KEY)) |>
      req_perform() |>
      resp_body_json(),
    error = function(e) NULL)
  if (is.null(info)) {
    message("Could not check OpenRouter credit (is the key correct?).")
    return(invisible(NULL))
  }
  d <- info$data
  cat(sprintf("OpenRouter key: used %.4f so far; credit limit %s; remaining %s.\n",
              as.numeric(d$usage),
              if (is.null(d$limit)) "NONE SET (set one!)" else d$limit,
              if (is.null(d$limit_remaining)) "unlimited" else d$limit_remaining))
}

# Map the model's raw reply to a number on the scale (or NA).
parse_answer <- function(raw) {
  if (is.null(raw) || is.na(raw)) return(NA_real_)
  # Take the first whole number in the reply, e.g. "7", "7." or "Answer: 7"
  numbers <- as.integer(regmatches(raw, gregexpr("[0-9]+", raw))[[1]])
  for (number in numbers) {
    if (number >= SCALE_MIN && number <= SCALE_MAX) return(number)
  }
  NA_real_
}

# =============================================================================
# 5. RUN
# =============================================================================

data <- read.csv(DATA_PATH, stringsAsFactors = FALSE)
set.seed(SEED)
n <- min(N_SAMPLE, nrow(data))
sample_df <- data[sample(nrow(data), n), ]
if (!is.null(ROBUSTNESS_N)) {
  sample_df <- head(sample_df, ROBUSTNESS_N)
  n <- nrow(sample_df)
}
cat(sprintf("Sampled %d of %d respondents. Output: %s\n", n, nrow(data), OUTPUT_PATH))

if (DRY_RUN) {
  for (i in seq_len(min(3, n))) {
    row <- sample_df[i, ]
    cat("\n--- Respondent", row[[ID_VAR]], "---\n")
    for (m in build_messages(build_persona(row))) {
      cat(sprintf("[%s] %s\n", m$role, m$content))
    }
  }
  tests <- c("7", "3.", "Answer: 10", "15", "No idea")
  cat("\nTest of parse_answer():\n")
  print(setNames(sapply(tests, parse_answer), tests))
  cat("\nDRY_RUN is TRUE: no LLM calls made. Set DRY_RUN <- FALSE to run.\n")
} else {
  if (API_KEY == "") {
    stop("No API key found. Add LLM_API_KEY to your .Renviron and restart R ",
         "(see section 0B), or use Ollama (section 0C).")
  }

  if (PROVIDER == "openrouter") check_openrouter_credit()

  # Resume: skip respondents already answered in an earlier run
  done <- c()
  if (file.exists(OUTPUT_PATH)) {
    done <- read.csv(OUTPUT_PATH)[[ID_VAR]]
    cat(sprintf("Resuming: %d respondents already done.\n", length(done)))
  }

  for (i in seq_len(n)) {
    row <- sample_df[i, ]
    if (row[[ID_VAR]] %in% done) next
    persona <- build_persona(row)
    raw <- ask_llm(build_messages(persona))
    result <- data.frame(
      id             = row[[ID_VAR]],
      persona        = persona,
      raw_answer     = raw,
      dv_synthetic   = parse_answer(raw),
      prompt_version = PROMPT_VERSION
    )
    names(result)[1] <- ID_VAR
    write.table(result, OUTPUT_PATH, sep = ",", row.names = FALSE,
                append = file.exists(OUTPUT_PATH),
                col.names = !file.exists(OUTPUT_PATH))
    cat(sprintf("[%d/%d] %s: %s\n", i, n, row[[ID_VAR]], raw))
    Sys.sleep(PAUSE_SECONDS)
  }

  out <- read.csv(OUTPUT_PATH)
  unparsed <- sum(is.na(out$dv_synthetic))
  cat(sprintf("\nDone. %d answers saved, %d could not be parsed.\n", nrow(out), unparsed))
  cat("Check the raw_answer column for unparsed cases and report how you handled them.\n")
  cat("Section 6 below now compares these answers with the real ones.\n")

  metadata <- list(
    date_generated = format(Sys.time(), tz = "UTC", usetz = TRUE),
    provider       = PROVIDER,
    base_url       = BASE_URL,
    model          = MODEL,
    # OpenRouter only: providers that served the calls of this run
    served_by      = if (length(SERVED_BY)) I(SERVED_BY) else NULL,
    temperature    = TEMPERATURE,
    prompt_version = PROMPT_VERSION,
    prompt_example = build_messages("<PERSONA>"),
    n_sample       = n,
    robustness_n   = ROBUSTNESS_N,
    seed           = SEED,
    n_unparsed     = unparsed
  )
  write_json(metadata, METADATA_PATH, auto_unbox = TRUE, pretty = TRUE, null = "null")
  cat(sprintf("Metadata saved to %s.\n", METADATA_PATH))
}

# =============================================================================
# 6. COMPARE SYNTHETIC AND REAL ANSWERS (EDIT the three settings below)
# Merges the synthetic answers with your benchmark data on ID_VAR and
# compares them. Runs whenever OUTPUT_PATH exists, so you can also re-run
# just this section after a (resumed) run. Uses only base R.
# =============================================================================

DV_VAR    <- "trstprl"   # the REAL answer to your DV item in the benchmark data
GROUP_VAR <- "cntry"     # variable for the subgroup comparison
# Right-hand side of your regression model (use the same predictors as in
# the personas; factor() for categorical variables)
MODEL_RHS <- "agea + factor(gndr) + eduyrs + lrscale + factor(cntry)"

if (!file.exists(OUTPUT_PATH)) {
  cat(sprintf("\nNo synthetic answers yet (%s): skipping section 6.\n",
              OUTPUT_PATH))
} else {
  data   <- read.csv(DATA_PATH, stringsAsFactors = FALSE)
  synth  <- read.csv(OUTPUT_PATH, stringsAsFactors = FALSE)
  merged <- merge(data, synth[, c(ID_VAR, "dv_synthetic")], by = ID_VAR)
  merged$dv_real <- merged[[DV_VAR]]
  # Compare only respondents with both a real and a synthetic answer
  both <- merged[!is.na(merged$dv_real) & !is.na(merged$dv_synthetic), ]
  cat(sprintf("\n=== 6. Comparison: %d respondents with a real and a synthetic answer ===\n",
              nrow(both)))

  # --- 6a. Descriptives and the difference in means -------------------------
  describe <- function(x) c(n = length(x), mean = mean(x), sd = sd(x),
                            median = median(x), min = min(x), max = max(x))
  cat("\n-- 6a. Descriptives --\n")
  print(round(rbind(real      = describe(both$dv_real),
                    synthetic = describe(both$dv_synthetic)), 2))
  tt <- t.test(both$dv_synthetic, both$dv_real, paired = TRUE)
  cat(sprintf("Mean difference (synthetic - real): %.2f, 95%% CI [%.2f, %.2f], paired t-test p = %.3f\n",
              tt$estimate, tt$conf.int[1], tt$conf.int[2], tt$p.value))
  cat(sprintf("SD ratio (synthetic / real): %.2f (below 1 = synthetic answers vary less)\n",
              sd(both$dv_synthetic) / sd(both$dv_real)))

  # --- 6b. Distribution of answers (% per scale point) ----------------------
  scale_points <- SCALE_MIN:SCALE_MAX
  dist <- rbind(real      = table(factor(round(both$dv_real), scale_points)),
                synthetic = table(factor(both$dv_synthetic, scale_points)))
  dist_pct <- 100 * prop.table(dist, 1)
  cat("\n-- 6b. Distribution (% of respondents per answer) --\n")
  print(round(dist_pct, 1))

  # --- 6c. Individual-level agreement ---------------------------------------
  # Does the model get each respondent right, not just the average?
  err <- both$dv_synthetic - both$dv_real
  cat("\n-- 6c. Individual-level agreement --\n")
  cat(sprintf("Correlation real vs synthetic: r = %.2f\n",
              cor(both$dv_real, both$dv_synthetic)))
  cat(sprintf("Mean absolute error: %.2f scale points\n", mean(abs(err))))
  cat(sprintf("Exact match: %.0f%%, within 1 point: %.0f%%\n",
              100 * mean(err == 0), 100 * mean(abs(err) <= 1)))

  # --- 6d. Subgroup means ---------------------------------------------------
  g   <- both[[GROUP_VAR]]
  sub <- data.frame(n         = as.vector(table(g)),
                    real      = tapply(both$dv_real, g, mean),
                    synthetic = tapply(both$dv_synthetic, g, mean))
  sub$difference <- sub$synthetic - sub$real
  cat(sprintf("\n-- 6d. Mean answer by %s --\n", GROUP_VAR))
  print(round(sub, 2))

  # --- 6e. Same regression model on real and synthetic answers --------------
  # Do the synthetic answers lead to the same substantive conclusions?
  fit_real  <- lm(as.formula(paste("dv_real ~", MODEL_RHS)), data = both)
  fit_synth <- lm(as.formula(paste("dv_synthetic ~", MODEL_RHS)), data = both)
  coefs <- cbind(real_b    = coef(fit_real),
                 real_se   = sqrt(diag(vcov(fit_real))),
                 synth_b   = coef(fit_synth),
                 synth_se  = sqrt(diag(vcov(fit_synth))))
  cat("\n-- 6e. OLS coefficients (b) and standard errors (se) --\n")
  print(round(coefs, 3))
  slopes <- coefs[-1, , drop = FALSE]   # without the intercept
  cat(sprintf("Same sign: %d of %d coefficients. R-squared: real %.2f, synthetic %.2f\n",
              sum(sign(slopes[, "real_b"]) == sign(slopes[, "synth_b"])),
              nrow(slopes), summary(fit_real)$r.squared,
              summary(fit_synth)$r.squared))

  # --- 6f. Save the merged data and a comparison chart ----------------------
  merged_path <- sub("\\.csv$", "_merged.csv", OUTPUT_PATH)
  write.csv(merged, merged_path, row.names = FALSE)
  plot_path <- sub("\\.csv$", "_comparison.png", OUTPUT_PATH)
  png(plot_path, width = 900, height = 500)
  barplot(dist_pct, beside = TRUE, col = c("grey40", "steelblue"),
          legend.text = c("Real", paste("Synthetic:", MODEL)),
          args.legend = list(x = "topright", bty = "n"),
          xlab = "Answer", ylab = "% of respondents",
          main = "Real vs synthetic answers")
  invisible(dev.off())
  cat(sprintf("\nMerged data saved to %s, chart to %s.\n",
              merged_path, plot_path))
}
