##############################################################################
# Week 5 Demo: Logistic Regression (GLES 2009 Rolling Cross-Section: Turnout)
#
# Data: Week5-ZA5300_en_v6_0_0.dta (GLES 2009 rolling cross-section, Stata format).
#       The script loads it directly from GitHub, so students do not have to
#       download anything (see "Load data" below for a local-file alternative).
# How to use: run the script line by line (Ctrl/Cmd + Enter) and look at the
# output and plots after each step. Lines starting with "# Result:" describe
# what we find in this example.
##############################################################################

# Example: Who intends to vote in the 2009 German federal election?
# DV: Turnout = intention to vote (1 = yes, incl. 7 = already voted by mail; 0 = no)
# IVs: party identification, government satisfaction, economic perceptions,
#      unemployment, church attendance, age, sex, region
# Goal: estimate a logistic regression, assess fit and diagnostics, and
#       interpret the results as odds ratios and predicted probabilities.

# Variables:
# CDU to Left = party identification dummies (1 = identifies with this party)
# Government = Satisfaction with current government (CDU/SPD) (-5 to +5)
# Pocketbook = Own financial circumstances (0-4 = very bad to very good)
# Economy = General economic situation (0-4 = very bad to very good)
# Unemployed = Currently without job (1 = unemployed, 0 = other)
# Church = Frequency of church attendance (0-5 = never to weekly)
# Age = Age of respondent (in years)
# Male = Sex of respondent (1 = male, 0 = female)
# East = Region of respondent (1 = Eastern state incl. Berlin, 0 = Western state)

### 0. Setup

# Start with a clean workspace, so objects from earlier sessions cannot get mixed up
rm(list = ls())

# Packages needed for this script
pkgs <- c("tidyverse", "haven", "psych", "broom", "marginaleffects", "car", "clarify")

# Personal (user-writable) library, so no admin rights are needed
lib <- Sys.getenv("R_LIBS_USER")
dir.create(lib, recursive = TRUE, showWarnings = FALSE)  # create it if missing
.libPaths(c(lib, .libPaths()))                           # search it first

# Install each package only if it is missing, then load it
# (car is not attached: we call it as car::vif(), because car masks dplyr::recode)
for (p in pkgs) {
  if (!requireNamespace(p, quietly = TRUE)) {
    install.packages(p, lib = lib, repos = "https://cloud.r-project.org")
  }
  if (p != "car") library(p, character.only = TRUE)
}


### 1. Load data

# Option A (default): directly from GitHub, no download needed
data.url  <- "https://github.com/laurencleek/Quant_methods_MSc/raw/main/Week5-ZA5300_en_v6_0_0.dta"
data.file <- "Week5-ZA5300_en_v6_0_0.dta"

# Option B: use a local copy if it sits in the working directory (check with getwd())
if (!file.exists(data.file)) {
  download.file(data.url, destfile = data.file, mode = "wb")  # 'wb' needed on Windows
}
gles.all <- read_dta(data.file) |> zap_labels()   # zap_labels removes the Stata value labels
gles.all

table(gles.all$pre003)   # Turnout (raw)
table(gles.all$pre021)   # Government (raw)
table(gles.all$pre101)   # Birth year (raw)


### 2. Data preparation (recoding)

# Note: dichotomous IVs become factors; the DV must stay numeric (0/1) for glm()
gles.data <- gles.all |>
  mutate(pre021 = na_if(pre021, 98), pre021 = na_if(pre021, 99),   # missing codes -> NA
         pre023 = na_if(pre023, 98), pre023 = na_if(pre023, 99),
         pre027 = na_if(pre027, 98), pre027 = na_if(pre027, 99),
         pre101 = na_if(pre101, 9998), pre101 = na_if(pre101, 9999)) |>
  mutate(Turnout    = if_else(pre003 %in% c(1, 97), 1, 0),
         CDU        = if_else(pre126 %in% 1:3, 1, 0),
         SPD        = if_else(pre126 == 4, 1, 0),
         FDP        = if_else(pre126 == 5, 1, 0),
         Greens     = if_else(pre126 == 6, 1, 0),
         Left       = if_else(pre126 == 7, 1, 0),
         Government = pre021,
         Pocketbook = 5 - pre023,           # reverse: 1..5 -> 4..0
         Economy    = 5 - pre027,
         Unemployed = if_else(pre109 == 3, 1, 0),
         Church     = case_when(pre124 %in% 1:6 ~ pre124 - 1, pre124 == 7 ~ 5, .default = 0),
         Age        = 2009 - pre101,
         Male       = if_else(pre102 == 1, 1, 0),
         East       = if_else(bula > 10, 1, 0)) |>
  mutate(CDU        = factor(CDU, levels = 0:1, labels = c("Not CDU", "CDU")),
         SPD        = factor(SPD, levels = 0:1, labels = c("Not SPD", "SPD")),
         FDP        = factor(FDP, levels = 0:1, labels = c("Not FDP", "FDP")),
         Greens     = factor(Greens, levels = 0:1, labels = c("Not Greens", "Greens")),
         Left       = factor(Left, levels = 0:1, labels = c("Not Left", "Left")),
         Unemployed = factor(Unemployed, levels = 0:1, labels = c("Not unemployed", "Unemployed")),
         Male       = factor(Male, levels = 0:1, labels = c("Female", "Male")),
         East       = factor(East, levels = 0:1, labels = c("West", "East"))) |>
  dplyr::select(Turnout:East)                # keep only the recoded variables

psych::describe(gles.data)
# Note: for factors, psych codes the values as 1 and 2. For a descriptive table,
#       subtract 1 from the 'mean' to get the share (0 to 1).

# Listwise deletion first avoids problems later
N1 <- nrow(gles.data)
gles.data <- na.omit(gles.data)
N2 <- nrow(gles.data)
cat("Cases with missing values:", N1 - N2, "(", round((N1 - N2) / N1 * 100, 1), "% )\n")

# Quick look at the DV: logistic regression models P(Turnout = 1)
table(gles.data$Turnout)
round(prop.table(table(gles.data$Turnout)), 3)
# Note: with such a skewed DV, 'percent correctly predicted' must be compared to the baseline


### 3. Model estimation (logistic regression)

# M1: linear age effect
M1 <- glm(Turnout ~ CDU + SPD + FDP + Greens + Left + Government + Pocketbook + Economy +
            Unemployed + Church + Age + Male + East,
          family = binomial(), data = gles.data)
summary(M1)

# M2: non-linear age effect (age and age^2)
M2 <- glm(Turnout ~ CDU + SPD + FDP + Greens + Left + Government + Pocketbook + Economy +
            Unemployed + Church + Age + I(Age^2) + Male + East,
          family = binomial(), data = gles.data)
summary(M2)
# Note: coefficients are log-odds: only sign and significance can be read directly.

## Is M2 better than M1?
anova(M1, M2, test = "Chisq")   # deviance (likelihood-ratio) test
AIC(M1, M2)                     # smaller AIC = better
# Result: see output: adding Age^2 should improve fit significantly and lower the AIC,
#         so we continue with M2.


### 4. Model fit

## Percent correctly predicted (PCP) and reduction of prediction error
M2.prob <- predict(M2, type = "response")
hist(M2.prob, main = "Predicted probability of turnout", xlab = "P(Turnout = 1)")

M2.pred <- if_else(M2.prob > 0.5, 1, 0)       # 0.5 as cut-off
table(Predicted = M2.pred, Observed = gles.data$Turnout)
mean(M2.pred == gles.data$Turnout)            # PCP

error.base  <- min(mean(gles.data$Turnout), 1 - mean(gles.data$Turnout))   # always guess the modal category
error.model <- 1 - mean(M2.pred == gles.data$Turnout)
(error.base - error.model) / error.base       # proportional reduction of error
# Note: the baseline is already high, so the model has little room to improve on it.

## Pseudo-R^2 (McFadden = Hosmer-Lemeshow R^2, and Nagelkerke)
dev <- M2$deviance; null.dev <- M2$null.deviance; n <- length(M2$fitted.values)
R2.mcfadden   <- 1 - dev / null.dev
R2.coxsnell   <- 1 - exp(-(null.dev - dev) / n)
R2.nagelkerke <- R2.coxsnell / (1 - exp(-null.dev / n))
round(c(McFadden = R2.mcfadden, CoxSnell = R2.coxsnell, Nagelkerke = R2.nagelkerke), 3)


### 5. Diagnostics

## Multicollinearity (the squared age term is correlated with age by construction)
car::vif(M2)
# Note: high VIFs for Age and Age^2 are expected and harmless (see multicollinearity demo)

## Influential cases (Cook's D) using broom::augment
gles.aug <- augment(M2, data = gles.data)
summary(gles.aug$.cooksd)
hist(gles.aug$.cooksd, main = "Cook's D", xlab = "Cook's D")
# Rule of thumb: > 0.5 possibly influential, > 1 likely influential;
# stricter criterion: 4/n
sum(gles.aug$.cooksd > 4 / nrow(gles.aug))

## Linearity of the logit for the continuous IVs (visual check)
for (v in c("Government", "Pocketbook", "Economy", "Church", "Age")) {
  print(ggplot(gles.aug, aes(.data[[v]], .fitted)) +
          geom_point(alpha = 0.3) +
          geom_smooth(method = "loess", formula = y ~ x) +
          labs(y = "Fitted (logit)") +
          theme_bw())
}
# Result: Age is curvilinear, which the Age^2 term already captures.


### 6. Interpretation

## Coefficients and odds ratios
M2.coefs <- tidy(M2, conf.int = TRUE)                 # log-odds
M2.odds  <- tidy(M2, conf.int = TRUE, exp = TRUE)     # odds ratios
M2.odds
# Note: odds ratio > 1 raises the odds of voting, < 1 lowers them (1 = no effect)

# Plot odds ratios (except intercept)
M2.odds |>
  filter(term != "(Intercept)") |>
  ggplot(aes(x = estimate, y = reorder(term, estimate))) +
  geom_pointrange(aes(xmin = conf.low, xmax = conf.high)) +
  geom_vline(xintercept = 1, linetype = "dashed", color = "red") +
  labs(y = NULL, x = "Odds ratio (with 95% CI)") +
  theme_bw()

## Average marginal effects (change in probability per one-unit increase)
M2.ame <- avg_slopes(M2)
tibble(M2.ame)
# Note: multiply 'estimate' by 100 for percentage points.
#       Curvilinear effects (Age) cannot be summarized in one number: plot them instead.

## Predicted probabilities: Age (continuous, non-linear)
Age.pred <- predictions(M2, newdata = datagrid(Age = seq(from = 18, to = 94, by = 2)))
ggplot(Age.pred, aes(x = Age, y = estimate)) +
  geom_line() +
  geom_ribbon(aes(ymin = conf.low, ymax = conf.high), alpha = 0.2) +
  scale_y_continuous(limits = c(0.4, 1)) +
  labs(x = "Age of respondent", y = "P(Turnout)") +
  theme_bw()
# Result: turnout intention rises with age and flattens/declines among the oldest.

## Effect size for a continuous IV with a linear effect: Economy from lowest to highest
avg_comparisons(M2, variables = list(Economy = c(0, 4)))

## Predicted probabilities: Left party identifiers vs. others
Left.pred <- predictions(M2, by = "Left", newdata = "mean")
Left.pred
ggplot(Left.pred, aes(x = Left, y = estimate)) +
  geom_pointrange(aes(ymin = conf.low, ymax = conf.high)) +
  labs(x = NULL, y = "P(Turnout)") +
  theme_bw()

# First difference: averaged-values approach vs. observed-values approach
Left.pred$estimate[2] - Left.pred$estimate[1]
avg_comparisons(M2, variables = list(Left = c("Not Left", "Left")))


### 7. Simulation-based effects (clarify library)

# Note: the simulation is random, so fix the seed to get reproducible results
set.seed(123)
M2.sim <- clarify::sim(M2)

# Age range effect
Age.est <- sim_setx(M2.sim, x = list(Age = 18:95), verbose = FALSE)
plot(Age.est)

# Age effect separately for Left identifiers and others
AgeLeft.est <- sim_setx(M2.sim, x = list(Age = 18:95, Left = c("Not Left", "Left")),
                        verbose = FALSE)
plot(AgeLeft.est)
