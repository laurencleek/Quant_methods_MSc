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

# Why listwise deletion? glm() drops incomplete cases silently anyway, but doing it
#   explicitly (a) keeps N identical across all models, so anova()/AIC comparisons are valid
#   (models fitted on different samples cannot be compared), and (b) lets us report how many
#   cases were lost. Here only 1.8% are lost, so the risk of bias is small; with more
#   missingness you would consider imputation instead.

# Quick look at the DV: logistic regression models P(Turnout = 1)
table(gles.data$Turnout)
round(prop.table(table(gles.data$Turnout)), 3)
# Result: about 84% intend to vote. Why this matters: a naive model that predicts 'votes' for
#         everyone is already right 84% of the time, so 'percent correct' alone is not impressive
#         (see the fit section). It also means there are few non-voters to learn from.


### 3. Model estimation (logistic regression)

# M1: linear age effect
M1 <- glm(Turnout ~ CDU + SPD + FDP + Greens + Left + Government + Pocketbook + Economy +
            Unemployed + Church + Age + Male + East,
          family = binomial(), data = gles.data)
summary(M1)
# How to read the table (log-odds scale): the sign gives the direction, the z-test the
#   significance; the size of a coefficient has no direct meaning yet (see section 6).
# Result: all five party ID dummies are positive and significant: identifiers of any party
#         are more likely to intend to vote than people without a party ID. Government
#         satisfaction, Pocketbook, Economy, Church and Age are positive and significant too.
#         Unemployed, Male and East are small with p > .30: no evidence of an effect.

# M2: non-linear age effect (age and age^2)
M2 <- glm(Turnout ~ CDU + SPD + FDP + Greens + Left + Government + Pocketbook + Economy +
            Unemployed + Church + Age + I(Age^2) + Male + East,
          family = binomial(), data = gles.data)
summary(M2)
# Result: the substantive picture is unchanged from M1 (same signs, same significant
#         variables). The new information is Age: the linear term is positive (+0.056) and the
#         squared term negative (-0.0004, p = .004), i.e. an inverted U.
#         The turning point is at -b_Age / (2 * b_Age^2) = 0.0555 / (2 * 0.00037) = about 74 years.
#         Up to that age the odds of voting rise with age; beyond it they flatten and fall slightly.
#         Neither Age coefficient can be interpreted on its own: use the age plot (section 6).
#         The intercept (-1.76) is the log-odds for a person at all-zero values (age 0, no party
#         ID, ...), which is out of sample and has no substantive meaning here.
# Why logistic and not OLS? The DV is 0/1, so OLS (a 'linear probability model') can predict
#   probabilities below 0 or above 1 and has non-constant error variance by construction.
#   Logistic regression models the log-odds, which maps any linear predictor into (0, 1).
# Why binomial()? It tells glm() the DV is binary; the default link is the logit.
# Why dummies/factors for party ID instead of one party variable? The party categories
#   have no natural order. All five dummies are included, with 'no party ID / other' as the
#   implicit reference group, so each coefficient compares a party's identifiers to that group.
# Why Age^2 (M2)? Turnout is typically lowest among the young, rises, and levels off
#   in old age: a curve a straight line cannot capture. We test that formally below.
# Note: coefficients are log-odds: only sign and significance can be read directly.

## Is M2 better than M1?
anova(M1, M2, test = "Chisq")   # deviance (likelihood-ratio) test
AIC(M1, M2)                     # smaller AIC = better
# Why two criteria? M1 is nested in M2 (M2 = M1 + one term), so the deviance test applies.
#   AIC also works for non-nested models and penalizes extra parameters.
# Result: Deviance falls by 8.1 for 1 df (p = .004) and AIC drops from 4805.9 to 4799.8:
#         both favour M2. The gain is modest, so the curvature is real but not dramatic.


### 4. Model fit

# Why not R^2? There is no variance-explained in the OLS sense for a binary DV, so we use
#   several complementary measures: classification accuracy and pseudo-R^2.

## Percent correctly predicted (PCP) and reduction of prediction error
M2.prob <- predict(M2, type = "response")
hist(M2.prob, main = "Predicted probability of turnout", xlab = "P(Turnout = 1)")

M2.pred <- if_else(M2.prob > 0.5, 1, 0)       # 0.5 as cut-off
table(Predicted = M2.pred, Observed = gles.data$Turnout)
mean(M2.pred == gles.data$Turnout)            # PCP

error.base  <- min(mean(gles.data$Turnout), 1 - mean(gles.data$Turnout))   # always guess the modal category
error.model <- 1 - mean(M2.pred == gles.data$Turnout)
(error.base - error.model) / error.base       # proportional reduction of error
# Why a 0.5 cut-off? It is the conventional choice ('more likely than not'), but arbitrary:
#   with an 84/16 split it classifies almost everyone as a voter.
# Result: PCP = 83.8% vs. a baseline of 83.7%, so the error reduction is only 0.5%.
#         The model predicts nearly nobody as a non-voter (89 of 5,899), so it barely
#         beats guessing 'votes' for everyone. Do NOT conclude the model is useless:
#         the coefficients can still be significant and substantively meaningful. Predicting
#         individual turnout is simply hard, and this fit measure is harsh for rare outcomes.

## Pseudo-R^2 (McFadden = Hosmer-Lemeshow R^2, and Nagelkerke)
dev <- M2$deviance; null.dev <- M2$null.deviance; n <- length(M2$fitted.values)
R2.mcfadden   <- 1 - dev / null.dev
R2.coxsnell   <- 1 - exp(-(null.dev - dev) / n)
R2.nagelkerke <- R2.coxsnell / (1 - exp(-null.dev / n))
round(c(McFadden = R2.mcfadden, CoxSnell = R2.coxsnell, Nagelkerke = R2.nagelkerke), 3)
# Why several? They are all 'pseudo' measures with different scaling, none is 'the' R^2.
#   McFadden = 1 - deviance/null deviance (proportional reduction in deviance);
#   Nagelkerke rescales Cox-Snell so that its maximum is 1.
# Result: McFadden = .09, Nagelkerke = .13: modest, in line with the classification result.
#         Values are not comparable with OLS R^2 (McFadden of .2-.4 is already considered good).


### 5. Diagnostics

## Multicollinearity (the squared age term is correlated with age by construction)
car::vif(M2)
# Why check VIF in a logistic model? Collinearity inflates standard errors regardless of
#   the model type, and the VIF depends only on the IVs.
# Result: all VIFs are about 1.0-1.2 except Age and Age^2 (about 28). That is the
#         mechanical correlation between a variable and its square, not a problem to
#         fix: the two terms are only interpreted jointly (e.g. in the age plot below).
#         Centering Age before squaring would lower the VIF without changing the fit.

## Influential cases (Cook's D) using broom::augment
gles.aug <- augment(M2, data = gles.data)
summary(gles.aug$.cooksd)
hist(gles.aug$.cooksd, main = "Cook's D", xlab = "Cook's D")
# Rule of thumb: > 0.5 possibly influential, > 1 likely influential;
# stricter criterion: 4/n (more cases flagged, and the rule is known to be over-sensitive in large samples)
sum(gles.aug$.cooksd > 4 / nrow(gles.aug))
# Result: the largest Cook's D is 0.005, far below 0.5, so no single case drives the results.
#         The 4/n rule flags 437 cases, but with N = 5,899 that rule is overly strict, and
#         these cases are not extreme enough to justify dropping them. Never drop cases
#         just because they are flagged: only when there is a substantive reason.

## Linearity of the logit for the continuous IVs (visual check)
for (v in c("Government", "Pocketbook", "Economy", "Church", "Age")) {
  print(ggplot(gles.aug, aes(.data[[v]], .fitted)) +
          geom_point(alpha = 0.3) +
          geom_smooth(method = "loess", formula = y ~ x) +
          labs(y = "Fitted (logit)") +
          theme_bw())
}
# Why plot against the fitted logit? Logistic regression assumes each continuous IV is
#   linearly related to the LOG-ODDS (not to the probability or the 0/1 outcome).
#   With a binary DV, residual plots like plot(M2) are not informative, so we check this way.
# Result: Government, Pocketbook, Economy and Church look roughly linear. Age is curved,
#         which the Age^2 term already captures.


### 6. Interpretation

## Coefficients and odds ratios
M2.coefs <- tidy(M2, conf.int = TRUE)                 # log-odds
M2.odds  <- tidy(M2, conf.int = TRUE, exp = TRUE)     # odds ratios
M2.odds
# Why odds ratios (exp of the coefficient)? They are easier to communicate than log-odds:
#   OR = 1.37 means the ODDS of voting are 37% higher per one-unit increase. Careful: that is
#   not a 37% higher probability. The CI is checked against 1, not 0.
# Note: odds ratio > 1 raises the odds of voting, < 1 lowers them (1 = no effect)
# Result: all party identifiers have ORs well above 1 relative to people without a party ID
#         (Left 3.3, Greens 3.0, FDP 2.1, SPD 1.6, CDU 1.4). Pocketbook (1.37), Economy (1.33)
#         and Church (1.18) raise turnout intention. Unemployed, Male and East are
#         indistinguishable from 1. The Age^2 OR of about 1.000 looks like 'no effect' only
#         because it is a per-year-squared unit: it is significant, so read it in the age plot.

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
# Why also report AMEs? Odds ratios say nothing about how large the effect is in
#   probability terms, and the same OR implies different probability changes depending on
#   the starting point (the logit is non-linear). The AME averages the probability change
#   over all observed cases, giving one interpretable number per variable.
# Result: e.g. Left identifiers are 10.6 percentage points more likely to intend to vote,
#         Greens 10.3, one more point on the Economy scale +3.6, Pocketbook +3.9,
#         Church +2.0. Unemployed, Male and East are near 0 (CIs include 0).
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
# Why plot it? With Age and Age^2 there is no single age effect, only a curve. Predictions
#   hold the other IVs at their mean/mode (datagrid default) and vary only Age.
# Result: predicted turnout is about 62% at 18, 82% at 56, peaks at about 84% around 74
#         and dips slightly (to 82%) by 94. The rise among the young is the main story;
#         the late decline is small and uncertain (the CI is wide at the oldest ages).

## Effect size for a continuous IV with a linear effect: Economy from lowest to highest
# Why 0 to 4? It moves the variable across its full range (a 'maximum' effect). A one-unit
#   change is usually small, and the range makes effect sizes comparable across variables.
# Result: going from the worst to the best economic assessment raises the predicted
#         probability of voting by about 14 percentage points.
avg_comparisons(M2, variables = list(Economy = c(0, 4)))

## Predicted probabilities: Left party identifiers vs. others
Left.pred <- predictions(M2, by = "Left", newdata = "mean")
Left.pred
ggplot(Left.pred, aes(x = Left, y = estimate)) +
  geom_pointrange(aes(ymin = conf.low, ymax = conf.high)) +
  labs(x = NULL, y = "P(Turnout)") +
  theme_bw()

# First difference: averaged-values approach vs. observed-values approach
# Why two approaches? The first (predictions at mean/mode of all other IVs) describes a
#   hypothetical 'average' person; the second (avg_comparisons) computes the effect for each
#   real respondent and averages, so it reflects the actual sample. Because the logit is
#   non-linear, they differ: 12.7 vs. 10.6 percentage points. Report one, say which, and
#   prefer the observed-values approach by default (the hypothetical 'average' person
#   may not exist).
Left.pred$estimate[2] - Left.pred$estimate[1]
avg_comparisons(M2, variables = list(Left = c("Not Left", "Left")))


### 7. Simulation-based effects (clarify library)

# Why simulation? It draws coefficient sets from the estimated sampling distribution, so
#   uncertainty is quantified without relying on a normal approximation of a transformed
#   quantity. For a logit, results are usually very close to marginaleffects (a useful
#   cross-check) but it is more flexible for complex quantities.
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


### 8. Summary of findings (what we would write up)

# 1. Party identification is the strongest predictor: identifying with any party raises the
#    odds of intending to vote, most for the smaller parties (Left OR 3.3, Greens 3.0, FDP 2.1)
#    and least for the two big parties (SPD 1.6, CDU 1.4). In probability terms, Left and
#    Greens identifiers are about 10 percentage points more likely to vote than people
#    without a party ID.
# 2. Satisfaction and economic perceptions matter: more favourable views of the government,
#    of one's own finances and of the economy are all associated with higher turnout intention
#    (going from the worst to the best economic assessment: about +14 percentage points).
# 3. Church attendance matters (OR 1.18 per step, about +2 points per step).
# 4. Age has a curvilinear effect: turnout intention rises steeply from young adulthood
#    (about 62% at 18, 82% at 56) and peaks at about age 74.
# 5. Unemployment, sex and region (East/West) show no significant effect once the other
#    variables are controlled for.
# Caveats: (a) these are associations from observational data, not causal effects;
#    (b) the DV is the stated INTENTION to vote, which overstates actual turnout (social
#    desirability); (c) the model fits only modestly (Nagelkerke R^2 = .13) and barely
#    improves classification over the baseline, so it explains differences between groups
#    better than it predicts who will individually abstain.
