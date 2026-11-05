##############################################################################
# Simulation Demo: How multicollinearity inflates standard errors
#
# Idea: we know the true model, so we can simulate many datasets, refit the
# model each time, and see how much the estimate of b1 bounces around.
# True model: y = 1 + 2*x1 + 2*x2 + e,  e ~ N(0, 3^2)
# We only change the correlation between x1 and x2 (rho).
#
# How to use: run the script line by line (Ctrl/Cmd + Enter). No packages needed.
# Note: multicollinearity does NOT bias the coefficients, and the reported SEs
# stay "correct". The problem is that the true sampling variability of b1
# becomes very large, so the SEs are large (inflated) and estimates are imprecise.
##############################################################################

### 1. Simulation settings
set.seed(123)
n      <- 100                      # sample size per dataset
n_sims <- 2000                     # number of simulated datasets
rhos   <- c(0, 0.5, 0.9, 0.99)     # correlation between x1 and x2
b      <- c(1, 2, 2)               # true intercept, b1, b2
sigma  <- 3                        # SD of the errors

### 2. One simulated dataset -> fit the model -> keep b1, its SE and the VIF
sim_once <- function(rho) {
  x1 <- rnorm(n)
  x2 <- rho * x1 + sqrt(1 - rho^2) * rnorm(n)   # cor(x1, x2) = rho
  y  <- b[1] + b[2] * x1 + b[3] * x2 + rnorm(n, sd = sigma)
  fit <- lm(y ~ x1 + x2)
  est <- summary(fit)$coefficients["x1", ]
  c(b1  = est[["Estimate"]],
    se  = est[["Std. Error"]],
    vif = 1 / (1 - summary(lm(x1 ~ x2))$r.squared))  # VIF with 2 predictors
}

### 3. Repeat for each level of correlation
results <- lapply(rhos, function(rho) t(replicate(n_sims, sim_once(rho))))
names(results) <- paste0("rho=", rhos)

### 4. Summarise
summary_tab <- data.frame(
  rho         = rhos,
  mean_VIF    = sapply(results, function(r) mean(r[, "vif"])),
  mean_b1     = sapply(results, function(r) mean(r[, "b1"])),    # true value = 2
  empirical_SD_b1 = sapply(results, function(r) sd(r[, "b1"])),  # true sampling variability
  mean_reported_SE = sapply(results, function(r) mean(r[, "se"]))  # what lm() reports
)
round(summary_tab, 3)
# Result: mean_b1 stays close to 2 at every rho (no bias in the estimate), but the
# SE grows sharply: roughly 0.30 at rho = 0 up to about 2.1 at rho = 0.99.
# SE grows by a factor of sqrt(VIF), e.g. VIF ~ 50 at rho = 0.99 -> SE ~ 7x larger.
# The reported SE matches the empirical SD, so lm() is not "wrong": the data
# simply contain too little independent information about x1.

### 5. Visualise the sampling distribution of b1
par(mfrow = c(2, 2))
for (i in seq_along(rhos)) {
  hist(results[[i]][, "b1"], breaks = 40, xlim = c(-6, 10),
       main = paste("rho =", rhos[i]), xlab = "Estimated b1")
  abline(v = b[2], col = "red", lwd = 2)   # true value
}
par(mfrow = c(1, 1))
# Result: every histogram is centred on the true b1 = 2 (red line), but the spread
# widens dramatically as rho -> 1. In a single dataset with rho = 0.99 the
# estimate can land far from 2 and even have the wrong sign.

### 6. Consequence for inference: power to detect the (true, non-zero) b1
power <- sapply(results, function(r) mean(abs(r[, "b1"] / r[, "se"]) > 1.98))
data.frame(rho = rhos, power = round(power, 2))
# Result: power falls as rho increases: with a true effect of 2 we fail to
# reject H0: b1 = 0 much more often (large p-values, wide CIs) even though x1 matters.
# (1.98 is approx. the t critical value for df = n - 3 = 97 at alpha = .05.)
