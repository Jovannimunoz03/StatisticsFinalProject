#Functions that are implemented in Part 1 and imported
import numpy as np
from scipy.special import erfc

#Calculates the area under the standard normal curve to the right of x by calculating the probability that the standard normal is greater than x
#Q(x) = P(Z > x) for Z ~ N(0,1), vectorized
def q_function(x):
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))

#Calculates the ratio for deciding between the two hypotheses and checking the covariance matrix
#Return log f(x|H1)/f(x|H0), for one row or an array of row samples
def log_likelihood_ratio(x, mu0, S0, mu1, S1):
    x = np.asarray(x, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    S0 = np.asarray(S0, dtype=float)
    S1 = np.asarray(S1, dtype=float)
    d = mu0.size
    sign0, logdet0 = np.linalg.slogdet(S0)
    sign1, logdet1 = np.linalg.slogdet(S1)
    if sign0 <= 0 or sign1 <= 0:
        raise ValueError("Covariance matrices must be positive definite.")
    d0 = x - mu0
    d1 = x - mu1
    q0 = np.einsum("...i,ij,...j->...", d0, np.linalg.inv(S0), d0)
    q1 = np.einsum("...i,ij,...j->...", d1, np.linalg.inv(S1), d1)
    return -0.5 * (logdet1 + q1) + 0.5 * (logdet0 + q0)

#Calculates linear discriminant score when two hypotheses have the same covariance matrix 
#Equal-covariance log-likelihood score; larger means favor H1
def linear_discriminant(x, mu0, mu1, S):
    x = np.asarray(x, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    w = np.linalg.solve(np.asarray(S, dtype=float), mu1 - mu0)
    return np.asarray(x) @ w - 0.5 * (mu1 + mu0) @ w

#Generates the Reciever Operating Characteristic curve by changing the decision threshold
#Empirical ROC by sweeping pooled observed scores; ties are grouped Scores >= threshold are classified as H1. Endpoints (0,0) and (1,1) are included. Returns pfa, pd, auc
def roc_curve_from_scores(s0, s1):
    s0 = np.asarray(s0, dtype=float).ravel()
    s1 = np.asarray(s1, dtype=float).ravel()
    if s0.size == 0 or s1.size == 0:
        raise ValueError("Both score arrays must be nonempty.")
    scores = np.concatenate([s0, s1])
    labels = np.concatenate([np.zeros(s0.size, dtype=int),
                             np.ones(s1.size, dtype=int)])
    order = np.argsort(scores, kind="mergesort")[::-1]
    scores = scores[order]
    labels = labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    # Keep only the final observation at each distinct score to handle ties.
    last_of_tie = np.r_[scores[1:] != scores[:-1], True]
    tp = tp[last_of_tie]
    fp = fp[last_of_tie]
    pd = np.r_[0.0, tp / s1.size]
    pfa = np.r_[0.0, fp / s0.size]
    pd = np.r_[pd, 1.0]
    pfa = np.r_[pfa, 1.0]
    auc = float(np.trapz(pd, pfa))
    return pfa, pd, auc

#Calculates the fraction of decisions that disagree with binary truth labels
def empirical_error_rate(decisions, truth):
    decisions = np.asarray(decisions, dtype=bool)
    truth = np.asarray(truth, dtype=bool)
    if decisions.shape != truth.shape:
        raise ValueError("decisions and truth must have the same shape.")
    return float(np.mean(decisions != truth))

#Approximate binomial standard error of a proportion using Monte Carlo simulation
def proportion_se(p_hat, n):
    p_hat = np.asarray(p_hat, dtype=float)
    return np.sqrt(p_hat * (1.0 - p_hat) / n)