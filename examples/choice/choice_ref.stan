// Plain-Stan reference of choice.stan: the same parameters and priors, the likelihood written out.
// The first alternative of each choice set is the one chosen.
data {
  int<lower=1> P; // players
  int<lower=1> M; // choice sets
  int<lower=2> J; // alternatives per set
  int<lower=1> G; // Gauss-Hermite nodes
  array[M, J] int<lower=1, upper=P> player; // player offered as each alternative
  array[M] vector[J] x; // covariate of each alternative
  vector[G] node; // standard-normal quadrature nodes
  vector[G] logw; // log weights of the nodes
}
parameters {
  vector[P] z; // standardised player ability
  real<lower=0> sigma; // sd of player ability
  real beta; // mean slope on the covariate
  real<lower=0> tau; // sd of the slope across choice sets
}
model {
  z ~ std_normal();
  sigma ~ normal(0, 1);
  beta ~ normal(0, 1);
  tau ~ normal(0, 1);
  for (m in 1:M) {
    vector[J] theta = sigma * z[player[m]];
    vector[G] a;
    for (g in 1:G) {
      a[g] = logw[g] + categorical_logit_lpmf(1 | theta + (beta + tau * node[g]) * x[m]);
    }
    target += log_sum_exp(a);
  }
}
