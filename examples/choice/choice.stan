// The coeval example: which of J players is chosen from each of M choice sets.
// The likelihood is a C++ kernel (cpp/choice_ext.hpp) that reads the choice sets from the file named in CHOICE_DATA
// and can share them with helper processes on other Macs. choice_ref.stan is the same model in plain Stan.
functions {
  // Log likelihood of every choice set, summed, at player abilities sigma * z.
  real choice_ll(vector z, real sigma, real beta, real tau);
}
data {
  int<lower=1> P; // players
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
  target += choice_ll(z, sigma, beta, tau);
}
