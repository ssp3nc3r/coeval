// choice_kernel.hpp: choice-set log likelihood and its gradient on doubles, for a contiguous range of choice sets.
// Pure C++ and TBB, no Stan and no transport: choice_coeval.hpp wraps it as a coeval::Kernel.
//
// Model. Choice set m offers J alternatives; alternative j is player[m, j] with covariate x[m, j], and alternative 0
// is the one chosen. With a set-level slope shock integrated out by G Gauss-Hermite nodes,
//   u[g, j]  = theta[player[m, j]] + (beta + tau * node[g]) * x[m, j]
//   p[g, j]  = softmax_j(u[g, .])
//   lp[m]    = log sum_g exp(logw[g] + log p[g, 0])
// Derivatives, with r[g] = exp(logw[g] + log p[g, 0] - lp[m]) (the nodes' posterior weights, summing to 1):
//   d lp[m] / d u[g, j] = r[g] * (1[j = 0] - p[g, j])
//   d lp[m] / d theta[player[m, j]] += 1[j = 0] - sum_g r[g] * p[g, j]
//   d lp[m] / d beta = sum_g r[g] * e[g],  d lp[m] / d tau = sum_g r[g] * node[g] * e[g],
//   where e[g] = x[m, 0] - sum_j p[g, j] * x[m, j].
//
// Layout contract. The data file (R/make_data.R) holds int64 M, J, P, G; int32 player[M * J] (0-based, row-major by
// set, chosen alternative first); double x[M * J]; double node[G]; double logw[G]. A range [m0, m1) starts on a
// multiple of `block` sets, so block sums are the same whichever process owns the block.
//
// Order of summation is fixed: per-block sums are added in block order, and a player's gradient is the sum of its
// entries in ascending set order. Results do not depend on the thread count or on which Mac evaluates a block
// (measured bit-identical on the M2, M3 and M5 Ultra with one compiler version). They do depend, in the last bits,
// on where the rows are cut between processes.
#pragma once
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace choice {

constexpr int64_t block = 256;  // choice sets per block of the forward pass

struct Data {
  int64_t M = 0, J = 0, P = 0, G = 0;
  std::vector<int32_t> player;
  std::vector<double> x, node, logw;
  uint64_t id = 0;  // a hash of every array
};

inline Data load_data(const std::string& path) {
  Data d;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("choice: cannot open data file " + path);
  auto rd = [&](void* p, size_t size, size_t n) {
    if (std::fread(p, size, n, f) != n) {
      std::fclose(f);
      throw std::runtime_error("choice: data file too short: " + path);
    }
  };
  int64_t h[4];
  rd(h, sizeof(int64_t), 4);
  d.M = h[0], d.J = h[1], d.P = h[2], d.G = h[3];
  if (d.M < 2 * block || d.J < 2 || d.P < 1 || d.G < 1) throw std::runtime_error("choice: bad sizes in " + path);
  d.player.resize(d.M * d.J);
  d.x.resize(d.M * d.J);
  d.node.resize(d.G);
  d.logw.resize(d.G);
  rd(d.player.data(), sizeof(int32_t), d.player.size());
  rd(d.x.data(), sizeof(double), d.x.size());
  rd(d.node.data(), sizeof(double), d.G);
  rd(d.logw.data(), sizeof(double), d.G);
  std::fclose(f);
  for (size_t i = 0; i < d.player.size(); ++i)
    if (d.player[i] < 0 || d.player[i] >= d.P) throw std::runtime_error("choice: player index out of range");
  uint64_t id = 1469598103934665603ULL;
  auto mix = [&](const void* p, size_t bytes) {  // FNV-1a over 8-byte words, every byte of every array
    const unsigned char* c = static_cast<const unsigned char*>(p);
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
      uint64_t w;
      std::memcpy(&w, c + i, 8);
      id = (id ^ w) * 1099511628211ULL;
    }
    for (; i < bytes; ++i) id = (id ^ c[i]) * 1099511628211ULL;
  };
  mix(h, sizeof h);
  mix(d.player.data(), d.player.size() * sizeof(int32_t));
  mix(d.x.data(), d.x.size() * sizeof(double));
  mix(d.node.data(), d.G * sizeof(double));
  mix(d.logw.data(), d.G * sizeof(double));
  d.id = id;
  return d;
}

// Everything one process needs to evaluate the sets [m0, m1): the player-major index of its entries and work arrays.
struct Plan {
  const Data* d = nullptr;
  int64_t m0 = 0, m1 = 0, nb = 0;
  std::vector<int64_t> start;   // P + 1 offsets into entry
  std::vector<uint32_t> entry;  // (m - m0) * J + j of each entry, grouped by player, ascending
  std::vector<double> dU;       // (m1 - m0) * J: d lp / d theta at each entry
  std::vector<double> blk;      // 3 per block: lp, d beta, d tau
};

inline Plan make_plan(const Data& d, int64_t m0, int64_t m1) {
  if (m0 % block != 0 || m0 < 0 || m1 > d.M || m1 <= m0 || (m1 % block != 0 && m1 != d.M))
    throw std::runtime_error("choice: range must start and end on a block boundary");
  if ((m1 - m0) * d.J >= int64_t(UINT32_MAX)) throw std::runtime_error("choice: range too large for 32-bit entries");
  Plan pl;
  pl.d = &d, pl.m0 = m0, pl.m1 = m1;
  pl.nb = (m1 - m0 + block - 1) / block;
  const int64_t n = (m1 - m0) * d.J;
  const int32_t* pm = d.player.data() + m0 * d.J;
  pl.start.assign(d.P + 1, 0);
  for (int64_t k = 0; k < n; ++k) ++pl.start[pm[k] + 1];
  for (int64_t p = 0; p < d.P; ++p) pl.start[p + 1] += pl.start[p];
  pl.entry.resize(n);
  std::vector<int64_t> fill(pl.start.begin(), pl.start.end() - 1);
  for (int64_t k = 0; k < n; ++k) pl.entry[fill[pm[k]]++] = uint32_t(k);
  pl.dU.resize(n);
  pl.blk.resize(3 * pl.nb);
  return pl;
}

// Log likelihood of the plan's sets at (theta, beta, tau); grad[P] and the two scalar partials are overwritten.
inline double eval(Plan& pl, const double* theta, double beta, double tau, double* grad, double* g_beta,
                   double* g_tau) {
// Fused multiply-add within an expression, whatever the build's flags say: Stan compiles the model with
// -ffp-contract=off and the tools are built without it, and the two settings give different last bits.
#pragma clang fp contract(on)
  const Data& d = *pl.d;
  const int64_t J = d.J, G = d.G;
  const double* node = d.node.data();
  const double* logw = d.logw.data();

  // forward pass and per-entry partials, one block of sets per task
  tbb::parallel_for(tbb::blocked_range<int64_t>(0, pl.nb, 1), [&](const tbb::blocked_range<int64_t>& r) {
#pragma clang fp contract(on)
    std::vector<double> ws(J * (G + 1) + 2 * G);
    double* th = ws.data();
    double* p = th + J;      // G rows of J
    double* a = p + G * J;   // G
    double* e = a + G;       // G
    for (int64_t b = r.begin(); b < r.end(); ++b) {
      double lp = 0, sb = 0, st = 0;
      const int64_t mb = pl.m0 + b * block, me = std::min(mb + block, pl.m1);
      for (int64_t m = mb; m < me; ++m) {
        const int32_t* pm = &d.player[m * J];
        const double* xm = &d.x[m * J];
        for (int64_t j = 0; j < J; ++j) th[j] = theta[pm[j]];
        double amax = -INFINITY;
        for (int64_t g = 0; g < G; ++g) {
          const double slope = beta + tau * node[g];
          double* pg = p + g * J;
          double umax = -INFINITY;
          for (int64_t j = 0; j < J; ++j) {
            pg[j] = th[j] + slope * xm[j];
            umax = std::max(umax, pg[j]);
          }
          const double u0 = pg[0];
          double s = 0;
          for (int64_t j = 0; j < J; ++j) {
            pg[j] = std::exp(pg[j] - umax);
            s += pg[j];
          }
          const double inv = 1.0 / s;
          double ex = 0;
          for (int64_t j = 0; j < J; ++j) {
            pg[j] *= inv;
            ex += pg[j] * xm[j];
          }
          a[g] = logw[g] + (u0 - umax) - std::log(s);
          e[g] = xm[0] - ex;
          amax = std::max(amax, a[g]);
        }
        double s = 0;
        for (int64_t g = 0; g < G; ++g) s += std::exp(a[g] - amax);
        const double lpm = amax + std::log(s);
        lp += lpm;
        double* du = &pl.dU[(m - pl.m0) * J];
        for (int64_t j = 0; j < J; ++j) du[j] = 0;
        for (int64_t g = 0; g < G; ++g) {
          const double rg = std::exp(a[g] - lpm);
          const double* pg = p + g * J;
          for (int64_t j = 0; j < J; ++j) du[j] -= rg * pg[j];
          sb += rg * e[g];
          st += rg * node[g] * e[g];
        }
        du[0] += 1.0;
      }
      pl.blk[3 * b] = lp, pl.blk[3 * b + 1] = sb, pl.blk[3 * b + 2] = st;
    }
  });

  // gather each player's entries
  const int64_t* start = pl.start.data();
  const uint32_t* entry = pl.entry.data();
  const double* dU = pl.dU.data();
  tbb::parallel_for(tbb::blocked_range<int64_t>(0, d.P, 512), [&](const tbb::blocked_range<int64_t>& r) {
    for (int64_t q = r.begin(); q < r.end(); ++q) {
      double s = 0;
      for (int64_t k = start[q]; k < start[q + 1]; ++k) s += dU[entry[k]];
      grad[q] = s;
    }
  });

  double lp = 0, sb = 0, st = 0;
  for (int64_t b = 0; b < pl.nb; ++b) lp += pl.blk[3 * b], sb += pl.blk[3 * b + 1], st += pl.blk[3 * b + 2];
  *g_beta = sb, *g_tau = st;
  return lp;
}

}  // namespace choice
