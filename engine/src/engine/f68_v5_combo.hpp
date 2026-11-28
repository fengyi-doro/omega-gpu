// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "f59_neural_product_propagation.hpp"
#include "f62_heterogeneous_poe.hpp"
#include <array>
#include <limits>

namespace f68 {
inline constexpr double lambda = .50, alpha = .20, temperature = 1.5;
inline constexpr f62::Weights weights{.75, .50, 4., 3.};

// B24 is in the canonical frame. Mix9 is in physical board order.
template<class Logits, class Map>
void root_policy(Logits& logits, const float* mix, const Map& canonical) {
    for (int m = 0; m < 225; ++m) {
        auto& z = logits[canonical[m]];
        z = f62::policy_logit(z, mix[m], weights);
    }
}
inline double frontier(double signed_value) {
    return f59::calibrate((1. + signed_value) * .5, temperature);
}
template<class Node>
double backup(const Node& n) {
    return f59::backed_value(n, n.frontier68, n.damping68);
}

struct Terms { double q, pp; int occupied; };
template<class Node>
Terms terms(const Node& n, const Node* c, double fpu, bool virtual_loss) {
    const int visits = c ? c->visits : 0, wait = c && virtual_loss ? c->pending : 0;
    const double lo = c ? -c->hi : -1., hi = c ? -c->lo : 1.;
    const double base = n.mean() - fpu;
    double q = visits ? -c->mean() : std::clamp(base, lo, hi);
    double pp = visits ? -c->mm : q;
    if (wait) {
        const double loss = wait * std::clamp(base - .12, lo, hi);
        q = (q * visits + loss) / (visits + wait);
        pp = (pp * visits + loss) / (visits + wait);
    }
    return {q, pp, visits + wait};
}
template<class Node, class Edge>
double recommendation(const Node& n, const Edge& e, double fpu) {
    const auto t = terms(n, e.child.get(), fpu, false);
    return f59::blend(t.q, t.pp, alpha);
}
// Use the same exact-proof admissibility and effective F20 priors as the host.
template<class Node, class Prior, class Allowed>
void scores(Node& n, Prior prior, Allowed allowed, double explore, double fpu,
            std::array<double,225>& out) {
    struct Item { Terms t; double prior; int move; };
    std::array<Item,225> items;
    int size = 0;
    double mass = 0., weighted = 0.;
    out.fill(-std::numeric_limits<double>::infinity());
    for (auto& e : n.edges) {
        if (!allowed(e)) continue;
        auto t = terms(n, e.child.get(), fpu, true);
        const double p = prior(e);
        items[size++] = {t, p, e.move};
        mass += p;
        weighted += p * f59::open_score((1. + t.pp) * .5);
    }
    const double norm = mass > 0. ? weighted / mass : 1.;
    for (int j = 0; j < size; ++j) {
        const auto& i = items[j];
        out[i.move] = f59::hybrid_score(i.t.q, i.t.pp, alpha, i.prior,
                                        i.t.occupied, explore, norm);
    }
}
} // namespace f68
