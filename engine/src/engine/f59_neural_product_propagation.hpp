#pragma once
#include <algorithm>
#include <cmath>

namespace f59 {
inline constexpr double epsilon = 1e-6;
inline double open_score(double u) { return std::clamp(u, epsilon, 1.0 - epsilon); }
struct Potentials { double proof, disproof; };
inline Potentials potentials(double u) { return {-std::log(u), -std::log1p(-u)}; }

inline double calibrate(double u, double temperature) {
    u = open_score(u);
    return open_score(1.0 / (1.0 + std::exp((std::log1p(-u) - std::log(u)) / temperature)));
}

// Stream distinct completed child edges. Child scores use the child player's perspective.
class Product {
    int anchor = -1;
    double best = 1.0, anchor_mass = 0.0, max_mass = 0.0, other_logs = 0.0;
public:
    void add(int move, int visits, double prior, double child_u) {
        if (visits <= 0) return;
        const double mass = visits + prior;
        max_mass = std::max(max_mass, mass);
        if (anchor < 0 || child_u < best || (child_u == best && move < anchor)) {
            if (anchor >= 0) other_logs += anchor_mass * std::log(best);
            best = child_u;
            anchor = move;
            anchor_mass = mass;
        } else {
            other_logs += mass * std::log(child_u);
        }
    }
    double score(double calibrated_leaf, double lambda) const {
        if (anchor < 0) return calibrated_leaf;
        if (best == 0.0 || best == 1.0) return 1.0 - best;
        return (1.0 - best) - (1.0 - lambda) * best * std::expm1(other_logs / max_mass);
    }
};

// Call after the host updates proof bounds. The child's mm stores signed product value.
template<class Node>
double backed_value(const Node& node, double calibrated_leaf, double lambda) {
    if (node.lo == node.hi) return node.lo;
    Product product;
    for (const auto& edge : node.edges) {
        if (edge.child)
            product.add(edge.move, edge.child->visits, edge.prior, (1.0 + edge.child->mm) / 2.0);
    }
    double u = open_score(product.score(calibrated_leaf, lambda));
    return std::clamp(2.0 * u - 1.0, double(node.lo), double(node.hi));
}

inline double blend(double mean, double pp, double alpha) { return (1.0-alpha)*mean + alpha*pp; }
inline double pure_score(double success, double prior, int occupied, double gamma) {
    return open_score(success) * std::pow(std::max(prior, 1e-15) / (1.0 + occupied), gamma);
}
// mean and pp are signed parent-edge values after virtual reservations.
// norm is the prior-weighted mean success over selectable edges at this node.
inline double hybrid_score(double mean, double pp, double alpha, double prior,
                           int occupied, double exploration, double norm) {
    const double success = open_score((1.0 + pp) / 2.0);
    return blend(mean, pp, alpha) + exploration * prior * (1.0 + success / norm)
                                    / (2.0 * (1.0 + occupied));
}
} // namespace f59
