// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "research/pn_mcts_menger.hpp"
#include "research/f31_tropical_threat_metric.hpp"

namespace omega {
struct HardThreats {
    f22::Verdict defence;
    f31::Witness attack;
};
inline HardThreats hardThreats(const f17::Board& board,int side,f17::Rule rule) {
    auto attack=f31::winInTwo(board,side,rule);
    if(attack.gain>=0)return {{},attack};
    auto family=f22::prepare(board,rule,side);
    return {f22::decide(family,f22::intersect(family)),{}};
}
// Called for real legal defences only. A full board or an immediate defensive
// five ends the game before an attacker can use a two-move certificate.
inline f31::Witness refuteInTwo(const f17::Board& board,int move,int side,f17::Rule rule) {
    auto child=board.with(move,side);
    if(child.occupied().count()==225 || f17::detail::wonHere(child,move,side,rule))return {};
    return f31::winInTwo(child,1-side,rule);
}
}
