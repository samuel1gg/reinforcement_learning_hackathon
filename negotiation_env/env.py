import random

class DiplomaticNegotiationEnv:
    def __init__(self):
        self.max_rounds = 10
        self.reset()

    def reset(self):
        self.round = 0
        self.done = False
        self.relationship = 70.0
        self.agent_priorities = self._random_priorities()
        self.opp_priorities = self._random_priorities()
        self.opp_tariff_threshold = random.uniform(25, 45)
        self.opp_tech_desire = random.uniform(0.5, 0.9)
        self.opp_quota_threshold = random.uniform(55, 75)
        self.current_proposal = {"tariff": 50, "tech_transfer": False, "quota": 50}
        self.history = []
        return self._obs("Negotiation started. Make your first proposal.")

    def _random_priorities(self):
        w = [random.random() for _ in range(3)]
        s = sum(w)
        return {"tariff": w[0]/s, "tech": w[1]/s, "quota": w[2]/s}

    def _obs(self, message):
        return {
            "round": self.round,
            "max_rounds": self.max_rounds,
            "proposal": self.current_proposal,
            "relationship": self.relationship,
            "your_priorities": self.agent_priorities,
            "history": self.history[-3:],
            "message": message,
            "done": self.done
        }

    def step(self, action: dict):
        if self.done:
            return self._obs("Episode over."), 0.0, True
        self.round += 1
        action_type = action.get("type", "propose")
        if action_type == "walk_away":
            self.done = True
            return self._obs("Agent walked away. No deal."), -5.0, True
        if action_type == "accept":
            reward = self._agent_reward(self.current_proposal)
            self.done = True
            return self._obs("Agent accepted!"), reward, True
        proposal = {
            "tariff": max(0, min(100, int(action.get("tariff", 50)))),
            "tech_transfer": bool(action.get("tech_transfer", False)),
            "quota": max(0, min(100, int(action.get("quota", 50))))
        }
        self.history.append({"round": self.round, "agent": proposal})
        opp_response = self._opponent_respond(proposal)
        if opp_response["accepted"]:
            self.current_proposal = proposal
            self.done = True
            return self._obs("Opponent accepted!"), self._agent_reward(proposal), True
        else:
            counter = opp_response["counter"]
            self.current_proposal = counter
            self.relationship = max(0, self.relationship - random.uniform(2, 5))
            self.history[-1]["opponent_counter"] = counter
            if self.round >= self.max_rounds:
                self.done = True
                return self._obs("Max rounds. No deal."), -3.0, True
            return self._obs(f"Opponent rejected. Counter: {counter}"), -0.1, False

    def _opponent_respond(self, proposal):
        score = 0.0
        if proposal["tariff"] <= self.opp_tariff_threshold:
            score += self.opp_priorities["tariff"]
        if proposal["tech_transfer"]:
            score += self.opp_priorities["tech"] * self.opp_tech_desire * 2
        if proposal["quota"] >= self.opp_quota_threshold:
            score += self.opp_priorities["quota"]
        if score >= random.uniform(0.4, 0.65):
            return {"accepted": True, "counter": None}
        counter = {
            "tariff": max(0, proposal["tariff"] - random.randint(5, 15)),
            "tech_transfer": True if random.random() < self.opp_tech_desire else proposal["tech_transfer"],
            "quota": min(100, proposal["quota"] + random.randint(5, 15))
        }
        return {"accepted": False, "counter": counter}

    def _agent_reward(self, deal):
        tariff_score = deal["tariff"] / 100
        tech_score = 0.0 if deal["tech_transfer"] else 1.0
        quota_score = 1.0 - deal["quota"] / 100
        score = (
            self.agent_priorities["tariff"] * tariff_score +
            self.agent_priorities["tech"] * tech_score +
            self.agent_priorities["quota"] * quota_score
        )
        round_bonus = (self.max_rounds - self.round) / self.max_rounds * 0.5
        rel_bonus = self.relationship / 100 * 0.3
        return round(score * 5 + round_bonus + rel_bonus, 3)
