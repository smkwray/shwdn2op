"""Execute the live advisor's displayed pick instead of the worker's own sample (opt-in per seat: member `pick`).

The companion shows Metamon's most probable legal action (apps/companion/src/battle-agent/liveMetamon.ts `shownPick`),
not its temperature-1 sample. Its input is the worker's reply field `actionProbabilities`
(scripts/metamon_port/action_probs.py `legal_distribution`): the stored 13-way distribution `last_dist`, restricted to
the legal indices of the pending proposal, renormalized, and summed over aliases by /choose token. The shown action is
the first by probability descending, then companion action ID ascending (`move:N|tera=0|1`, `switch:N`).

install(policy) wraps one client's propose: the worker still draws its own sample first (RNG path, redraws and the
Struggle/Recharge alias index stay unchanged), then the proposal becomes the shown choice, as when the player follows
the advice and the worker commits the player's action. A trapped re-choice shows the top action of the new legal set
from the same distribution, as the companion does on the re-proposal. Team preview never reaches propose: the shown lead
is the lead model's (lead_model.preview_order).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "metamon_port"))
from action_probs import choice_token, legal_distribution  # noqa: E402  the worker reply field's own computation

RULE = "uu-displayed-pick@1:legal-renormalized-top-then-action-id"


def action_id(token):
    """Companion LegalAction.id for a /choose token (apps/extension/lib/showdown-parser.js)."""
    parts = token.split()
    if parts[0] == "move" and len(parts) in (2, 3) and (len(parts) == 2 or parts[2] == "terastallize"):
        return f"move:{int(parts[1])}|tera={int(len(parts) == 3)}"
    if parts[0] == "switch" and len(parts) == 2:
        return f"switch:{int(parts[1])}"
    raise ValueError(f"Unsupported choice token: {token}")


def ranked(distribution):
    """liveMetamon.ts `ranked`: probability descending, then action ID ascending."""
    return sorted(distribution.items(), key=lambda row: (-row[1], row[0]))


def shown(probs, mapping):
    """(shown structural choice, companion-keyed distribution) for one pending proposal."""
    distribution = {action_id(token): p for token, p in legal_distribution(probs, mapping).items()}
    top = ranked(distribution)[0][0]
    choices = {action_id(choice_token(choice)): choice for choice, _ in mapping}
    return dict(choices[top]), distribution


def install(policy):
    if getattr(policy, "pick_rule", None) is not None:
        raise ValueError("One pick rule per client")
    propose = policy.propose

    def displayed(battle, request, rechoose=False):
        sampled = propose(battle, request, rechoose)
        choice, _ = shown(policy.last_dist.probs[0, -1, -1].float().cpu().tolist(), policy.pending[1])
        policy.last_pick = {"sampled": sampled, "shown": choice}
        return choice

    policy.propose, policy.pick_rule = displayed, RULE
    return policy
