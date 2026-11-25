"""Check a collector start row against its leased slot, deriving the match seed from policySeed.

batch_collect.mts seeds every explicit-slot match from the slot's policySeed alone (sha256 of its
decimal string, four big-endian uint16 words). A slot therefore keeps its seed on any device or
backend, and a slot without a precomputed matchSeedVector can still be checked exactly.
"""
import hashlib


def match_seed(policy_seed):
    digest = hashlib.sha256(str(policy_seed).encode()).digest()
    return [int.from_bytes(digest[offset:offset + 2], 'big') for offset in (0, 2, 4, 6)]


def check_start(actual, slot):
    """A started game must be exactly its leased slot: identity, families, actors and seed."""
    assert actual['slot'] == slot and actual['id'] == slot['id'], 'Start row is not its leased slot'
    assert actual['policySeed'] == slot['policySeed'], 'policySeed changed'
    assert actual['seed'] == match_seed(slot['policySeed']), 'Match seed is not derived from policySeed'
    assert slot.get('matchSeedVector', actual['seed']) == actual['seed'], 'Declared matchSeedVector disagrees'
    assert actual['families'] == slot['families'], 'Families changed'
    assert all(actual['actors'][side]['name'] == slot['models'][side] for side in ('p1', 'p2')), 'Actors changed'
