"""Generation training-data binding: family cap in the trainer's real sampler weights, and family independence.

`check SPEC OUT` is the production entry point. From a registered spec (`uu-generation-data-spec@1`, every key
required) and the frozen eligible manifest written by filter_families.py it:

1. composes the existing preflight (filter_families.validate_training_data: complete manifest, collection panel,
   retained producer, exact payload bytes, both seats approved, reserved diagnostics) with the training deny index
   (whole battle and payload SHA);
2. re-resolves BOTH observed rosters of every training battle from the payload against the collection allowlist
   (filter_families.family_map/roster_family over the pool catalog); unknown, ambiguous, form-collapsed or
   non-collection rosters fail, and so does any disagreement with the manifest row or the declared slot;
3. fails if any training family meets a forbidden source: exact family hash for every source, plus roster lineage
   (>= 5 of 6 shared species, the certification near-duplicate rule) where the source's rosters are known.
   A downstream block that publishes only its exclusion list is checked by contract: every training family must
   be listed there;
4. builds the sampler: one metamon custom-replay directory per opponentGroup x learnerSeat stratum, weight =
   group weight / 2, written as the dataset YAML the trainer must load; per-file probability is weight / files
   (the native MixtureOfDatasets choice, then random.choice inside the directory);
5. computes, in exact rational arithmetic, the realized group/seat/stratum/family cells, every family's share of
   sampled POVs (own roster), the inverse concentration, and the data-sized exposure; every bound fails loudly.

`generation_train.py --data-binding RECEIPT` re-derives the per-file probabilities from the live amago dataset
objects (weights and manifest-resolved file lists) and re-checks the same bounds at start and after every weight
update. Nothing is defaulted: a missing key, source, row or file raises.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

SPEC_SCHEMA = 'uu-generation-data-spec@1'
RECEIPT_SCHEMA = 'uu-generation-data-binding@1'
FAMILY_LIST_SCHEMA = 'uu-family-reservation@1'
SPEC_KEYS = {'schema', 'manifest', 'panel', 'pool', 'slots', 'denyIndex', 'split', 'opponentGroups', 'learnerSeats',
             'minimumBattles', 'minimumPOVs', 'minimumBattlesPerStratum', 'familyCap', 'exposure', 'forbidden'}
CAP_KEYS = {'maxSampledPOVShare', 'minEffectiveFamilies'}
EXPOSURE_KEYS = {'maxMeanPasses', 'effectiveBatch', 'stepsPerEpoch'}
SOURCE_KEYS = {'category', 'path', 'sha256', 'reader', 'relation'}
READERS = {'historical', 'panel:collection', 'panel:progress', 'panel:excludedCertificationFamilies',
           'attempt1-reservations', 'exclusions', 'family-list', 'progress-master'}
PROGRESS_SPEC_SCHEMA = 'uu-generation-progress-spec@1'
PROGRESS_SPEC_KEYS = {'schema', 'panel', 'pool', 'candidates', 'salt', 'screens', 'forbidden', 'heldOut'}
HELD_OUT_KEYS = {'category', 'path', 'sha256'}
RELATIONS = {'disjoint', 'disjoint-lineage', 'excludes-training'}
NEAR_SHARED = 5  # cert_supply.NEAR_SHARED: two rosters sharing >= 5 of 6 species are one lineage
LEGAL_MASK = 'request-legal-sidecar'  # identity legalMask: training masks from legal_sidecar.py sidecars
LIVE_FLOAT_TOLERANCE = 1e-12  # float rendering of exact rational weights only; every bound is checked on both


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    return sha(Path(path).read_bytes())


def _bound(binding, name, root):
    if not isinstance(binding, dict) or set(binding) != {'path', 'sha256'}:raise ValueError(f'{name}: path and sha256 required')
    path = (root/binding['path']) if not Path(binding['path']).is_absolute() else Path(binding['path'])
    content = path.read_bytes()
    if sha(content) != binding['sha256']:raise ValueError(f'{name} drift')
    return path, content


def _fraction(value, name):
    if not isinstance(value, str):raise ValueError(f'{name} must be an exact decimal or ratio string')
    result = Fraction(value)
    if result <= 0:raise ValueError(f'{name} must be positive')
    return result


def load_spec(path):
    path = Path(path);content = path.read_bytes();spec = json.loads(content)
    if spec.get('schema') != SPEC_SCHEMA or set(spec) != SPEC_KEYS:
        raise ValueError(f'{SPEC_SCHEMA} with exactly {sorted(SPEC_KEYS)} required')
    groups = {g:_fraction(w, f'opponentGroups.{g}') for g, w in spec['opponentGroups'].items()}
    if not groups or sum(groups.values()) != 1:raise ValueError('Opponent group weights must sum exactly to 1')
    if spec['learnerSeats'] != ['p1', 'p2']:raise ValueError('Paired learner seats p1/p2 required')
    for key in ('minimumBattles', 'minimumPOVs', 'minimumBattlesPerStratum'):
        if type(spec[key]) is not int or spec[key] < 1:raise ValueError(f'{key} must be a positive integer')
    if spec['split'] != 'train':raise ValueError('Training split required')
    if not isinstance(spec['familyCap'], dict) or set(spec['familyCap']) != CAP_KEYS:raise ValueError(f'familyCap needs {sorted(CAP_KEYS)}')
    cap = _fraction(spec['familyCap']['maxSampledPOVShare'], 'maxSampledPOVShare')
    floor = _fraction(spec['familyCap']['minEffectiveFamilies'], 'minEffectiveFamilies')
    if cap >= 1:raise ValueError('Family cap must bind below one')
    if not isinstance(spec['exposure'], dict) or set(spec['exposure']) != EXPOSURE_KEYS:raise ValueError(f'exposure needs {sorted(EXPOSURE_KEYS)}')
    for key in EXPOSURE_KEYS:
        if type(spec['exposure'][key]) is not int or spec['exposure'][key] < 1:raise ValueError(f'exposure.{key} must be a positive integer')
    if not isinstance(spec['forbidden'], list) or not spec['forbidden']:raise ValueError('Forbidden family sources required')
    for source in spec['forbidden']:
        if set(source) != SOURCE_KEYS or source['reader'] not in READERS or source['relation'] not in RELATIONS:
            raise ValueError(f'Forbidden source needs {sorted(SOURCE_KEYS)}, a known reader and relation: {source.get("category")}')
    if len({s['category'] for s in spec['forbidden']}) != len(spec['forbidden']):raise ValueError('Duplicate forbidden category')
    return spec, sha(content), dict(groups=groups, cap=cap, floor=floor)


def read_families(source, content, collection):
    """Family hashes (and rosters where the source publishes them) of one forbidden source."""
    data = json.loads(content);reader = source['reader'];rosters = {}
    if reader == 'historical':
        if data.get('schema') != 'uu-certification-historical-uses@1':raise ValueError('Historical uses schema required')
        # The historical registry covers the whole retired pool, collection included. Training on collection
        # families is the declared design; every other historically used family is forbidden.
        families = set(data['excludedFamilies']) - collection
    elif reader.startswith('panel:'):
        if data.get('schema') != 'uu-progress-panel@1':raise ValueError('Progress panel schema required')
        field = reader.split(':')[1]
        if field in ('progress', 'collection'):
            rosters = {r['family']:r['key'] for r in data[field]}
            families = set(rosters)
        else:families = set(data[field])
    elif reader == 'attempt1-reservations':
        # Attempt-2 supply's monotone reservation of attempt-1: only the block identities, never rosters.
        families = {h for h, category in data['families'].items() if category == 'attempt1Manifest'}
    elif reader == 'exclusions':
        if data.get('schema') not in ('cert-a1-supply-exclusions@1', 'cert-a2-supply-exclusions@1'):raise ValueError('Supply exclusions schema required')
        families = set(data['families'])
    elif reader == 'family-list':
        if data.get('schema') != FAMILY_LIST_SCHEMA or data.get('complete') is not True:raise ValueError(f'Complete {FAMILY_LIST_SCHEMA} required')
        families = set(data['families'])
        if len(families) != len(data['families']):raise ValueError('Duplicate reserved family')
    elif reader == 'progress-master':
        if data.get('schema') != 'uu-generation-progress-master@1':raise ValueError('Progress master schema required')
        rows = [r for screen in data['progressFamilies']['screens'].values() for r in screen]
        rosters = {r['family']:r['key'] for r in rows}
        families = set(rosters)
    else:raise ValueError(reader)
    if any(not isinstance(h, str) or len(h) != 64 or set(h) - set('0123456789abcdef') for h in families):
        raise ValueError(f'{source["category"]}: malformed family hash')
    if source['relation'] != 'excludes-training' and not families:raise ValueError(f'{source["category"]}: empty forbidden source')
    for family, key in rosters.items():
        if sha(key.encode()) != family:raise ValueError(f'{source["category"]}: roster key is not the family hash')
    if source['relation'] == 'disjoint-lineage' and set(rosters) != families:
        raise ValueError(f'{source["category"]}: lineage relation needs every roster')
    return families, rosters


def shared_species(a, b):
    return len(set(a.split('|')) & set(b.split('|')))


def check_forbidden(sources, root, training, roster_of, collection):
    """Exact-hash and lineage disjointness of a checked family set from every forbidden source."""
    results = []
    for source in sources:
        _, content = _bound({'path':source['path'], 'sha256':source['sha256']}, source['category'], root)
        families, rosters = read_families(source, content, collection)
        row = {'category':source['category'], 'reader':source['reader'], 'relation':source['relation'],
               'sha256':source['sha256'], 'families':len(families)}
        if source['relation'] == 'excludes-training':
            missing = training - families
            if missing:raise ValueError(f'{source["category"]}: {len(missing)} checked families not excluded downstream')
            row['checkedFamiliesListed'] = len(training)
        else:
            hit = training & families
            if hit:raise ValueError(f'{source["category"]}: {len(hit)} checked families intersect')
            row['exactIntersection'] = 0
            if source['relation'] == 'disjoint-lineage':
                near = [(f, g) for f in training for g, key in rosters.items()
                        if shared_species(roster_of[f], key) >= NEAR_SHARED]
                if near:raise ValueError(f'{source["category"]}: {len(near)} checked/forbidden roster pairs share >= {NEAR_SHARED} species')
                row['lineagePairsChecked'] = len(training)*len(rosters)
        results.append(row)
    return results


def read_payload(path):
    import lz4.frame
    return json.loads(lz4.frame.decompress(Path(path).read_bytes()))


def independence(spec, root, manifest_path, manifest, panel_path, panel, directories):
    """Deliverable: family-independence leakage check composed with the existing preflight and deny index."""
    from filter_families import family_map, reserve_manifest, roster_family, validate_training_data
    preflight = validate_training_data(manifest_path, panel_path, directories)
    allowed = {r['family'] for r in panel['collection']}
    collection_keys = {r['family']:r['key'] for r in panel['collection']}
    if any(sha(k.encode()) != f for f, k in collection_keys.items()):raise ValueError('Collection key is not the family hash')
    pool_path, pool = _bound(spec['pool'], 'pool', root)
    from poke_env.environment.pokemon import Pokemon
    from metamon.backend.replay_parser.str_parsing import pokemon_name
    normalize = lambda species:pokemon_name(Pokemon(gen=9, species=species).base_species)
    mapping, _ = family_map(pool, panel, normalize)
    ambiguous = sum(len(v) > 1 and bool(v & allowed) for v in mapping.values())
    deny_path, _ = _bound(spec['denyIndex'], 'denyIndex', root)
    deny = json.loads(deny_path.read_bytes())
    denied = reserve_manifest(deny_path, spec['denyIndex']['sha256'])['fileSha256s']
    denied_battles = {b['battleTag'] for b in deny['battles']}
    denied = set(denied)
    rows, battles = manifest['kept'], defaultdict(list)
    for row in rows:battles[(row['block'], row['battle_tag'])].append(row)
    resolved = 0
    for (block, tag), pair in battles.items():
        if tag in denied_battles:raise ValueError('Deny-index battle entered training')
        if len(pair) != 2 or {r['player'] for r in pair} != {'p1', 'p2'}:raise ValueError('Training battle must keep both seats')
        families = {}
        for row in pair:
            if row['sha256'] in denied:raise ValueError('Deny-index payload entered training')
            path = (manifest_path.parent/f'pile-{row["sourcePile"]}/UUKakuna/metamon/gen9uu'/row['file'])
            family, problem = roster_family(read_payload(path)['states'][0], mapping, allowed)
            if problem:raise ValueError(f'Observed roster rejected: {problem}')
            if family != row['family']:raise ValueError('Observed roster disagrees with the manifest family')
            families[row['player']] = family;resolved += 1
        for row in pair:
            if row['opponent_family'] != families['p2' if row['player'] == 'p1' else 'p1']:
                raise ValueError('Opponent family disagrees with the paired observed roster')
    training = {r['family'] for r in rows}
    if not training <= allowed:raise ValueError('Training family outside the collection allowlist')
    return {'preflight':preflight, 'observedRostersResolved':resolved, 'battles':len(battles),
            'trainingFamilies':len(training), 'collectionAllowlist':len(allowed),
            'catalogRostersAmbiguousWithAllowlist':ambiguous, 'denyIndex':{'sha256':spec['denyIndex']['sha256'],
            'povs':len(denied), 'battles':len(denied_battles), 'payloadIntersection':0, 'battleIntersection':0},
            'forbidden':check_forbidden(spec['forbidden'], root, training, collection_keys, set(collection_keys))}, training


def ratio(value):
    return f'{value.numerator}/{value.denominator}'


def slot_index(slots):
    by_id = {}
    for slot in slots:
        if slot['id'] in by_id:raise ValueError('Duplicate slot id')
        by_id[slot['id']] = slot
    return by_id


def stratum_of(slot_by_id, battle_tag, split, groups):
    """A training battle's sampler stratum (opponentGroup, learnerSeat), read from its declared slot.

    The seat is the slot's learner seat, never a POV's own player: both POVs of a battle share one stratum."""
    slot = slot_by_id.get(battle_tag)
    if slot is None:raise ValueError('Training battle has no declared slot')
    if slot['split'] != split or slot['opponentGroup'] not in groups or slot['learnerSeat'] not in ('p1', 'p2'):
        raise ValueError('Training battle outside the declared split, group or seat')
    return slot['opponentGroup'], slot['learnerSeat']


def mixture(spec, limits, manifest_path, manifest, slots):
    """Deliverable: realized cells and per-family share under the exact sampler weights."""
    by_id = slot_index(slots)
    groups, rows = limits['groups'], manifest['kept']
    directories = defaultdict(list);battles = defaultdict(list);pile_strata = defaultdict(set)
    for row in rows:
        pile_strata[row['sourcePile']].add(stratum_of(by_id, row['battle_tag'], spec['split'], groups))
        slot = by_id[row['battle_tag']]
        if slot['families'][row['player']] != row['family']:raise ValueError('Observed family disagrees with the declared slot')
        directories[row['sourcePile']].append((row, slot));battles[(row['block'], row['battle_tag'])].append(row)
    if any(len(pair) != 2 or len({r['sourcePile'] for r in pair}) != 1 for pair in battles.values()):
        raise ValueError('Both POVs of each battle must share one sampler directory')
    strata, plan = {}, []
    for pile, members in sorted(directories.items()):
        cells = set(pile_strata[pile])
        if len(cells) != 1:raise ValueError(f'Sampler directory pile-{pile} mixes strata; one stratum per directory required')
        stratum = cells.pop()
        if stratum in strata:raise ValueError(f'Stratum {stratum} split across directories')
        strata[stratum] = pile
        root = (manifest_path.parent/f'pile-{pile}/UUKakuna/metamon').resolve()
        names = sorted(r['file'] for r, _ in members)
        plan.append({'pile':pile, 'root':str(root), 'opponentGroup':stratum[0], 'learnerSeat':stratum[1],
                     'weight':groups[stratum[0]]/2, 'files':len(names), 'battles':len(names)//2,
                     'filesSha256':sha('\n'.join(names).encode())})
    expected = {(g, s) for g in groups for s in ('p1', 'p2')}
    if set(strata) != expected:raise ValueError(f'Missing strata: {sorted(expected-set(strata))}')
    probability = {d['pile']:d['weight']/d['files'] for d in plan}
    return plan, probability, directories


def cells_and_bounds(spec, limits, plan, probability, directories):
    """Realized counts, exact family shares and every registered bound."""
    groups = limits['groups']
    battles = sum(d['battles'] for d in plan);povs = sum(d['files'] for d in plan)
    stratum_battles = {f'{d["opponentGroup"]}|{d["learnerSeat"]}':d['battles'] for d in plan}
    group_mass = defaultdict(Fraction);seat_mass = defaultdict(Fraction)
    share = defaultdict(Fraction);counts = defaultdict(Counter);cells = Counter()
    for pile, members in directories.items():
        for row, slot in members:
            p = probability[pile];role = 'learner' if row['player'] == slot['learnerSeat'] else 'opponent'
            group_mass[slot['opponentGroup']] += p;seat_mass[(slot['opponentGroup'], slot['learnerSeat'])] += p
            share[row['family']] += p;counts[row['family']][role] += 1
            cells[(row['family'], role, slot['learnerSeat'], slot['opponentGroup'])] += 1
    failures = []
    if sum(share.values()) != 1:failures.append('Sampler probabilities do not sum exactly to one')
    for g, w in groups.items():
        if group_mass[g] != w:failures.append(f'Group {g} sampled mass {ratio(group_mass[g])} != {ratio(w)}')
        if seat_mass[(g, 'p1')] != seat_mass[(g, 'p2')]:failures.append(f'Group {g} learner seats unequal in sampled mass')
    if battles < spec['minimumBattles']:failures.append(f'{battles} battles < {spec["minimumBattles"]}')
    if povs < spec['minimumPOVs']:failures.append(f'{povs} POVs < {spec["minimumPOVs"]}')
    small = {k:v for k, v in stratum_battles.items() if v < spec['minimumBattlesPerStratum']}
    if small:failures.append(f'Strata below {spec["minimumBattlesPerStratum"]} battles: {small}')
    largest = max(share.values());effective = 1/sum(v*v for v in share.values())
    over = sorted(f for f, v in share.items() if v > limits['cap'])
    if over:failures.append(f'{len(over)} families exceed the cap {ratio(limits["cap"])}; largest {float(largest):.6f}')
    if effective < limits['floor']:failures.append(f'Effective families {float(effective):.3f} < {ratio(limits["floor"])}')
    exposure = spec['exposure']
    updates = exposure['stepsPerEpoch']*((exposure['maxMeanPasses']*povs)//(exposure['effectiveBatch']*exposure['stepsPerEpoch']))
    if updates < 1:failures.append('Data-sized exposure gives zero updates')
    sampled = updates*exposure['effectiveBatch']
    if sampled > exposure['maxMeanPasses']*povs:failures.append('Sampled POVs exceed the mean-pass cap')
    if failures:raise ValueError('; '.join(failures))
    return {'battles':battles, 'povs':povs, 'strata':stratum_battles,
            'groupBattles':{g:sum(v for k, v in stratum_battles.items() if k.startswith(g+'|')) for g in groups},
            'learnerSeatBattles':{s:sum(v for k, v in stratum_battles.items() if k.endswith('|'+s)) for s in ('p1', 'p2')},
            'groupSampledMass':{g:ratio(v) for g, v in group_mass.items()},
            'familyCells':[{'family':f, 'role':r, 'learnerSeat':s, 'opponentGroup':g, 'povs':n}
                           for (f, r, s, g), n in sorted(cells.items())],
            'families':{f:{'learnerPOVs':counts[f]['learner'], 'opponentPOVs':counts[f]['opponent'],
                           'sampledShare':ratio(v), 'sampledShareFloat':float(v)} for f, v in sorted(share.items())},
            'familyCount':len(share), 'maxSampledPOVShare':float(largest), 'minSampledPOVShare':float(min(share.values())),
            'effectiveFamilies':float(effective), 'cap':{'maxSampledPOVShare':ratio(limits['cap']),
            'minEffectiveFamilies':ratio(limits['floor'])},
            'exposure':{'updates':updates, 'sampledPOVs':sampled, 'meanPasses':sampled/povs,
                        'maxFileExpectedPasses':float(max(probability.values())*sampled)}}


def dataset_yaml(plan):
    lines = ['replay_weight: 0.0', 'formats: [gen9uu]', 'custom_replays:']
    for d in plan:lines += [f'  - dir: {d["root"]}', f'    weight: {float(d["weight"])!r}']
    return ('\n'.join(lines)+'\n').encode()


def sampler_plan(spec, limits, manifest_path, manifest, slots):
    plan, probability, members = mixture(spec, limits, manifest_path, manifest, slots)
    return plan, cells_and_bounds(spec, limits, plan, probability, members)


def write_binding(out, spec_path, spec_sha, spec, plan, cells, leakage):
    out = Path(out);out.mkdir(parents=True, exist_ok=False)
    (out/'dataset.yaml').write_bytes(dataset_yaml(plan))
    receipt = {'schema':RECEIPT_SCHEMA, 'status':'PASS', 'spec':{'path':str(spec_path), 'sha256':spec_sha},
               'manifestSha256':spec['manifest']['sha256'], 'panelSha256':spec['panel']['sha256'],
               'slotsSha256':spec['slots']['sha256'], 'producerSha256':sha_file(__file__),
               'datasetConfig':{'path':str((out/'dataset.yaml').resolve()), 'sha256':sha_file(out/'dataset.yaml')},
               'directories':[{**d, 'weight':ratio(d['weight'])} for d in plan], 'mixture':cells,
               'independence':leakage}
    (out/'receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True)+'\n')
    return receipt


def check(spec_path, out):
    spec_path = Path(spec_path).resolve();spec, spec_sha, limits = load_spec(spec_path);root = spec_path.parent
    manifest_path, content = _bound(spec['manifest'], 'manifest', root);manifest_path = manifest_path.resolve()
    manifest = json.loads(content)
    panel_path, panel_bytes = _bound(spec['panel'], 'panel', root);panel = json.loads(panel_bytes)
    _, slot_bytes = _bound(spec['slots'], 'slots', root);slots = json.loads(slot_bytes)
    piles = sorted({r['sourcePile'] for r in manifest['kept']})
    directories = [(manifest_path.parent/f'pile-{p}/UUKakuna/metamon').resolve() for p in piles]
    plan, cells = sampler_plan(spec, limits, manifest_path, manifest, slots)
    leakage, _ = independence(spec, root, manifest_path, manifest, panel_path, panel, directories)
    return write_binding(out, spec_path, spec_sha, spec, plan, cells, leakage)


# ---------------------------------------------------------------- progress families

def progress_families(spec_path):
    """Progress screen families: retired, never-trained candidates, lineage-clean against every training roster,
    exact- and lineage-disjoint from each forbidden source and listed by every downstream exclusion; split in a
    salted SHA-256 order into the registered screens. Shortfall raises with the count available."""
    spec_path = Path(spec_path).resolve();spec_bytes = spec_path.read_bytes();spec = json.loads(spec_bytes)
    root = spec_path.parent
    if spec.get('schema') != PROGRESS_SPEC_SCHEMA or set(spec) != PROGRESS_SPEC_KEYS:
        raise ValueError(f'{PROGRESS_SPEC_SCHEMA} with exactly {sorted(PROGRESS_SPEC_KEYS)} required')
    _, panel_bytes = _bound(spec['panel'], 'panel', root);panel = json.loads(panel_bytes)
    _, pool_bytes = _bound(spec['pool'], 'pool', root)
    if sha(pool_bytes) != panel['poolManifestSha256']:raise ValueError('Pool manifest drift')
    keys = {f['sha256']:f['key'] for f in json.loads(pool_bytes)['families']}
    if any(sha(k.encode()) != h for h, k in keys.items()):raise ValueError('Pool key is not the family hash')
    if spec['candidates'] != 'panel:excludedCertificationFamilies':raise ValueError('Retired panel families are the only candidate source')
    training = {r['family']:r['key'] for r in panel['collection']}
    # Held-out families are never used for selection (AGENTS.md), spent or not: drop every family of every
    # registered held-out paired-slot spec before ordering, and require each to stay listed by every
    # downstream exclusion so it can never re-enter a held-out or certification block.
    if not isinstance(spec['heldOut'], list) or not spec['heldOut']:raise ValueError('Held-out specs required')
    held_out = set()
    for source in spec['heldOut']:
        if set(source) != HELD_OUT_KEYS:raise ValueError(f'Held-out source needs {sorted(HELD_OUT_KEYS)}')
        _, held_bytes = _bound({'path':source['path'], 'sha256':source['sha256']}, source['category'], root);held = json.loads(held_bytes)
        if held.get('schema') != 'uu-paired-slot@1' or held.get('split') != 'held-out':raise ValueError(f'{source["category"]}: held-out paired-slot spec required')
        families = {f['family'] for f in held['families']}
        if not families:raise ValueError(f'{source["category"]}: empty held-out spec')
        held_out |= families
    candidates = sorted(set(panel['excludedCertificationFamilies']) - held_out)
    if set(candidates) & set(training):raise ValueError('Candidate overlaps training')
    near = [h for h in candidates if max(shared_species(keys[h], k) for k in training.values()) >= NEAR_SHARED]
    clean = [h for h in candidates if h not in near]
    screens = spec['screens']
    if not isinstance(screens, dict) or not screens or any(type(n) is not int or n < 3 for n in screens.values()):
        raise ValueError('Screens need at least three families each')
    if not isinstance(spec['salt'], str) or not spec['salt']:raise ValueError('Salt required')
    if sum(screens.values()) > len(clean):
        raise ValueError(f'Only {len(clean)} lineage-clean progress families; screens need {sum(screens.values())}')
    order = sorted(clean, key=lambda h:sha(f'{spec["salt"]}:{h}'.encode()))
    proof = check_forbidden(spec['forbidden'], root, set(clean), keys, set(training))
    barred = [s for s in spec['forbidden'] if s['relation'] == 'excludes-training']
    if not barred:raise ValueError('At least one downstream exclusion must list the held-out families')
    for source in barred:
        _, source_bytes = _bound({'path':source['path'], 'sha256':source['sha256']}, source['category'], root)
        missing = held_out - read_families(source, source_bytes, set(training))[0]
        if missing:raise ValueError(f'{source["category"]}: {len(missing)} held-out families not excluded downstream')
    chosen, start = {}, 0
    for name, count in screens.items():
        chosen[name] = [{'family':h, 'key':keys[h]} for h in order[start:start+count]];start += count
    return {'schema':'uu-generation-progress-families@1', 'spec':{'path':str(spec_path), 'sha256':sha(spec_bytes)},
            'producerSha256':sha_file(__file__), 'heldOutExcluded':len(held_out), 'heldOutBarredBy':[s['category'] for s in barred],
            'candidates':len(candidates), 'lineageNearDuplicatesOfTraining':len(near),
            'lineageClean':len(clean), 'unassigned':len(clean)-start, 'trainingFamilies':len(training),
            'nearShared':NEAR_SHARED, 'order':f'sha256("{spec["salt"]}:"+family)', 'screens':chosen, 'forbidden':proof}


# ---------------------------------------------------------------- trainer binding

def load_receipt(path, expected_sha):
    content = Path(path).read_bytes()
    if sha(content) != expected_sha:raise ValueError('Data binding receipt differs from the frozen identity')
    receipt = json.loads(content)
    if receipt.get('schema') != RECEIPT_SCHEMA or receipt.get('status') != 'PASS':raise ValueError('Passing data binding receipt required')
    return receipt


def bind_loader(receipt, membership, trainer_arguments):
    """The manifest-resolved loader set and the dataset YAML the trainer loads must be the receipt's."""
    if membership['manifestSha256'] != receipt['manifestSha256']:raise ValueError('Loader manifest differs from the data binding')
    expected = {d['root']:d['files'] for d in receipt['directories']}
    if membership['resolvedFiles'] != expected:raise ValueError('Loader resolved files differ from the data binding')
    if trainer_arguments.count('--dataset_config') != 1:raise ValueError('Exactly one --dataset_config required')
    path = trainer_arguments[trainer_arguments.index('--dataset_config')+1]
    if Path(path).resolve() != Path(receipt['datasetConfig']['path']) or sha_file(path) != receipt['datasetConfig']['sha256']:
        raise ValueError('Trainer dataset config differs from the data binding')


def live_sources(dataset):
    """(root, normalized weight, filenames) exactly as the native sampler draws them."""
    entries = getattr(dataset, '_available_datasets', None)
    if entries is None:entries = [(dataset, 1.0)]
    total = sum(w for _, w in entries)
    if not total > 0:raise ValueError('Live sampler has no positive weight')
    return [(str(Path(d.parsed_replay_dset.dset_root).resolve()), w/total, list(d.parsed_replay_dset.filenames))
            for d, w in entries]


def verify_live_sampler(dataset, receipt, manifest_path):
    """Per-file probabilities from the live objects must equal the receipt and satisfy the cap on their own."""
    manifest_path = Path(manifest_path).resolve();manifest = json.loads(manifest_path.read_bytes())
    family = {}
    for row in manifest['kept']:
        path = (manifest_path.parent/f'pile-{row["sourcePile"]}/UUKakuna/metamon/gen9uu'/row['file']).resolve()
        family[str(path)] = row['family']
    expected = {d['root']:d for d in receipt['directories']}
    share, seen = defaultdict(float), set()
    for root, weight, names in live_sources(dataset):
        if root not in expected or root in seen:raise ValueError('Live sampler directory outside the data binding')
        seen.add(root);d = expected[root]
        if abs(weight-float(Fraction(d['weight']))) > LIVE_FLOAT_TOLERANCE:raise ValueError('Live sampler weight differs from the data binding')
        if sha('\n'.join(sorted(Path(n).name for n in names)).encode()) != d['filesSha256'] or len(names) != d['files']:
            raise ValueError('Live sampler files differ from the data binding')
        for name in names:share[family[str(Path(name).resolve())]] += weight/len(names)
    if seen != set(expected):raise ValueError('Live sampler is missing bound directories')
    cap = float(Fraction(receipt['mixture']['cap']['maxSampledPOVShare']))
    floor = float(Fraction(receipt['mixture']['cap']['minEffectiveFamilies']))
    largest = max(share.values());effective = 1/sum(v*v for v in share.values())
    # The receipt bounds are exact rationals; here only float rounding of those same weights is allowed.
    if (largest > cap*(1+LIVE_FLOAT_TOLERANCE) or effective < floor*(1-LIVE_FLOAT_TOLERANCE)
            or abs(sum(share.values())-1) > LIVE_FLOAT_TOLERANCE):
        raise ValueError(f'Live sampler violates the family cap (max {largest:.6f}, effective {effective:.3f})')
    return {'liveMaxSampledPOVShare':largest, 'liveEffectiveFamilies':effective, 'directories':len(seen)}


def install_live_check(experiment, receipt, manifest_path):
    """Check now and after every native weight update; a changed mixture stops training."""
    dataset = experiment.dataset
    result = verify_live_sampler(dataset, receipt, manifest_path)
    update = getattr(dataset, 'update_dset_weights', None)
    if update is not None:
        def checked(*args, **kwargs):
            value = update(*args, **kwargs)
            verify_live_sampler(dataset, receipt, manifest_path)
            return value
        dataset.update_dset_weights = checked
    return result


def verify_legal_loader(experiment):
    """The training DataLoader reads the experiment's dataset, and every native member of it is request-legal."""
    from generation_monitor import native_datasets
    from legal_sidecar import RequestLegalDataset
    found = native_datasets(experiment)
    if any(type(d.parsed_replay_dset) is not RequestLegalDataset for d in found):
        raise ValueError('A training dataset would load with the native mask')
    loader = getattr(experiment, 'train_dloader', None)
    if loader is None or loader.dataset is not experiment.dataset:raise ValueError('Training DataLoader does not read the bound dataset')
    return len(found)


def bind_legal_masks(experiment):
    """Every native training dataset masks each decision with its POV's request-legal sidecar (legal_sidecar.py),
    for the actor and critic targets alike. The swapped class pickles by reference, so DataLoader workers load
    through it whether they fork or spawn. Only plain custom-replay datasets qualify; anything else stops here.
    Called once the first training DataLoader exists; every later one (one per epoch) is checked as it is made."""
    from generation_monitor import native_datasets
    from legal_sidecar import RequestLegalDataset
    from metamon.data.parsed_replay_dset import MetamonDataset
    found = native_datasets(experiment)
    for d in found:
        if type(d.parsed_replay_dset) is not MetamonDataset:
            raise ValueError(f'Request-legal masks need native custom-replay datasets, not {type(d.parsed_replay_dset).__name__}')
    for d in found:d.parsed_replay_dset.__class__ = RequestLegalDataset
    verify_legal_loader(experiment)
    native = experiment.init_dloaders
    def checked(*args, **kwargs):
        loader = native(*args, **kwargs)
        verify_legal_loader(experiment)
        return loader
    experiment.init_dloaders = checked
    return {'legalMask':LEGAL_MASK, 'datasets':len(found)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('check', help='verify independence and the family cap; write dataset.yaml and receipt.json')
    c.add_argument('spec', type=Path);c.add_argument('out', type=Path)
    g = sub.add_parser('progress-families', help='select lineage-clean progress screen families and prove disjointness')
    g.add_argument('spec', type=Path);g.add_argument('out', type=Path)
    a = p.parse_args(argv)
    if a.command == 'progress-families':
        result = progress_families(a.spec)
        if a.out.exists():raise ValueError('Progress families output exists')
        a.out.write_text(json.dumps(result, indent=1)+'\n')
        print(json.dumps({k:result[k] for k in ('candidates', 'lineageNearDuplicatesOfTraining', 'lineageClean', 'unassigned')}
                         | {'screens':{k:len(v) for k, v in result['screens'].items()}}))
        return
    receipt = check(a.spec, a.out)
    print(json.dumps({'status':receipt['status'], 'battles':receipt['mixture']['battles'], 'povs':receipt['mixture']['povs'],
                      'maxSampledPOVShare':receipt['mixture']['maxSampledPOVShare'],
                      'effectiveFamilies':receipt['mixture']['effectiveFamilies'],
                      'updates':receipt['mixture']['exposure']['updates']}))


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
