"""Certification attempt 1 supply: public rated gen9uu replays -> qualified independent family pairs.

Implements the "supply" and "design.pairs" sections of the attempt registration (--registration FILE, with any
--addendum FILE bound before the cutoff, recorded by SHA-256). Everything runs inside one supply directory DIR (bulk,
never in git):

  stats    --dir DIR --months 2026-08 2026-09 2026-10
           Download Smogon chaos usage (gen9uu-0) once, merge into DIR/stats/stats.json: the frozen completion source.
  index    --dir DIR      Page the replay search API (format gen9uu, `before` pagination, one request per --sleep s) back
                          to the window start; merges into DIR/index/index.jsonl (id, uploadtime, rating, private only).
  hf       --dir DIR --parquet FILE... --revision SHA --salt-file F
                          Window rows of the HolidayOugi archive -> pseudonymized raw replays (needs pyarrow).
  fetch    --dir DIR --salt-file F
                          Remaining window rows that can qualify (ladder id, public, rated) -> pseudonymized raw replays.
  exclusions --dir DIR --historical-uses FILE
                          Registered exclusion families with each source's path, SHA-256 and count.
  qualify  --dir DIR --showdown PS --node NODE --registration FILE [--addendum FILE]... [--final]
                          Revealed sets + completion (cert_sets.mjs), `pokemon-showdown validate-team gen9uu` for both
                          teams, exclusions, independence; writes the attrition funnel, manifest and SHA, status.json and
                          report.md. Without --final the manifest is INTERIM: unlocked, unordered, interim tie-break salt.
                          --final refuses before the day-14 cutoff and applies the registered seed.
  audit    --dir DIR --showdown PS --node NODE --pslogs DIR... [--limit N]
                          Masked known-team fixtures: self-play battle logs whose packed teams are known; reconstruct from
                          the spectator log only and score every field against the truth.
  refresh  --dir DIR --salt-file F --showdown PS --node NODE --registration FILE [--addendum FILE]...
           --historical-uses FILE [--final]
                          index + fetch + exclusions + qualify: the one command to run at the cutoff.

  refresh-a2 --dir tmp/cert-a2-supply --salt-file F --showdown PS --node NODE --bindings FILE --registration FILE
                          Daily attempt-2 preparation; nice 19, psutil + pyarrow, CPU/memory/disk/quiet-window guard.
                          Inherits A1 exclusions and cumulative both-seat reservations; nomination declarations required.
                          No final/seed/promotion; while no attempt-2 registration/cutoff is bound, or exclusions are
                          incomplete, status records them as open gaps.

Privacy: usernames are replaced by keyed pseudonyms (human_replays.sanitize, the campaign's existing device-local salt)
before any parsing; chat/name lines are dropped. Evaluation assets carry species-named sets only (no nicknames, names
or chat); pseudonyms appear only in overlap-keys.jsonl for the shared-player check.
"""
import argparse
import collections
import concurrent.futures
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import signal
import types
import urllib.parse
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from zoneinfo import ZoneInfo

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import human_replays as hr  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ET = ZoneInfo("America/New_York")
WINDOW_FROM = datetime.datetime(2026, 8, 19, 0, 0, 0, tzinfo=ET)
WINDOW_TO = datetime.datetime(2026, 11, 17, 23, 59, 59, tzinfo=ET)  # day-14 cutoff, outcome-blind
LO, HI = int(WINDOW_FROM.timestamp()), int(WINDOW_TO.timestamp())
LADDER_ID = re.compile(r"gen9uu-\d+")
UA = {"User-Agent": "replay-research/0.3 (low rate)"}
INTERIM_SALT = "cert-a1-supply:interim-projection"
NEAR_SHARED = 5  # team lineage: two rosters sharing >= 5 of 6 species
F = "tmp/flywheel-20261025"
EXCLUSION_SOURCES = [  # (category, path relative to ROOT, reader); None = the --historical-uses input
    ("historical191", None, "historical"),
    ("priorDiagnostic77", F + "/campaign-revealed-set-profile-v2/source-preflight.json", "preflight"),
    ("memberCollection103", F + "/progress-panel/panel.json", "panel:collection"),
    ("memberSelectionProgress24", F + "/progress-panel/panel.json", "panel:progress"),
    ("g1N32Training", F + "/family-filter-metadata.zip", "zip:manifest.json"),
    ("g2N1Training", F + "/g2-n1-staging-v2/g2-data.zip", "zip:data/manifest.json"),
    ("ensembleScreen96", F + "/uu-actor-ensemble-v1/preregistration.json", "screen"),
    # Known duplicates: a family hash present in any prior run file (panels, slots, games, labels) is not fresh.
    ("priorUseConfirmScan", F + "/uu-actor-ensemble-confirm-v1/*-scan.json", "prioruse"),  # the one host scan there
    ("priorUseSupplyScan", F + "/cert-a1-supply/prior-use-scan.json", "prioruse"),
]
EXPECTED = {"historical191": 191, "priorDiagnostic77": 77, "memberCollection103": 103, "memberSelectionProgress24": 24,
            "ensembleScreen96": 96}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_text(s):
    return hashlib.sha256(s.encode()).hexdigest()


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc)


def et(ts):
    return datetime.datetime.fromtimestamp(ts, ET).strftime("%Y-%m-%d %H:%M %Z")


def read_jsonl(p):
    p = pathlib.Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def write_json(p, obj):
    p = pathlib.Path(p)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")
    os.replace(tmp, p)


def get(url, sleep):
    """Polite GET: one request per `sleep` s; 429/5xx back off (60, 120, 240 s) then raise; 404 raises at once."""
    for attempt in range(4):
        time.sleep(sleep)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or attempt == 3 or not (e.code == 429 or e.code >= 500):
                raise
            time.sleep(60 * 2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(60 * 2 ** attempt)


def load_salt(path):
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit("salt file missing: refusing to create a new one (pseudonyms must match prior campaign fetches)")
    return bytes.fromhex(p.read_text().strip())


def window(a=None):
    return (LO, int(now_utc().timestamp())) if getattr(a, "attempt2", False) else (LO, HI)


# ---------------------------------------------------------------- harvest

def cmd_stats(a):
    out = pathlib.Path(a.dir) / "stats"
    out.mkdir(parents=True, exist_ok=True)
    files, merged = [], collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    keys = {"Abilities": "abilities", "Items": "items", "Moves": "moves", "Spreads": "spreads", "Tera Types": "teras"}
    fallback = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for fmt in ["gen9uu", *a.fallback_formats]:
        for m in a.months:
            url = f"https://www.smogon.com/stats/{m}/chaos/{fmt}-0.json"
            f = out / f"{fmt}-0-{m}.json"
            if not f.exists():
                f.write_bytes(get(url, 2.0))
            files.append({"format": fmt, "month": m, "url": url, "file": f.name, "sha256": sha_file(f)})
            for sp, d in json.loads(f.read_bytes())["data"].items():
                for k, kk in keys.items():
                    (merged if fmt == "gen9uu" else fallback)[sp][kk].update(d.get(k) or {})
    flat = lambda m: {sp: {k: dict(v) for k, v in d.items()} for sp, d in sorted(m.items())}
    stats = {"schema": "cert-a1-completion-stats@2", "sources": files,
             "rule": "sum of chaos weights over the months; `fallback` (other gen9 singles tiers, same months) is used only "
                     "for a species absent from gen9uu", "species": flat(merged), "fallback": flat(fallback)}
    write_json(out / "stats.json", stats)
    print(json.dumps({"species": len(stats["species"]), "sources": files}))


def cmd_index(a):
    out = pathlib.Path(a.dir) / "index"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "index.jsonl"
    rows = {r["id"]: r for r in read_jsonl(path)}
    lower, _ = window(a)
    known_ids = set(rows)
    before, pages, added = None, 0, 0
    while pages < a.max_pages:
        page = json.loads(get(f"{hr.API}/search.json?format=gen9uu" + (f"&before={before}" if before else ""), a.sleep))
        pages += 1
        if not page:
            break
        for x in page:
            if x["id"] not in rows:
                added += 1
            rows[x["id"]] = {"id": x["id"], "uploadtime": x["uploadtime"], "rating": x.get("rating") or 0,
                             "private": bool(x.get("private")) or bool(x.get("password"))}
        oldest = min(x["uploadtime"] for x in page)
        if (oldest < lower or len(page) < 51
                or getattr(a, "attempt2", False) and all(x["id"] in known_ids for x in page)):
            break
        before = oldest
    ordered = sorted(rows.values(), key=lambda r: -r["uploadtime"])
    path.write_text("".join(json.dumps(r) + "\n" for r in ordered))
    log = {"observedUtc": now_utc().isoformat(), "pages": pages, "added": added, "rows": len(ordered),
           "reachedWindowStart": bool(ordered) and ordered[-1]["uploadtime"] < lower,
           "newest": ordered[0]["uploadtime"] if ordered else None, "truncated": pages >= a.max_pages}
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(log) + "\n")
    print(json.dumps(log))


def raw_write(raw, rid, t, rating, pseudo, log, src, source_sha, fmt):
    dest = raw / "gen9uu" / hr.month(t) / f"{rid}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({"id": rid, "formatid": "gen9uu", "format": fmt, "players": pseudo, "uploadtime": t,
                                "rating": rating, "log": log}))
    p1, p2 = hr.preview(log)
    bt = re.search(r"^\|t:\|(\d+)", log, flags=re.M)
    with (raw / "manifest.jsonl").open("a") as f:
        f.write(json.dumps({"id": rid, "uploadtime": t, "battle_time": int(bt.group(1)) if bt else None,
                            "replay_rating": rating, "seat_ratings": hr.seat_ratings(log), "players": pseudo,
                            "preview": [p1, p2], "source": src, "source_sha256": source_sha}) + "\n")


def cmd_hf(a):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    d = pathlib.Path(a.dir)
    raw = d / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    key = load_salt(a.salt_file)
    done = {r["id"] for r in read_jsonl(raw / "manifest.jsonl")}
    lower, upper = window(a)
    meta, counts = [], collections.Counter()
    for p in a.parquet:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(columns=["id", "uploadtime", "rating", "formatid", "format", "players", "log"],
                                     batch_size=4096):
            t = batch.column("uploadtime")
            mask = pc.and_(pc.greater_equal(t, lower), pc.less_equal(t, upper))
            for r in batch.filter(mask).to_pylist():
                counts["inWindow"] += 1
                rating = int(r["rating"] or 0)
                meta.append({"id": r["id"], "uploadtime": int(r["uploadtime"]), "rating": rating, "private": False})
                if r["id"] in done or not LADDER_ID.fullmatch(r["id"]) or rating <= 0:
                    continue
                names = list(r["players"] or [])
                if r["formatid"] != "gen9uu" or len(names) != 2 or not r["log"]:
                    counts["skipped_not_gen9uu_singles"] += 1
                    continue
                src_sha = sha_text(json.dumps([r["id"], names, r["log"], r["uploadtime"], r["rating"]]))
                pseudo = [hr.pseudonym(key, n) for n in names]
                try:
                    log = hr.sanitize(r["log"], names, pseudo)
                except ValueError:
                    counts["privacy_refused"] += 1
                    continue
                raw_write(raw, r["id"], int(r["uploadtime"]), rating, pseudo, log, f"hf:{a.revision}", src_sha, r["format"])
                done.add(r["id"])
                counts["written"] += 1
    (d / "index").mkdir(exist_ok=True)
    (d / "index" / "hf-index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sorted(meta, key=lambda r: r["id"])))
    write_json(d / "index" / "hf-source.json", {"revision": a.revision, "files": [
        {"file": pathlib.Path(p).name, "sha256": sha_file(p)} for p in a.parquet], "counts": dict(counts)})
    print(json.dumps(dict(counts)))


def union_index(d, bounds=None):
    """id -> metadata over the API index and the archive, restricted to the upload window."""
    lower, upper = bounds or (LO, HI)
    rows = {}
    for src, path in (("hf", d / "index/hf-index.jsonl"), ("api", d / "index/index.jsonl")):
        for r in read_jsonl(path):
            if lower <= r["uploadtime"] <= upper:
                cur = rows.setdefault(r["id"], dict(r, sources=[]))
                cur["sources"].append(src)
                cur["private"] = cur["private"] or r["private"]
                cur["rating"] = max(cur["rating"], r["rating"])
    return rows


def fetchable(r):
    return LADDER_ID.fullmatch(r["id"]) and not r["private"] and r["rating"] > 0


def cmd_fetch(a):
    d = pathlib.Path(a.dir)
    raw = d / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    key = load_salt(a.salt_file)
    done = {r["id"] for r in read_jsonl(raw / "manifest.jsonl")}
    errors = {r["id"]: r for r in read_jsonl(raw / "errors.jsonl")}
    todo = [r for r in union_index(d, window(a)).values() if fetchable(r) and r["id"] not in done and r["id"] not in errors]
    counts = collections.Counter(selected=len(todo))
    for r in sorted(todo, key=lambda r: r["uploadtime"]):
        try:
            body = get(f"{hr.API}/{r['id']}.json", a.sleep)
            x = json.loads(body)
            names = list(x["players"])
            if x.get("formatid") != "gen9uu" or len(names) != 2 or not x.get("log"):
                raise ValueError("not gen9uu singles")
            pseudo = [hr.pseudonym(key, n) for n in names]
            log = hr.sanitize(x["log"], names, pseudo)
        except Exception as e:  # recorded per id, never retried silently
            reason = "privacy_refused" if "survived" in str(e) else f"fetch_error:{type(e).__name__}"
            with (raw / "errors.jsonl").open("a") as f:
                f.write(json.dumps({"id": r["id"], "reason": reason, "utc": now_utc().isoformat()}) + "\n")
            counts[reason] += 1
            if counts[reason] >= 25 and reason.startswith("fetch_error"):
                print(json.dumps({"aborted": "25 fetch errors", **counts}))
                return 1
            continue
        raw_write(raw, r["id"], int(x["uploadtime"]), x.get("rating"), pseudo, log, "api", hashlib.sha256(body).hexdigest(),
                  x.get("format"))
        counts["fetched"] += 1
    print(json.dumps(dict(counts)))


# ---------------------------------------------------------------- exclusions

SCAN_SKIP_DIRS = {"node_modules", "ckpts", "runtime", "raw", "parsed", "source", "kit", "__pycache__", ".git", "hf"}
SCAN_TEXT = (".json", ".jsonl", ".csv", ".md")
HEX64 = re.compile(rb"[0-9a-f]{64}")


def scan_roots():
    """Prior-use roots (as the confirm-v1 host scan): every F/ run directory except the certification campaign supply
    listings, the confirm-v1 candidate lists and this supply's own directories; plus tmp/uu-*."""
    f = ROOT / F
    skip = lambda n: n.startswith(("campaign-", "ensemble-dev-readiness", "uu-actor-ensemble-confirm", "cert-a1-"))
    tops = [f / n for n in sorted(os.listdir(f)) if not skip(n)]
    tops += sorted(p for p in (ROOT / "tmp").iterdir() if p.name.startswith("uu-") and p.is_dir())
    return tops


def cmd_scan(a):
    """Which candidate family hashes (every complete seat family in DIR/sets.jsonl) appear in any prior run file."""
    d = pathlib.Path(a.dir)
    cands = {s["familySha256"] for o in read_jsonl(d / "sets.jsonl") for s in o.get("seats", {}).values()
             if s.get("familySha256")}
    hits, scanned = collections.defaultdict(set), 0
    for top in scan_roots():
        walk = os.walk(top) if top.is_dir() else [(str(top.parent), [], [top.name])] if top.name.endswith(SCAN_TEXT) else []
        for root, dirs, names in walk:
            dirs[:] = sorted(x for x in dirs if x not in SCAN_SKIP_DIRS)
            for n in sorted(names):
                path = os.path.join(root, n)
                if not n.endswith(SCAN_TEXT) or os.path.getsize(path) > 300_000_000:
                    continue
                scanned += 1
                with open(path, "rb") as fh:
                    for h in set(HEX64.findall(fh.read())):
                        if h.decode() in cands:
                            hits[h.decode()].add(str(top.relative_to(ROOT)))
    out = {"schema": "cert-a1-prior-use-scan@1", "observedUtc": now_utc().isoformat(), "candidates": len(cands),
           "candidatesSha256": sha_text("\n".join(sorted(cands))), "filesScanned": scanned,
           "skippedDirectoryNames": sorted(SCAN_SKIP_DIRS), "roots": "F/* except campaign-*, ensemble-dev-readiness*, "
           "uu-actor-ensemble-confirm*, cert-a1-*; plus tmp/uu-*", "familyHits": {h: sorted(v) for h, v in sorted(hits.items())}}
    write_json(d / "prior-use-scan.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "familyHits"} | {"hits": len(hits)}))


def resolve(path):
    """A source path; a glob must match exactly one file."""
    if "*" not in path:
        return path
    hits = sorted(ROOT.glob(path))
    if len(hits) != 1:
        raise SystemExit(f"{path}: {len(hits)} matches, need exactly one")
    return str(hits[0].relative_to(ROOT))


def families_of(category, path, reader):
    data = (ROOT / path).read_bytes()
    if reader == "historical":
        return set(json.loads(data)["excludedFamilies"])
    if reader == "preflight":
        return {h for c in json.loads(data)["cases"] for h in c["families"].values()}
    if reader.startswith("panel:"):
        rows = json.loads(data)[reader.split(":")[1]]
        assert all(sha_text(r["key"]) == r["family"] for r in rows), "panel family is not sha256(key)"
        return {r["family"] for r in rows}
    if reader.startswith("zip:"):
        with zipfile.ZipFile(ROOT / path) as z:
            m = json.loads(z.read(reader.split(":", 1)[1]))
        return {h for r in m["kept"] for h in (r["family"], r["opponent_family"])}
    if reader == "screen":
        return set(json.loads(data)["families"]["homeFamilies"])
    if reader == "prioruse":
        return set(json.loads(data)["priorUse"]["familyHits"] if "priorUse" in json.loads(data) else json.loads(data)["familyHits"])
    raise ValueError(reader)


def exclusion_reason(seats, deny, member_rosters, extra_categories=()):
    """Either seat's exact family in the exclusion set (first category in source order), else either seat a
    near-duplicate of a member training/selection roster; None if the pair may be used."""
    order = [c for c, _, _ in EXCLUSION_SOURCES] + list(extra_categories)
    hit = sorted({deny[x["familySha256"]] for x in seats if x["familySha256"] in deny},
                 key=order.index)
    if hit:
        return "excluded:" + hit[0]
    if any(len(set(x["species"]) & m) >= NEAR_SHARED for x in seats for m in member_rosters):
        return "excluded:nearDuplicateOfMemberFamily"
    return None


def revival_blessing_reason(seats):
    """Supply rule: a matchup where either completed team carries Revival Blessing is excluded (the live advisor's worker
    refuses those requests, so there is no displayed pick). Revealed beats imputed as the recorded reason."""
    found = []
    for x in seats:
        for i, st in enumerate(x["sets"]):
            if "Revival Blessing" in st["moves"]:
                found.append("revealed" if "Revival Blessing" in x["revealed"][i]["moves"] else "imputed")
    return None if not found else "revival_blessing:" + ("revealed" if "revealed" in found else "imputed")


def member_species_sets():
    """Rosters of the 127 member training (103 collection) and selection (24 progress) families: a seat sharing
    >= NEAR_SHARED species with one is a near-duplicate (same rule as the confirm-v1 pool)."""
    panel = json.loads((ROOT / F / "progress-panel/panel.json").read_bytes())
    rows = panel["collection"] + panel["progress"]
    assert len(rows) == 127 and all(sha_text(r["key"]) == r["family"] for r in rows)
    return [set(r["key"].split("|")) for r in rows]


def cmd_exclusions(a):
    if getattr(a, "attempt2", False):
        return a2_exclusions(a)
    d = pathlib.Path(a.dir)
    sources, union = [], {}
    for cat, path, reader in EXCLUSION_SOURCES:
        path = path or a.historical_uses
        if "*" in path and not list(ROOT.glob(path)) or "*" not in path and not (ROOT / path).exists():
            if reader == "prioruse":  # recorded, never silently skipped: qualify reports it as an open gap
                sources.append({"category": cat, "path": path, "reader": reader, "missing": True})
                continue
            raise SystemExit(f"{cat}: missing {path}")
        path = resolve(path)
        fams = families_of(cat, path, reader)
        if cat in EXPECTED and len(fams) != EXPECTED[cat]:
            raise SystemExit(f"{cat}: {len(fams)} families, registration expects {EXPECTED[cat]}")
        sources.append({"category": cat, "path": path, "reader": reader, "sha256": sha_file(ROOT / path),
                        "families": len(fams), "newBeyondEarlierSources": len(fams - set(union))})
        for h in sorted(fams):
            union.setdefault(h, cat)
    out = {"schema": "cert-a1-supply-exclusions@1", "builtUtc": now_utc().isoformat(), "sources": sources,
           "familyCount": len(union), "families": dict(sorted(union.items())),
           "rule": "a pair is excluded if either seat's family key equals any listed key (both seats; exact key)"}
    write_json(d / "exclusions.json", out)
    print(json.dumps({k: v for k, v in out.items() if k != "families"}, indent=1))


# ---------------------------------------------------------------- qualify

def run_sets(d, records, ps, node):
    """records [(id, log)] -> {id: cert_sets.mjs output}; one node process, streamed."""
    stats = d / "stats/stats.json"
    proc = subprocess.run([node, str(HERE / "cert_sets.mjs"), ps, str(stats)], capture_output=True, text=True, check=True,
                          input="".join(json.dumps(r) + "\n" for r in records))
    return {o["id"]: o for o in (json.loads(l) for l in proc.stdout.splitlines() if l.strip())}


def validate_cli(d, packed_teams, ps, node, digest, workers=2):
    """`./pokemon-showdown validate-team gen9uu < team` exit status per packed team under the pinned simulator.

    Every receipt carries the simulator digest it ran under, and the cache is keyed by (team SHA-256, digest): a receipt
    from another or an unrecorded simulator is never reused, so the team is validated again under this one."""
    cache_path = d / "validate-cache.jsonl"
    cache = {r["teamSha256"]: r for r in read_jsonl(cache_path) if r.get("simulatorDigest") == digest}
    todo = sorted({t for t in packed_teams if sha_text(t) not in cache})

    def one(team):
        p = subprocess.run([node, "pokemon-showdown", "validate-team", "gen9uu"], cwd=ps, input=team + "\n",
                           capture_output=True, text=True, timeout=120)
        return {"teamSha256": sha_text(team), "simulatorDigest": digest, "exit": p.returncode,
                "problems": (p.stdout + p.stderr).strip()[:2000]}

    with concurrent.futures.ThreadPoolExecutor(workers) as ex, cache_path.open("a") as f:
        for r in ex.map(one, todo):
            cache[r["teamSha256"]] = r
            f.write(json.dumps(r) + "\n")
    return cache


def problem_class(text):
    if "banned" in text or "is tagged" in text:
        return "banned_by_rules_era"
    if "can't learn" in text or "can't have" in text or "is not available" in text:
        return "learnset_or_availability"
    return "other"


def independent_set(cands, salt, near=NEAR_SHARED):
    """Deterministic min-degree greedy maximum independent set over the conflict graph (shared player pseudonym, shared
    family in either seat, or rosters sharing >= `near` species: team lineage); ties by sha256(salt:id)."""
    ids = [c["id"] for c in cands]
    by = {c["id"]: c for c in cands}
    adj = {i: set() for i in ids}
    kinds = collections.Counter()
    owner = collections.defaultdict(list)
    for c in cands:
        for k in [("player", p) for p in c["players"]] + [("family", f) for f in c["families"]]:
            owner[k].append(c["id"])
    for k, members in owner.items():
        for i in members:
            for j in members:
                if i < j and j not in adj[i]:
                    adj[i].add(j); adj[j].add(i); kinds[k[0]] += 1
    sets = [(c["id"], [frozenset(s) for s in c["species"]]) for c in cands]
    for x in range(len(sets)):
        i, si = sets[x]
        for y in range(x + 1, len(sets)):
            j, sj = sets[y]
            if j in adj[i]:
                continue
            if any(len(a & b) >= near for a in si for b in sj):
                adj[i].add(j); adj[j].add(i); kinds["lineage"] += 1
    tie = {i: sha_text(f"{salt}:{i}") for i in ids}
    alive, chosen = set(ids), []
    deg = {i: len(adj[i]) for i in ids}
    while alive:
        i = min(alive, key=lambda v: (deg[v], tie[v]))
        chosen.append(i)
        gone = (adj[i] & alive) | {i}
        alive -= gone
        for g in gone:
            for n in adj[g] & alive:
                deg[n] -= 1
    edges = sum(len(v) for v in adj.values()) // 2
    return chosen, {"candidates": len(ids), "conflictEdges": edges, "edgesByFirstKind": dict(kinds),
                    "isolated": sum(1 for i in ids if not adj[i])}, by


def registered_order(ids, pair_key, seed):
    """The controller's pair order (scripts/uu_eval/attempt.py `order`): sha256('SEED:pair-order:A|B'), A < B."""
    return sorted(ids, key=lambda i: sha_text(f"{seed}:pair-order:{pair_key(i)}"))


def rated_in_log(log):
    return bool(re.search(r"^\|rated\|\s*$", log, flags=re.M))


def registration(a):
    """The attempt registration (--registration). Its supply window must be the one this module filters by."""
    reg = json.loads(pathlib.Path(a.registration).read_bytes())
    win = reg["supply"]["window"]
    if not (win["fromEt"].startswith(WINDOW_FROM.strftime("%Y-%m-%dT%H:%M"))
            and win["toEt"].startswith(WINDOW_TO.strftime("%Y-%m-%dT%H:%M:%S"))):
        raise SystemExit(f"registration window {win['fromEt']} .. {win['toEt']} is not this supply's window")
    return reg


def cmd_qualify(a):
    d = pathlib.Path(a.dir)
    final = a.final
    attempt2 = getattr(a, "attempt2", False)
    if attempt2 and final:
        raise SystemExit("attempt 2 is preparation only; --final is forbidden")
    lower, upper = window(a)
    if final and now_utc() <= WINDOW_TO.astimezone(datetime.timezone.utc):
        raise SystemExit("--final refused: the outcome-blind day-14 cutoff (Tue Nov 17 11:59:59 pm ET) has not passed")
    ps, sim_id = private_showdown(d, a.showdown, a.bindings)  # never rebind a.showdown: refresh calls qualify twice on one args
    reg = registration(a)
    seed, floor, cap = reg["design"]["pairs"]["orderSeed"], reg["design"]["pairs"]["floor"], reg["design"]["pairs"]["max"]
    excl = json.loads((d / "exclusions.json").read_bytes())
    deny = excl["families"]
    member_rosters = member_species_sets() + ([set(r) for r in excl.get("lineageRosters", [])] if attempt2 else [])
    index = union_index(d, (lower, upper))
    manifest = {r["id"]: r for r in read_jsonl(d / "raw/manifest.jsonl")}
    errors = {r["id"]: r["reason"] for r in read_jsonl(d / "raw/errors.jsonl")}
    funnel = collections.OrderedDict()
    reasons = {}

    def drop(rid, step, reason):
        reasons[rid] = (step, reason)

    for rid, r in index.items():
        if not LADDER_ID.fullmatch(rid):
            drop(rid, "provenance", "not_ladder_replay_id")
        elif r["private"]:
            drop(rid, "provenance", "private_or_password")
        elif r["rating"] <= 0:
            drop(rid, "rated", "unrated")
        elif rid in errors:
            drop(rid, "harvest", errors[rid])
        elif rid not in manifest:
            drop(rid, "harvest", "not_yet_fetched")
    logs = {}
    for rid in index:
        if rid in reasons:
            continue
        rec = json.loads((d / "raw/gen9uu" / hr.month(manifest[rid]["uploadtime"]) / f"{rid}.json").read_bytes())
        log, bt = rec["log"], manifest[rid]["battle_time"]
        lines = set(log.split("\n"))
        if "|tier|[Gen 9] UU" not in lines or "|gametype|singles" not in lines:
            drop(rid, "provenance", "log_not_gen9uu_singles")
        elif not rated_in_log(log):
            drop(rid, "rated", "log_lacks_rated_line")
        elif bt is None or not lower <= bt <= upper:
            drop(rid, "window", "battle_start_outside_window")
        else:
            logs[rid] = log
    sets = run_sets(d, [{"id": i, "log": l} for i, l in sorted(logs.items())], ps, a.node)
    with (d / "sets.jsonl").open("w") as f:  # revealed + completed sets per seat; species-named, no nicknames
        for rid in sorted(sets):
            f.write(json.dumps(sets[rid]) + "\n")
    teams = []
    for rid in logs:
        s = sets.get(rid)
        if s is None or "error" in s:
            drop(rid, "sets", "extraction_error"); continue
        seats = [s["seats"]["p1"], s["seats"]["p2"]]
        early = next((x["reason"] for x in seats if x.get("reason") in
                      ("incomplete_six_slot_preview", "wildcard_forme_unresolved", "unknown_species", "duplicate_species")), None)
        if early:
            drop(rid, "preview", early); continue
        fams = [x["familySha256"] for x in seats]
        if fams[0] == fams[1]:
            drop(rid, "preview", "same_family_both_seats"); continue
        why = exclusion_reason(seats, deny, member_rosters, sorted(set(deny.values())) if attempt2 else ())
        if why:
            drop(rid, "exclusion", why); continue
        bad = next((x for x in seats if x.get("reason")), None)
        if bad:
            step = "hidden_sets" if bad["reason"] == "revealed_contradiction" else "completion"
            why = bad["reason"]
            if why == "no_legal_completion" and bad.get("problems"):
                why += ":" + problem_class(" ".join(bad["problems"]))
            drop(rid, step, why); continue
        rb = revival_blessing_reason(seats)
        if rb:
            drop(rid, "revival_blessing", rb); continue
        teams += [x["packed"] for x in seats]
    cli = validate_cli(d, teams, ps, a.node, sim_id["verifiedDigest"])
    cands = []
    for rid in logs:
        if rid in reasons:
            continue
        seats = [sets[rid]["seats"]["p1"], sets[rid]["seats"]["p2"]]
        res = [cli[sha_text(x["packed"])] for x in seats]
        if any(r["exit"] != 0 for r in res):
            cls = sorted({problem_class(r["problems"]) for r in res if r["exit"] != 0})
            drop(rid, "validate_team", "validate_team_failed:" + cls[0]); continue
        cands.append({"id": rid, "players": manifest[rid]["players"], "families": [x["familySha256"] for x in seats],
                      "species": [x["species"] for x in seats], "seats": seats,
                      "uploadtime": manifest[rid]["uploadtime"], "source": manifest[rid]["source"],
                      "sourceSha256": manifest[rid]["source_sha256"]})
    salt = "cert-a2-supply:interim-projection" if attempt2 else str(seed) if final else INTERIM_SALT
    chosen, graph, by = independent_set(cands, salt)
    for c in cands:
        if c["id"] not in set(chosen):
            drop(c["id"], "independence", "conflicts_with_selected_pair")
    no_lineage = len(independent_set(cands, salt, near=7)[0])  # sensitivity: players + exact families only
    steps = ["provenance", "rated", "harvest", "window", "sets", "preview", "exclusion", "hidden_sets", "completion",
             "revival_blessing", "validate_team", "independence"]
    total = len(index)
    left = total
    funnel["listedInWindow"] = {"count": total, "bySource": dict(collections.Counter(
        "+".join(sorted(r["sources"])) for r in index.values()))}
    for st in steps:
        rs = collections.Counter(reason for rid, (s, reason) in reasons.items() if s == st)
        left -= sum(rs.values())
        funnel[st] = {"rejected": sum(rs.values()), "reasons": dict(rs.most_common()), "remaining": left}
    pair_key = lambda i: "|".join(sorted(by[i]["families"]))
    order = registered_order(chosen, pair_key, seed) if final else sorted(chosen)
    selected = order[:cap] if final else order
    funnel["cap"] = {"max": cap, "remaining": len(selected)} if final else {"max": cap, "applied": False}
    pairs = []
    for i in selected:
        c = by[i]
        pairs.append({"pairKey": pair_key(i), "id": i, "uploadtimeEt": et(c["uploadtime"]), "source": c["source"], "sourceSha256": c["sourceSha256"],
                      "seats": [{"familySha256": s["familySha256"], "species": s["species"], "packed": s["packed"],
                                 "imputed": s["imputed"], "illusionRisk": s["illusionRisk"]} for s in c["seats"]]})
    with (d / "dispositions.jsonl").open("w") as f:  # every listed replay: the step and reason that removed it
        for rid in sorted(index):
            step, reason = reasons.get(rid, ("selected", "qualified_independent_pair"))
            f.write(json.dumps({"id": rid, "step": step, "reason": reason}) + "\n")
    phase = "INTERIM_A2_HOLD" if attempt2 else "FINAL_AT_CUTOFF" if final else "INTERIM_UNLOCKED"
    man = {"schema": "cert-a1-supply-manifest@1", "phase": phase, "locked": False, "seedOrderApplied": final,
           "order": f"sha256('{seed}:pair-order:A|B'), first {cap} (attempt.order)" if final
           else "replay id (interim; registered order not applied)",
           "pairs": pairs}
    man_path = d / ("manifest-final.json" if final else "manifest-interim.json")
    write_json(man_path, man)
    with (d / "overlap-keys.jsonl").open("w") as f:  # keyed identifiers for overlap checks only
        for c in cands:
            f.write(json.dumps({"id": c["id"], "players": c["players"], "families": c["families"]}) + "\n")
    imputed = collections.Counter()
    for p in pairs:
        for s in p["seats"]:
            for m in s["imputed"]:
                imputed["mons"] += 1
                for k in ("ability", "item", "tera"):
                    imputed[k] += m[k]
                imputed["moves"] += len(m["moves"]); imputed["imputedMoves"] += sum(m["moves"])
    status = {
        "schema": "cert-a1-supply-status@1", "observedUtc": now_utc().isoformat(), "observedEt": et(time.time()),
        "phase": phase, "window": {"fromEt": WINDOW_FROM.isoformat(), "toEt":
                   datetime.datetime.fromtimestamp(upper, ET).isoformat() if attempt2 else WINDOW_TO.isoformat()},
        "harvestThroughEt": et(max((r["uploadtime"] for r in index.values()), default=LO)),
        "qualifiedIndependentPairs": len(chosen), "withoutLineageRule": no_lineage,
        "floor": floor, "max": cap, "shortfallToFloor": max(0, floor - len(chosen)),
        "openGaps": [f"exclusion source missing: {x['category']}" for x in excl["sources"] if x.get("missing")],
        "funnel": funnel, "conflictGraph": graph, "imputedFields": dict(imputed),
        "manifest": {"path": man_path.name, "sha256": sha_file(man_path), "pairs": len(pairs),
                     "illusionRiskPairs": sum(any(s["illusionRisk"] for s in p["seats"]) for p in pairs)},
        "inputs": {"exclusions": {"sha256": sha_file(d / "exclusions.json"), "families": excl["familyCount"],
                                  "sources": excl["sources"]},
                   "stats": {"sha256": sha_file(d / "stats/stats.json"),
                             "sources": json.loads((d / "stats/stats.json").read_bytes())["sources"]},
                   "rawManifestSha256": sha_file(d / "raw/manifest.jsonl"),
                   "producer": {f: sha_file(HERE / f) for f in ("cert_supply.py", "cert_sets.mjs", "human_replays.py")},
                   "simulator": sim_id, "registrationSha256": sha_file(a.registration),
                   "addenda": {str(x): sha_file(x) for x in a.addendum}},
    }
    if attempt2:
        index_runs = read_jsonl(d / "index/runs.jsonl")
        if not index_runs or index_runs[-1]["truncated"]:
            status["openGaps"].append("API pagination incomplete")
        man["schema"] = "cert-a2-supply-manifest@1"
        write_json(man_path, man)
        status["manifest"]["sha256"] = sha_file(man_path)
        status.update(schema="cert-a2-supply-status@1", attempt=2, certificationReady=False,
                      floor=None, max=None, shortfallToFloor=None)
        status["openGaps"] += excl.get("openGaps", []) + ["attempt-2 registration/cutoff not bound; preparation only"]
        status["inputs"]["audit"] = json.loads((d / "audit/reuse.json").read_bytes())
        status["inputs"]["hf"] = json.loads((d / "index/hf-refresh.json").read_bytes())
        status["inputs"]["producerCommit"] = json.loads((d / "producer.json").read_bytes())
    status["outputs"] = {f: sha_file(d / f) for f in ("dispositions.jsonl", "sets.jsonl", "overlap-keys.jsonl",
                                                       "validate-cache.jsonl")}
    write_json(d / "status.json", status)
    write_report(d, status)
    print(json.dumps({k: status[k] for k in ("phase", "qualifiedIndependentPairs", "withoutLineageRule", "shortfallToFloor")}))


def write_report(d, st):
    """report.md from status.json (+ DIR/report-notes.md, hand-written context, appended verbatim when present)."""
    f = st["funnel"]
    rows = [f"| listed in window | {f['listedInWindow']['count']} | | sources {f['listedInWindow']['bySource']} |"]
    for k, v in f.items():
        if k in ("listedInWindow", "cap"):
            continue
        top = ", ".join(f"{r} {n}" for r, n in v["reasons"].items()) or "-"
        rows.append(f"| {k} | {v['remaining']} | -{v['rejected']} | {top} |")
    m, g, inp = st["manifest"], st["conflictGraph"], st["inputs"]
    summary = (f"**Qualified independent pairs under currently known exclusions: {st['qualifiedIndependentPairs']}**. "
               "Preparation only; no registered attempt-2 sample size or cutoff." if st.get("attempt") == 2 else
               f"**Qualified independent pairs: {st['qualifiedIndependentPairs']}** (floor {st['floor']}, max {st['max']}; "
               f"shortfall {st['shortfallToFloor']}).")
    lines = [f"# Certification attempt {st.get('attempt', 1)} supply: {st['phase']}", "",
             f"Observed {st['observedEt']}; harvest through {st['harvestThroughEt']}; window {st['window']['fromEt']} to "
             f"{st['window']['toEt']}.", "",
             summary + f" Without the team-lineage rule: {st['withoutLineageRule']}.", "",
             "| step | remaining | rejected | binding reasons |", "|---|---|---|---|", *rows, "",
             f"Independence graph: {g['candidates']} candidates, {g['conflictEdges']} conflict edges "
             f"(first kind: {g['edgesByFirstKind']}), {g['isolated']} isolated.", "",
             f"Manifest `{m['path']}` sha256 `{m['sha256']}` ({m['pairs']} pairs; {m['illusionRiskPairs']} with an "
             f"Illusion user, whose unbroken disguises can misattribute teammates' revealed moves). Imputed fields over "
             f"selected mons: {st['imputedFields']}.", "",
             f"Open gaps: {st['openGaps'] or 'none recorded by the tool'}.", "",
             f"Exclusions sha256 `{inp['exclusions']['sha256']}` ({inp['exclusions']['families']} families); completion "
             f"stats sha256 `{inp['stats']['sha256']}`; simulator {inp['simulator']['package']} (private copy, digest "
             f"`{inp['simulator']['verifiedDigest']}` = controller pin); raw manifest `{inp['rawManifestSha256']}`.", ""]
    notes = d / "report-notes.md"
    if notes.exists():
        lines += ["---", "", notes.read_text()]
    (d / "report.md").write_text("\n".join(lines) + "\n")


CONTROLLER_BINDINGS = ROOT / F / "cert-a1-controller/bindings.json"


def package_digest(ps, skip=()):
    """The controller's simulator digest: sha256 over `sha256sum`-style lines ("HASH  path"), byte-sorted by path,
    for every file under dist/ data/ config/ except *.map."""
    lines = []
    for top in ("dist", "data", "config"):
        for f in (pathlib.Path(ps) / top).rglob("*"):
            rel = f.relative_to(ps).as_posix()
            if f.is_file() and not rel.endswith(".map") and rel not in skip:
                lines.append((rel.encode(), f"{sha_file(f)}  {rel}\n"))
    return sha_text("".join(line for _, line in sorted(lines)))


def private_showdown(d, shared, bindings=None):
    """A private copy of the pinned simulator for every supply use: validate-team must never run in the shared install
    (the CLI may write config/config.js on first use). Both copies must match the controller's pinned digest; the
    copy's own config/config.js, if the CLI ever writes one, is the only file allowed to differ."""
    import shutil
    bindings = pathlib.Path(bindings or CONTROLLER_BINDINGS)
    pin = json.loads(bindings.read_bytes())["simulator"]
    want = pin["nativeDistDataConfigDigest"]["sha256"]
    priv = d / "ps-private/node_modules/pokemon-showdown"
    if not priv.exists():
        if package_digest(shared) != want:
            raise SystemExit("shared simulator install does not match the controller's pinned digest")
        shutil.copytree(shared, priv, symlinks=True)
    got = package_digest(priv, skip={"config/config.js"})
    if got != want:
        raise SystemExit(f"private simulator copy digest {got} != pinned {want}")
    os.environ["NODE_PATH"] = str(pathlib.Path(shared).resolve().parent)  # its dependencies, read-only
    pkg = json.loads((priv / "package.json").read_bytes())
    return str(priv.resolve()), {"package": f"pokemon-showdown@{pkg['version']}", "pinnedDigest": want, "verifiedDigest": got,
                       "npmIntegrity": pin.get("npmIntegrity"), "bindingsSha256": sha_file(bindings),
                       "privateCopy": str(priv.relative_to(d))}


# ---------------------------------------------------------------- masked known-team audit

def cmd_audit(a):
    d = pathlib.Path(a.dir)
    ps, _ = private_showdown(d, a.showdown, a.bindings)
    files = sorted(p for root in a.pslogs for p in pathlib.Path(root).glob("*/gen9uu/*/*.log.json"))
    files = sorted(files, key=lambda p: sha_text("cert-a1-audit:" + p.name))[: a.limit]
    recs = []
    for p in files:
        x = json.loads(p.read_bytes())
        if not x.get("p1team") or not x.get("p2team"):
            continue
        log = "\n".join(l for l in x["log"] if not l.startswith(("|j|", "|J|", "|l|", "|L|", "|c|", "|player|")))
        recs.append({"id": p.name, "log": log, "truth": {"p1": x["p1team"], "p2": x["p2team"]}})
    out = run_sets(d, recs, ps, a.node)
    tid = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
    c, failures = collections.Counter(), []
    for o in out.values():
        for k in ("p1", "p2"):
            s, truth = o["seats"][k], {tid(t["species"] or t["name"]): t for t in o["truthSets"][k]}
            c["seats"] += 1
            if s.get("reason"):
                c["seatRejected"] += 1; c["reject:" + s["reason"]] += 1
                fs = s.get("failedSpecies")
                failures.append({"fixture": o["id"], "seat": k, "reason": s["reason"], "failedSpecies": fs,
                                 "revealed": next((r for r in s.get("revealed") or [] if r["species"] == fs), None),
                                 "truth": truth.get(tid(fs)) if fs else None, "species": s.get("species")})
            for i, rv in enumerate(s.get("revealed") or []):
                t = truth.get(tid(rv["species"])) or next((v for kk, v in truth.items() if kk.startswith(tid(rv["species"]))), None)
                if t is None:
                    c["speciesMismatch"] += 1
                    if len(failures) < 400:
                        failures.append({"fixture": o["id"], "seat": k, "reason": "species_mismatch", "species": rv["species"],
                                         "truthSpecies": sorted(truth)})
                    continue
                for f, tf in (("item", "item"), ("ability", "ability"), ("tera", "teraType")):
                    if rv[f]:
                        c[f"revealed_{f}"] += 1; c[f"revealed_{f}_ok"] += tid(rv[f]) == tid(t[tf])
                tm = {tid(m) for m in t["moves"]}
                c["revealed_moves"] += len(rv["moves"]); c["revealed_moves_ok"] += sum(tid(m) in tm for m in rv["moves"])
                if not s.get("sets"):
                    continue
                cs, imp = s["sets"][i], s["imputed"][i]
                for f, tf in (("item", "item"), ("ability", "ability"), ("tera", "teraType")):
                    cf = "teraType" if f == "tera" else f
                    if imp[f]:
                        c[f"imputed_{f}"] += 1; c[f"imputed_{f}_ok"] += tid(cs[cf]) == tid(t[tf])
                c["imputed_nature"] += 1; c["imputed_nature_ok"] += tid(cs["nature"]) == tid(t.get("nature"))
                tev = t.get("evs") or {}
                c["imputed_evs_exact"] += all(cs["evs"][k2] == tev.get(k2, 0) for k2 in cs["evs"])
                im = [m for m, flag in zip(cs["moves"], imp["moves"]) if flag]
                c["imputed_moves"] += len(im); c["imputed_moves_ok"] += sum(tid(m) in tm for m in im)
                c["completed_mons"] += 1; c["full_moveset_exact"] += {tid(m) for m in cs["moves"]} == tm
                c["revealed_move_count_" + str(min(len(rv["moves"]), 4))] += 1
    rate = lambda k: round(c[k + "_ok"] / c[k], 4) if c[k] else None
    report = {"schema": "cert-a1-masked-fixture-audit@1", "fixtures": len(recs), "battles": len(out),
              "source": "self-play battle logs with known packed teams (team-pool sets); spectator log only",
              "counts": dict(c),
              "revealedAccuracy": {f: rate(f"revealed_{f}") for f in ("item", "ability", "tera", "moves")},
              "imputedAccuracy": {f: rate(f"imputed_{f}") for f in ("item", "ability", "tera", "nature", "moves")},
              "evsExact": round(c["imputed_evs_exact"] / c["completed_mons"], 4) if c["completed_mons"] else None,
              "fullMovesetExact": round(c["full_moveset_exact"] / c["completed_mons"], 4) if c["completed_mons"] else None,
              "producer": {f: sha_file(HERE / f) for f in ("cert_supply.py", "cert_sets.mjs")},
              "statsSha256": sha_file(d / "stats/stats.json"), "failures": failures}
    (d / "audit").mkdir(exist_ok=True)
    write_json(d / "audit/masked-fixture-audit.json", report)
    print(json.dumps({k: report[k] for k in ("fixtures", "revealedAccuracy", "imputedAccuracy", "evsExact", "fullMovesetExact")}))


def cmd_refresh(a):
    # qualify once to list every candidate family, scan them for prior use, then rebuild exclusions and qualify again
    for step in (cmd_index, cmd_fetch, cmd_exclusions, cmd_qualify, cmd_scan, cmd_exclusions, cmd_qualify):
        if step(a):
            return 1


# ---------------------------------------------------------------- attempt 2 (opt-in; never changes attempt 1's inputs)

A2_DIR = ROOT / "tmp/cert-a2-supply"  # outside scan_roots(): F/* and tmp/uu-*
A1_DIR = ROOT / F / "cert-a1-supply"
NOMINATIONS = [ROOT / F / name / "nomination-families.json"
               for name in ("uu-ensemble-distill-v1", "uu-actor-ensemble-v2")]


def checked_roster(family, species):
    if len(species) != 6 or len(set(species)) != 6 or sha_text("|".join(sorted(species))) != family:
        raise ValueError("invalid six-species family roster")
    return sorted(species)


def a2_exclusions(a):
    d = pathlib.Path(a.dir).resolve()
    previous = d / "attempt1-reservations.json"
    reserved = json.loads(previous.read_bytes()) if previous.exists() else {"families": {}, "rosters": {}, "sources": {}}
    sources, gaps = [], []
    exclusion = A1_DIR / "exclusions.json"
    original = json.loads(exclusion.read_bytes())
    if not original["families"]:
        raise ValueError("empty attempt-1 exclusions")
    reserved["families"].update({h: "attempt1Exclusions" for h in original["families"]})
    gaps += ["attempt-1 exclusion missing: " + s["category"] for s in original["sources"] if s.get("missing")]
    manifests = [A1_DIR / "manifest-interim.json", *sorted((d / "attempt1-manifests").glob("*.json"))]
    final = A1_DIR / "manifest-final.json"
    if final.exists():
        manifests.append(final)
    else:
        gaps.append("attempt-1 final manifest not yet available")
    for p in [exclusion, *manifests]:
        digest = sha_file(p)
        reserved["sources"][digest] = {"path": str(p.relative_to(ROOT)), "sha256": digest}
    for p in manifests:
        m = json.loads(p.read_bytes())
        if not m["pairs"]:
            raise ValueError("empty attempt-1 manifest")
        for pair in m["pairs"]:
            if len(pair["seats"]) != 2:
                raise ValueError("attempt-1 pair must have both seats")
            for seat in pair["seats"]:
                h = seat["familySha256"]
                reserved["rosters"][h] = checked_roster(h, seat["species"])
                reserved["families"][h] = "attempt1Manifest"
    write_json(previous, reserved)  # monotone union: disappearing interim rows never become fresh
    deny = dict(reserved["families"])
    roster_lookup = {sha_text("|".join(sorted(r))): sorted(r) for r in member_species_sets()}
    roster_lookup.update(reserved["rosters"])
    for p in (A1_DIR / "sets.jsonl", d / "sets.jsonl"):
        for row in read_jsonl(p):
            for seat in row.get("seats", {}).values():
                if seat.get("familySha256") and len(seat.get("species", [])) == 6:
                    roster_lookup[seat["familySha256"]] = checked_roster(seat["familySha256"], seat["species"])
    lineages = dict(reserved["rosters"])
    for p in NOMINATIONS:
        label = p.parent.name
        src = {"category": label, "path": str(p.relative_to(ROOT))}
        if not p.exists():
            src["missing"] = True
            gaps.append(label + ": nomination declaration missing")
        else:
            x = json.loads(p.read_bytes())
            if (x.get("schema") != "uu-nomination-families@1" or not isinstance(x.get("candidate"), str)
                    or type(x.get("complete")) is not bool or not isinstance(x.get("sources"), list)
                    or not isinstance(x.get("familyKeys"), list)
                    or any(not re.fullmatch(r"[a-f0-9]{64}", h) for h in x["familyKeys"])):
                raise ValueError("malformed nomination declaration: " + label)
            for ref in x["sources"]:
                path = ROOT / ref["path"]
                if pathlib.Path(ref["path"]).is_absolute() or not path.resolve().is_relative_to(ROOT.resolve()):
                    raise ValueError("nomination source must be project-relative")
                if sha_file(path) != ref["sha256"]:
                    raise ValueError("nomination source digest drift: " + label)
            if not x["complete"] or not x["familyKeys"] or not x["sources"]:
                gaps.append(label + ": nomination declaration incomplete")
            src.update(sha256=sha_file(p), families=len(set(x["familyKeys"])), complete=x["complete"])
            unresolved = 0
            for h in x["familyKeys"]:
                deny.setdefault(h, label)
                if h in roster_lookup:
                    lineages[h] = roster_lookup[h]
                else:
                    unresolved += 1
            if unresolved:
                gaps.append(f"{label}: {unresolved} family rosters unresolved for lineage exclusion")
        sources.append(src)
    scan = d / "prior-use-scan.json"
    if scan.exists():
        for h in json.loads(scan.read_bytes())["familyHits"]:
            deny.setdefault(h, "priorUseSupplyScan")
        sources.append({"category": "priorUseSupplyScan", "path": str(scan.relative_to(ROOT)), "sha256": sha_file(scan)})
    else:
        gaps.append("attempt-2 prior-use scan not yet available")
    sources += [{"category": "attempt1Reserved", **s} for s in reserved["sources"].values()]
    write_json(d / "exclusions.json", {"schema": "cert-a2-supply-exclusions@1", "sources": sources,
               "familyCount": len(deny), "families": dict(sorted(deny.items())),
               "lineageRosters": [r for _, r in sorted(lineages.items())], "openGaps": gaps})


def a2_hf(a):
    """Check the live archive revision; reuse extracted pseudonymous data or extract verified shards then delete them."""
    base = "https://huggingface.co"
    repo = "HolidayOugi/pokemon-showdown-replays"
    revision = json.loads(get(f"{base}/api/datasets/{repo}", a.sleep))["sha"]
    d = pathlib.Path(a.dir)
    source = d / "index/hf-source.json"
    old = json.loads(source.read_bytes()) if source.exists() else {}
    files = json.loads(get(f"{base}/api/datasets/{repo}/tree/{revision}?recursive=true&limit=1000", a.sleep))
    shards = [r for r in files if re.fullmatch(r"\[Gen 9\] UU(?:_part\d+)?\.parquet", r["path"])]
    if not shards:
        raise ValueError("archive has no gen9uu shards")
    # The original extraction inspected part1 and proved it predates the window; retain its source evidence.
    known = {r["sha256"] for r in old.get("files", [])}
    receipt = d / "index/hf-refresh.json"
    if receipt.exists():
        known.update(json.loads(receipt.read_bytes()).get("extractedShas", []))
    todo = [r for r in shards if r["lfs"]["oid"] not in known]
    if todo:
        import pyarrow.parquet  # fail before any username-bearing download
        download = d / "hf-download"
        download.mkdir(exist_ok=True)
        # Only this namespace's interrupted raw downloads are deleted.
        for p in download.glob("*.parquet"):
            p.unlink()
        try:
            paths = []
            for i, row in enumerate(todo):
                usage = shutil.disk_usage(d)
                if (usage.free - row["size"]) / usage.total <= .15:
                    raise RuntimeError("disk free floor: download refused")
                p = download / f"part-{i}.parquet"
                url = f"{base}/datasets/{repo}/resolve/{revision}/" + urllib.parse.quote(row["path"])
                time.sleep(a.sleep)
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, p.open("wb") as f:
                    shutil.copyfileobj(r, f)
                if sha_file(p) != row["lfs"]["oid"]:
                    raise ValueError("archive shard SHA mismatch")
                paths.append(str(p))
            # Preserve the previous index: changed archives may omit older rows.
            earlier = {r["id"]: r for r in read_jsonl(d / "index/hf-index.jsonl")}
            cmd_hf(types.SimpleNamespace(**vars(a), parquet=paths, revision=revision))
            earlier.update({r["id"]: r for r in read_jsonl(d / "index/hf-index.jsonl")})
            (d / "index/hf-index.jsonl").write_text("".join(json.dumps(r) + "\n" for _, r in sorted(earlier.items())))
            known.update(r["lfs"]["oid"] for r in todo)
        finally:
            for p in download.glob("*.parquet"):
                p.unlink()
    write_json(receipt, {"revision": revision, "checkedUtc": now_utc().isoformat(),
               "extractedShas": sorted(known), "downloadedShards": len(todo), "rawDownloadsDeleted": True,
               "shards": [{"path": r["path"], "sha256": r["lfs"]["oid"]} for r in shards]})


def a2_prepare(a):
    """Reuse only pseudonymized A1 harvest and frozen reconstruction inputs; never write through to A1."""
    d = pathlib.Path(a.dir)
    if not (d / "seed.json").exists():
        for row in read_jsonl(A1_DIR / "raw/manifest.jsonl"):
            if len(row["players"]) != 2 or any(not re.fullmatch(r"u[0-9a-f]{12}", p) for p in row["players"]):
                raise ValueError("source harvest is not pseudonymized")
        for name in ("raw", "index", "stats"):
            shutil.copytree(A1_DIR / name, d / name, dirs_exist_ok=True)
        write_json(d / "seed.json", {"source": str(A1_DIR.relative_to(ROOT)),
                   "rawManifestSha256": sha_file(A1_DIR / "raw/manifest.jsonl"),
                   "hfSourceSha256": sha_file(A1_DIR / "index/hf-source.json")})
    audit = A1_DIR / "audit/masked-fixture-audit.json"
    x = json.loads(audit.read_bytes())
    if (x["producer"]["cert_sets.mjs"] != sha_file(HERE / "cert_sets.mjs")
            or x["statsSha256"] != sha_file(d / "stats/stats.json")
            or x["fixtures"] < 300 or any(v != 1 for v in x["revealedAccuracy"].values())):
        raise ValueError("inherited hidden-set audit does not bind this extractor/stats or fails revealed accuracy")
    (d / "audit").mkdir(exist_ok=True)
    shutil.copyfile(audit, d / "audit/masked-fixture-audit.json")
    write_json(d / "audit/reuse.json", {"path": str(audit.relative_to(ROOT)), "sha256": sha_file(audit),
               "basis": "unchanged cert_sets.mjs, frozen completion stats; 300 known-team fixtures", "rerun": False})


def a2_resource_reason(when, available_gib, cpu, free_fraction):
    start = datetime.datetime(2026, 11, 17, 23, tzinfo=ET)
    # Conservative inclusive Nov 26: re-enable Nov 27 only after the lead checks cohort completion.
    end = datetime.datetime(2026, 11, 27, tzinfo=ET)
    if start <= when.astimezone(ET) < end:
        return "CERTIFICATION_QUIET_WINDOW"
    if free_fraction <= .15:
        return "DISK_FLOOR"
    if available_gib < 40 or cpu > 85:
        return "YIELD_RESOURCES"
    return None


def cmd_refresh_a2(a):
    """One writer; a supervised process group yields all extraction/validator children, not merely its launcher."""
    if pathlib.Path(a.dir).resolve() != A2_DIR.resolve() or A2_DIR.is_symlink():
        raise ValueError("attempt 2 must use tmp/cert-a2-supply, outside attempt-1 scan roots")
    a.attempt2, a.final = True, False
    d = pathlib.Path(a.dir)
    if a.a2_worker:
        os.kill(os.getpid(), signal.SIGSTOP)  # admission before first data access
        producer = json.loads((d / "producer.json").read_bytes())
        if any(sha_file(ROOT / p) != h for p, h in producer["files"].items()):
            raise ValueError("committed supply producer drift")
        a2_prepare(a)
        a2_hf(a)
        for step in (cmd_index, cmd_fetch, cmd_exclusions, cmd_qualify, cmd_scan, cmd_exclusions, cmd_qualify):
            if step(types.SimpleNamespace(**vars(a))):
                return 1
        return 0
    import fcntl
    import psutil
    d.mkdir(parents=True, exist_ok=True)
    with (d / "refresh.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another attempt-2 refresh holds the writer lock")
        if psutil.Process().nice() < 19:
            raise SystemExit("attempt-2 refresh requires nice 19")
        child = None
        started = time.monotonic()
        report = {"phase": "ADMISSION", "startedUtc": now_utc().isoformat()}
        try:
            while True:
                disk = shutil.disk_usage(d)
                available, cpu = psutil.virtual_memory().available / 2**30, psutil.cpu_percent(interval=1)
                reason = a2_resource_reason(now_utc(), available, cpu, disk.free / disk.total)
                report.update(phase=reason or "RUNNING", availableGiB=available, cpuPercent=cpu,
                              diskFreeFraction=disk.free / disk.total, observedUtc=now_utc().isoformat())
                write_json(d / "refresh-status.json", report)
                if reason in ("DISK_FLOOR", "CERTIFICATION_QUIET_WINDOW") or time.monotonic() - started > 21600:
                    return 75
                if child is None:
                    if reason:
                        continue
                    child = subprocess.Popen([sys.executable, "-I", str(HERE / "cert_supply.py"),
                                              *sys.argv[1:], "--a2-worker"], start_new_session=True)
                    # Wait for child's admission stop, so a fast SIGCONT cannot be lost before SIGSTOP.
                    os.waitpid(child.pid, os.WUNTRACED)
                if child.poll() is not None:
                    report.update(phase="COMPLETED" if child.returncode == 0 else "FAILED", returncode=child.returncode)
                    write_json(d / "refresh-status.json", report)
                    return child.returncode
                os.killpg(child.pid, signal.SIGSTOP if reason else signal.SIGCONT)
        finally:
            if child is not None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    os.killpg(child.pid, signal.SIGCONT)
                except ProcessLookupError:
                    pass
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            # Even a killed extractor never leaves username-bearing shards behind.
            for p in (d / "hf-download").glob("*.parquet"):
                p.unlink()


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats"); s.add_argument("--months", nargs="+", required=True)
    s.add_argument("--fallback-formats", nargs="*", default=["gen9ou", "gen9ru", "gen9nu", "gen9pu", "gen9zu", "gen9lc"])
    s = sub.add_parser("index")
    s = sub.add_parser("hf"); s.add_argument("--parquet", nargs="+", required=True); s.add_argument("--revision", required=True)
    s = sub.add_parser("fetch")
    s = sub.add_parser("exclusions")
    s = sub.add_parser("scan")
    s = sub.add_parser("qualify"); s.add_argument("--final", action="store_true")
    s = sub.add_parser("audit"); s.add_argument("--pslogs", nargs="+", required=True); s.add_argument("--limit", type=int, default=300)
    s = sub.add_parser("refresh"); s.add_argument("--final", action="store_true")
    s = sub.add_parser("refresh-a2")
    s.add_argument("--a2-worker", action="store_true", help=argparse.SUPPRESS)
    for name, p in sub.choices.items():
        p.add_argument("--dir", required=True)
        if name in ("index", "fetch", "refresh", "refresh-a2"):
            p.add_argument("--sleep", type=float, default=2.0); p.add_argument("--max-pages", type=int, default=400)
        if name in ("hf", "fetch", "refresh", "refresh-a2"):
            p.add_argument("--salt-file", required=True)
        if name in ("qualify", "audit", "refresh", "refresh-a2"):
            p.add_argument("--showdown", required=True); p.add_argument("--node", default="node")
            p.add_argument("--bindings", help="controller bindings.json with the simulator pin (default: the controller's)")
        if name in ("qualify", "refresh", "refresh-a2"):
            p.add_argument("--registration", required=True, help="the attempt registration JSON")
            p.add_argument("--addendum", action="append", default=[], help="an addendum bound before the cutoff (repeat)")
        if name in ("exclusions", "refresh"):
            p.add_argument("--historical-uses", required=True, help="the historical certification-uses registry JSON")
    return ap


def main():
    a = parser().parse_args()
    try:
        return {"stats": cmd_stats, "index": cmd_index, "hf": cmd_hf, "fetch": cmd_fetch, "exclusions": cmd_exclusions,
                "qualify": cmd_qualify, "audit": cmd_audit, "scan": cmd_scan, "refresh": cmd_refresh, "refresh-a2": cmd_refresh_a2}[a.cmd](a)
    except subprocess.CalledProcessError as e:  # captured output would otherwise vanish behind a bare exit status
        sys.stderr.write(f"cert_supply: {' '.join(map(str, e.cmd))[:300]} exited {e.returncode}\n"
                         f"--- its stderr (last 4000 chars) ---\n{(e.stderr or '')[-4000:]}\n")
        raise


if __name__ == "__main__":
    sys.exit(main())
