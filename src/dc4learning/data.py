"""Self-play games on the server, and training datasets built from them.

    python -m dc4learning.data build --model gen0    # dataset from games where both teams ran gen0
    python -m dc4learning.data build --since 2026-11-10T10:03
    python -m dc4learning.data build --tournament 'selfplay-ddff1ad.gen1.*,selfplay-ddff1ad.gen2a.*'

The games are read from the server whenever they're needed (`games`, `load_match`); nothing the
server's database already holds is kept here. What is kept, under `config.data_dir()` (default
<repo>/data, not committed): datasets/<selection>-n<matches>-<hash>.npz (+ .json), see `build_dataset`.

Match names written by dc4learning.selfplay carry each team's version ID,
<client commit>.<model>.<model hash> (older matches: the image tag):
    <prefix>-<version>-<timestamp>-m<n>                  both teams the same version
    <prefix>-<version0>-vs-<version1>-<timestamp>-m<n>   team0 = version0 (throws first in end 1)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import versions
from .api import DC4Client, matches_any
from .config import data_dir, load_env
from .encoding import score_class, shot_to_action, stone_pixels
from .naming import finalize, slug

NAME_RE = re.compile(r"^(?P<prefix>.+?)-(?:(?P<img0>[^-]+)-vs-(?P<img1>[^-]+)|(?P<img>[^-]+))-\d{8}-\d{6}-m\d+$")


def images_from_name(name: str) -> tuple[str | None, str | None]:
    """(team0 image, team1 image) from a self-play match name; (None, None) for older names."""
    m = NAME_RE.match(name or "")
    if not m or (m["img"] and m["img"].isdigit()):  # "selfplay-20261109-..." has no image
        return None, None
    return (m["img0"], m["img1"]) if m["img0"] else (m["img"], m["img"])


def summarize(match: dict, last: pd.Series, ends_played: int) -> dict:
    """Per-match summary: teams, score by end, winner and clocks (from the final state)."""
    by_id = {match["first_team_id"]: "team0", match["second_team_id"]: "team1"}
    score = match.get("score") or {}
    s0 = list(score.get("team0") or [])[:ends_played]
    s1 = list(score.get("team1") or [])[:ends_played]
    return {
        "match_id": match["match_id"],
        "match_name": match["match_name"],
        "tournament_name": (match.get("tournament") or {}).get("tournament_name"),
        "started_at": match["started_at"],
        "finished_at": last["created_at"],
        "standard_end_count": match["standard_end_count"],
        "time_limit": match["time_limit"],
        "ends_played": ends_played,
        "extra_ends": max(0, ends_played - match["standard_end_count"]),
        "score0": s0,
        "score1": s1,
        "total0": int(sum(s0)),
        "total1": int(sum(s1)),
        "winner": by_id.get(last["winner_team_id"]),
        "time_left0": float(last["first_team_remaining_time"]),
        "time_left1": float(last["second_team_remaining_time"]),
    }


_client: DC4Client | None = None
_summaries: dict[str, dict] = {}  # finished matches never change: cached for this process only


def _server() -> DC4Client:
    global _client
    _client = _client or DC4Client()
    return _client


def _summary(match_id: str) -> dict | None:
    """Summary of a finished match from the server (the match and its last end only); None while
    it is still being played."""
    if match_id in _summaries:
        return _summaries[match_id]
    c = _server()
    ends = c.get(f"/matches/{match_id}/ends")
    if not ends:
        return None
    last_end = max(ends)
    states = c.get(f"/matches/{match_id}/ends/{last_end}/states")
    if not states:
        return None
    last = pd.Series(max(states, key=lambda st: (st["total_shot_number"], st["created_at"])))
    if last["winner_team_id"] is None:
        return None
    summary = summarize(c.get_match(match_id), last, last_end + 1)
    _summaries[match_id] = summary
    return summary


def games(
    prefix: str = "selfplay-", since: str | None = None, workers: int = 8, tournament: str | None = None
) -> pd.DataFrame:
    """Finished matches whose name starts with `prefix`, read from the server: one row per match
    with its summary, each team's versions (dc4learning.versions) and the flags below. With
    `tournament` (tournament-name patterns, see `api.matches_any`), the matches of those tournaments
    instead, whatever their names: only those are listed and read.

    Nothing is stored locally: the server's database is the record of the games."""
    listed = _server().list_matches(tournament)
    if listed.empty:
        return listed
    if not tournament:
        listed = listed[listed["match_name"].fillna("").str.startswith(prefix)]
    if since:
        listed = listed[pd.to_datetime(listed["started_at"]) >= pd.Timestamp(since)]
    ids = listed["match_id"].tolist()

    def fetch(match_id):
        try:
            return _summary(match_id)
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            print(f"{match_id}: skipped: {e}", file=sys.stderr)
            return None

    with ThreadPoolExecutor(workers) as pool:
        rows = [r for r in pool.map(fetch, ids) if r]
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    for col in ("image", "image_id", "client", "model", "model_sha256", "win_table"):
        for t in (0, 1):
            out[f"{col}{t}"] = None
    for i, row in out.iterrows():
        for t, v in enumerate(versions.match_versions(row["match_id"], row["match_name"]).values()):
            for col in ("image_id", "client", "model", "model_sha256", "win_table"):
                out.at[i, f"{col}{t}"] = v[col]
            out.at[i, f"image{t}"] = (v["image"] or "").rsplit(":", 1)[-1] or images_from_name(row["match_name"])[t]
    # time_loss: one side's clock ran out, so the result was decided by time, not play; the
    # unfinished end has no score (match_samples skips it). interrupted: the self-play record
    # marks the match as cut short by an outage; left out everywhere by default.
    out["time_loss"] = (out["time_left0"] <= 0) | (out["time_left1"] <= 0)
    out["interrupted"] = [(versions.match_record(m) or {}).get("status") == "interrupted" for m in out["match_id"]]
    out["started_at"] = pd.to_datetime(out["started_at"])
    out["finished_at"] = pd.to_datetime(out["finished_at"])
    return out.sort_values("started_at", ignore_index=True)


def load_match(match_id: str) -> tuple[dict, pd.DataFrame]:
    """(summary with the match JSON under "match", states) of a finished match, from the server."""
    c = _server()
    states = c.load_states(match_id)
    meta = dict(_summary(match_id) or {})
    meta["match"] = c.get_match(match_id)
    return meta, states


RECORD_VERSION = 1  # DigitalCurling4-CNN's kSearchRecordVersion this reads
RECORD_FIELDS = ("action", "visits", "explore_visits", "mean_value", "prior")


def record_dir(path: str | Path | None = None) -> Path | None:
    """Where the clients' search records are read from: `path`, else DC4_RECORD_DIR; None if neither."""
    load_env()
    path = path or os.environ.get("DC4_RECORD_DIR")
    return Path(path) if path else None


def record_file_name(match_id: str, team: int) -> str:
    """The client's file for a match and team (search_record.cpp, RecordFileName)."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", match_id) or "unknown-match"
    if set(name) == {"."}:
        name = "unknown-match"
    return f"{name}-team{team}.jsonl"


def load_records(directory: Path, match_id: str) -> dict[tuple[int, int], dict]:
    """The search records of one match, both teams, by (end, shot in the end) of the position searched.

    A client restarted mid-match appends to its file, so a position searched twice keeps its last
    record; a line cut short (the client stopped while writing) is skipped."""
    out: dict[tuple[int, int], dict] = {}
    for team in (0, 1):
        f = directory / record_file_name(match_id, team)
        if not f.is_file():
            continue
        for line in f.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("version") != RECORD_VERSION:
                raise ValueError(f"{f}: search record version {r.get('version')}, this reads {RECORD_VERSION}")
            out[(int(r["state"]["end"]), int(r["state"]["shot"]))] = r
    return out


def match_samples(meta: dict, states: pd.DataFrame, records: dict | None = None) -> dict[str, np.ndarray]:
    """Training samples of one match: one per shot thrown, from the position it was thrown from.

    policy = the shot the client chose (`actual_*`, the requested shot before execution noise),
    score = the hammer team's net points in that end.
    With `records` (`load_records`), also each position's search: "record" holds the record, or
    None where the client wrote none.
    """
    match = meta["match"]
    by_id = {match["first_team_id"]: "team0", match["second_team_id"]: "team1"}
    other = {"team0": "team1", "team1": "team0"}
    s0, s1 = meta["score0"], meta["score1"]
    out = {k: [] for k in ("pixels", "shot", "policy", "score", "end", "team", "won")}
    if records is not None:
        out["record"] = []
    for end, g in states.groupby("end_number"):
        first = g[g["total_shot_number"] == 0]
        if first.empty or end >= len(s0) or not (g["total_shot_number"] == 16).any():
            continue  # unfinished end (e.g. a side ran out of time): its score was never recorded
        hammer = other[by_id[first.iloc[-1]["next_shot_team_id"]]]
        net = (s0[end] - s1[end]) * (1 if hammer == "team0" else -1)
        thrown = g[g["actual_translational_velocity"].notna() & (g["total_shot_number"] < 16)]
        for _, row in thrown.drop_duplicates("total_shot_number", keep="last").iterrows():
            action = shot_to_action(
                row["actual_translational_velocity"], row["actual_angular_velocity"], row["actual_shot_angle"]
            )
            team = by_id.get(row["shot_team_id"])
            out["pixels"].append(stone_pixels(row["stones"], hammer))
            out["shot"].append(row["total_shot_number"])
            out["policy"].append(action)
            out["score"].append(score_class(net))
            out["end"].append(end)
            out["team"].append(0 if team == "team0" else 1)
            out["won"].append(meta["winner"] == team)
            if records is not None:
                out["record"].append(records.get((int(end), int(row["total_shot_number"]))))
    return out


def record_arrays(records: list[dict | None], policy: np.ndarray) -> dict[str, np.ndarray]:
    """Search records of the samples, in order, as flat arrays: sample i's root shots are
    rec_*[rec_start[i] : rec_start[i] + rec_count[i]] (rec_count 0: no record). Per sample:
    rec_value (the search's visit-weighted mean win probability, `search_value`), rec_root (the
    network's value, `root_value`), rec_chosen (`chosen_action`), rec_best (`best_action`, the
    search's own choice; records from before it was written: the chosen shot) and rec_sampled
    (temperature sampling played another shot than the best, so the end's result follows a
    deliberately different move: see `sampled_score_mask`). Win probabilities are the searching
    team's, the team throwing the sample's shot."""
    counts = np.array([len(r["actions"]["action"]) if r else 0 for r in records], dtype=np.int32)
    start = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)

    def flat(field, dtype):
        parts = [np.asarray(r["actions"][field], dtype=dtype) for r in records if r]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=dtype)

    out = {
        "rec_start": start,
        "rec_count": counts,
        "rec_action": flat("action", np.int16),
        "rec_visits": flat("visits", np.int32),
        "rec_explore_visits": flat("explore_visits", np.int32),
        "rec_mean_value": flat("mean_value", np.float32),
        "rec_prior": flat("prior", np.float32),
        "rec_value": np.array([r["search_value"] if r else np.nan for r in records], dtype=np.float32),
        "rec_root": np.array([r["root_value"] if r else np.nan for r in records], dtype=np.float32),
        "rec_chosen": np.array([r["chosen_action"] if r else -1 for r in records], dtype=np.int16),
        "rec_best": np.array([r.get("best_action", r["chosen_action"]) if r else -1 for r in records], dtype=np.int16),
    }
    out["rec_sampled"] = (counts > 0) & (out["rec_best"] != out["rec_chosen"])
    has = counts > 0
    mismatch = int((has & (out["rec_chosen"] != policy)).sum())
    print(
        f"search records: {int(has.sum())} of {len(records)} samples ({has.mean() if len(has) else 0:.1%}),"
        f" {counts[has].mean() if has.any() else 0:.0f} root shots each;"
        f" {mismatch} whose chosen shot isn't the played one;"
        f" {int(out['rec_sampled'].sum())} sampled instead of the search's best",
        file=sys.stderr,
    )
    return out


def sampled_score_mask(match: np.ndarray, end: np.ndarray, shot: np.ndarray, sampled: np.ndarray) -> np.ndarray:
    """Samples whose score target a sampled move biases: in an end where temperature sampling
    played another shot than the search's best, every position up to and including the last such
    shot. Their end result follows a deliberately different move, so it understates the position;
    positions after it were played normally and keep their target."""
    mask = np.zeros(len(shot), dtype=bool)
    if not sampled.any():
        return mask
    key = match.astype(np.int64) * 64 + end.astype(np.int64)
    last = {}
    for k, s in zip(key[sampled], shot[sampled]):
        last[k] = max(last.get(k, -1), int(s))
    limit = np.array([last.get(k, -1) for k in key])
    mask[:] = shot <= limit
    return mask


def select_matches(
    index: pd.DataFrame,
    image: str | None = None,
    model: str | None = None,
    client: str | None = None,
    since: str | None = None,
    include_interrupted: bool = False,
    include_time_losses: bool = True,
    until: str | None = None,
    tournament: str | None = None,
) -> pd.DataFrame:
    """Matches where both teams match the filters: `model` is a model name or sha256 prefix, or
    several separated by commas (each team plays one of them), `client` a client commit, `image` an
    image tag; `since` / `until` bound the start time (until: exclusive); `tournament` keeps the
    matches of tournaments whose name matches it (shell-style wildcards, comma-separated).
    Interrupted matches are left out, and games lost on time too if `include_time_losses` is False
    (see `games`)."""
    if not include_interrupted and "interrupted" in index:
        index = index[~index["interrupted"].astype(bool)]
    if not include_time_losses and "time_loss" in index:
        index = index[~index["time_loss"].astype(bool)]
    if image:
        index = index[(index["image0"] == image) & (index["image1"] == image)]
    if client:
        index = index[(index["client0"] == client) & (index["client1"] == client)]
    if model:
        models = [m.strip() for m in model.split(",") if m.strip()]

        def is_model(t):
            sha = index[f"model_sha256{t}"].fillna("")
            return index[f"model{t}"].isin(models) | sha.apply(lambda h: any(h.startswith(m) for m in models))

        index = index[is_model(0) & is_model(1)]
    if since:
        index = index[index["started_at"] >= pd.Timestamp(since)]
    if until:
        index = index[index["started_at"] < pd.Timestamp(until)]
    if tournament:
        index = index[[matches_any(n, tournament) for n in index["tournament_name"]]]
    return index


def selection_label(prefix: str, image=None, model=None, client=None, since=None, tournament=None) -> str:
    """The <selection> part of dataset and win table names, e.g. selfplay-gen0."""
    parts = [
        prefix,
        model,
        client and f"client-{client}",
        image and f"image-{image}",
        since and f"since-{since}",
        tournament and f"tournament-{tournament}",
    ]
    return slug("-".join(p for p in parts if p))


def played_by(index: pd.DataFrame) -> dict[str, int]:
    """Number of matches per pairing of versions, e.g. {"a604b03/gen0 vs a604b03/gen0": 506}."""
    v = (
        index["client0"].fillna("?")
        + "/"
        + index["model0"].fillna("?")
        + " vs "
        + index["client1"].fillna("?")
        + "/"
        + index["model1"].fillna("?")
    )
    return v.value_counts().to_dict()


def build_dataset(
    selection: str | None = None,
    image: str | None = None,
    since: str | None = None,
    root: Path | None = None,
    model: str | None = None,
    client: str | None = None,
    until: str | None = None,
    tournament: str | None = None,
    records: Path | None = None,
) -> Path:
    """Samples of finished matches (read from the server) where both teams match the filters.

    Writes datasets/<selection>-n<matches>-<hash>.npz and its sidecar .json: the filters, the
    match IDs, the versions that played them, and the commit of this code (dc4learning.naming).
    With `records` (a directory of the clients' search records), also the searches' root
    statistics (`record_arrays`), the targets of `dc4learning.train --policy-target winrate`.
    """
    root = root or data_dir()
    index = select_matches(
        games(since=since, tournament=tournament), image, model, client, until=until, tournament=tournament
    )
    selection = slug(selection or selection_label("selfplay", image, model, client, since, tournament))
    cols = {k: [] for k in ("pixels", "shot", "policy", "score", "end", "team", "won", "match")}
    if records:
        cols["record"] = []
    for i, match_id in enumerate(index["match_id"]):
        meta, states = load_match(match_id)
        s = match_samples(meta, states, load_records(records, match_id) if records else None)
        for k, v in s.items():
            cols[k].extend(v)
        cols["match"].extend([i] * len(s["shot"]))
    arrays = {
        "pixels": np.array(cols["pixels"], dtype=np.int8).reshape(-1, 2, 8, 2),
        "shot": np.array(cols["shot"], dtype=np.int8),
        "policy": np.array(cols["policy"], dtype=np.int16),
        "score": np.array(cols["score"], dtype=np.int8),
        "end": np.array(cols["end"], dtype=np.int8),
        "team": np.array(cols["team"], dtype=np.int8),
        "won": np.array(cols["won"], dtype=bool),
        "match": np.array(cols["match"], dtype=np.int32),
        "match_ids": index["match_id"].to_numpy(dtype=str),
    }
    if records:
        arrays.update(record_arrays(cols["record"], arrays["policy"]))
    tmp = root / "datasets" / f".{selection}.tmp.npz"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(tmp, **arrays)
    out = finalize(
        tmp,
        f"{selection}-n{len(index)}",
        ".npz",
        {
            "kind": "dataset",
            "params": {
                "image": image,
                "model": model,
                "client": client,
                "since": since,
                "until": until,
                "tournament": tournament,
                "records": bool(records),
            },
            "samples": len(arrays["shot"]),
            "samples_with_records": int((arrays["rec_count"] > 0).sum()) if records else 0,
            "played_by": played_by(index),
            "match_ids": index["match_id"].tolist(),
        },
    )
    off_grid = int((arrays["policy"] < 0).sum())
    print(
        f"{out}: {len(arrays['shot'])} samples from {len(index)} matches"
        f" ({off_grid} shots off the policy grid, kept without a policy target)",
        file=sys.stderr,
    )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a training dataset from finished matches on the server")
    b.add_argument("--selection", default=None, help="name part before -n<matches> (default: from the filters)")
    b.add_argument("--image", help="only matches where both teams used this client image (tag)")
    b.add_argument(
        "--model",
        help="only matches where both teams used this model (name or sha256 prefix; several: comma-separated)",
    )
    b.add_argument("--client", help="only matches where both teams used this client commit")
    b.add_argument("--since", help="only matches started at or after this time, e.g. 2026-11-09T02:30")
    b.add_argument("--until", help="only matches started before this time")
    b.add_argument(
        "--tournament",
        help="only matches in tournaments with this name (shell-style wildcards; several: comma-separated)."
        " Any match name, so evaluation tournaments can be chosen too",
    )
    b.add_argument(
        "--records",
        nargs="?",
        const="",
        default=None,
        help="add the clients' search records from this directory (no value: DC4_RECORD_DIR)",
    )
    args = p.parse_args(argv)
    records = None
    if args.records is not None:
        records = record_dir(args.records or None)
        if records is None or not records.is_dir():
            p.error(f"--records: no directory {records or '(DC4_RECORD_DIR is not set)'}")
    build_dataset(
        args.selection,
        args.image,
        args.since,
        model=args.model,
        client=args.client,
        until=args.until,
        tournament=args.tournament,
        records=records,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
