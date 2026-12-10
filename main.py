#!/usr/bin/env python3
"""0/1 knapsack solver for make.fun's 0/1 Knapsack Blitz bounty.

Reads a batch of cases from the single .in file in /input (falling back to
stdin when there is no /input file, for local testing) and writes one answer
per case to /output/<same name>.out (stdout in the fallback mode).

Exact methods, picked per case by the cheapest bound the case meets:
  (4) every usable item fits  -> sum of values
  (1) n * W small             -> DP over capacities
  (2) n * total value small   -> DP over values (min weight per value)
  (3) n <= 30                 -> meet in the middle
Usable = weight <= W; value-0 items never change the answer and are dropped.
A dominated item (another usable item is no heavier and no less valuable)
is NOT dropped: pairwise dominance is invalid for 0/1 knapsack (the
dominating item may itself be taken in the optimum alongside the other one).
"""
import os
import sys
from bisect import bisect_right


def solve_capacity(items, W):
    """DP over capacities. dp[c] = best value with capacity exactly <= c.

    Plain backward loop: on this interpreter it matches or beats the
    slice-comprehension form (which pays two O(W) slice copies per item)
    and needs no extra memory.
    """
    dp = [0] * (W + 1)
    for w, v in items:
        for c in range(W, w - 1, -1):
            nv = dp[c - w] + v
            if nv > dp[c]:
                dp[c] = nv
    return dp[W]


def solve_value(items, W, total_v):
    """DP over values. dp[v] = min weight achieving exactly value v."""
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for w, v in items:
        for c in range(total_v, v - 1, -1):
            nw = dp[c - v] + w
            if nw < dp[c]:
                dp[c] = nw
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def solve_frontier(items, W):
    """Exact Pareto-frontier method (list of best (weight, value) pairs).

    Defensive fallback only: it is used solely if a case met none of the
    four bounds (the rules guarantee one always holds), so it should never
    run on the hidden tests. A pair is useless when another pair is no
    heavier and no less valuable -- valid for pairs, unlike for items.
    """
    frontier = [(0, 0)]
    for w, v in items:
        new = [(sw + w, sv + v) for sw, sv in frontier if sw + w <= W]
        merged = sorted(frontier + new)
        pruned = []
        mv = -1
        for sw, sv in merged:
            if sv > mv:
                mv = sv
                pruned.append((sw, sv))
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def topk_prune(items, W):
    """Drop items that can never be taken: among items of equal weight w,
    at most W//w fit, so only the W//w most valuable of them can appear in
    any feasible solution. Valid: any solution using a dropped item can swap
    in an unused kept item of the same weight worth at least as much (if all
    kept ones were used, the solution would already hold W//w + 1 of them,
    over capacity). Returns the pruned list (same list if nothing dropped).
    """
    by_weight = {}
    for w, v in items:
        bucket = by_weight.get(w)
        if bucket is None:
            by_weight[w] = [v]
        else:
            bucket.append(v)
    kept = []
    dropped = False
    for w, vs in by_weight.items():
        k = W // w
        if len(vs) > k:
            dropped = True
            vs.sort(reverse=True)
            kept.extend((w, v) for v in vs[:k])
        else:
            kept.extend((w, v) for v in vs)
    return kept if dropped else items


def solve_mitm(items, W):
    """Meet in the middle: enumerate both halves, sort + prefix max + bisect."""
    n = len(items)
    half = n // 2
    first, second = items[:half], items[half:]

    # Second half: all feasible (weight, value) pairs, pruned to the
    # Pareto frontier (sorted by weight, strictly increasing best value).
    subs = [(0, 0)]
    for w, v in second:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    subs.sort()
    ws = []
    best = []
    mv = -1
    for sw, sv in subs:
        if sv > mv:
            mv = sv
            ws.append(sw)
            best.append(sv)

    # First half: for each feasible pair, take the best compatible second half.
    ans = 0
    subs = [(0, 0)]
    for w, v in first:
        subs += [(sw + w, sv + v) for sw, sv in subs if sw + w <= W]
    for sw, sv in subs:
        i = bisect_right(ws, W - sw) - 1
        if i >= 0:
            tot = sv + best[i]
            if tot > ans:
                ans = tot
    return ans


def solve_case(items, W):
    """items: list of (weight, value) already filtered to usable, value > 0."""
    n = len(items)
    if n == 0 or W == 0:
        return 0
    if n == 1:
        return items[0][1]

    # NOTE: no dominance pruning here. Pairwise "dominance" (drop j when
    # another item is no heavier and no less valuable) is NOT valid for 0/1
    # knapsack: the dominating item may itself be taken in the optimum
    # alongside j, e.g. (5,28), (5,28), (6,30) with W=10 needs both (5,28)s.
    # The DPs below are fast enough without it (n*W / n*V <= 2e6 per bound).

    total_w = 0
    total_v = 0
    for w, v in items:
        total_w += w
        total_v += v
    if total_w <= W:
        return total_v

    # Same-weight top-k prune: only worth it when there are enough items
    # for duplicates to matter (the 20,000-item / W=60 test collapses from
    # 20,000 items to ~260 this way).
    if n > 100:
        items = topk_prune(items, W)
        n = len(items)
        total_w = 0
        total_v = 0
        for w, v in items:
            total_w += w
            total_v += v
        if total_w <= W:
            return total_v

    cost_w = n * W
    cost_v = n * total_v
    if n <= 30:
        # Meet in the middle enumerates ~2**(n/2) subsets per half; use it
        # when that is clearly cheaper than either DP.
        mitm = (1 << (n // 2)) + (1 << (n - n // 2))
        if mitm * 4 < cost_w and mitm * 4 < cost_v:
            return solve_mitm(items, W)
    if cost_w <= 2_000_000 or cost_v <= 2_000_000:
        if cost_w <= cost_v:
            return solve_capacity(items, W)
        return solve_value(items, W, total_v)
    if n <= 30:
        return solve_mitm(items, W)
    # No bound met (the rules guarantee this never happens): fall back to
    # the exact frontier method rather than running a huge DP.
    return solve_frontier(items, W)


def main():
    in_path = None
    out_path = None
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            in_path = "/input/" + name
            out_path = "/output/" + name[:-3] + ".out"
            break

    if in_path is None:
        data = sys.stdin.buffer.read()
    else:
        with open(in_path, "rb") as f:
            data = f.read()

    nums = list(map(int, data.split()))
    if not nums:
        answers = []
    else:
        t = nums[0]
        idx = 1
        answers = []
        append = answers.append
        for _ in range(t):
            n_items = nums[idx]
            W = nums[idx + 1]
            idx += 2
            if n_items == 0 or W == 0:
                # Still have to skip the item lines (there are none when
                # n_items == 0; W == 0 items are all unusable but present).
                idx += 2 * n_items
                append(0)
                continue
            items = []
            append_item = items.append
            for _ in range(n_items):
                w = nums[idx]
                v = nums[idx + 1]
                idx += 2
                if w <= W and v > 0:
                    append_item((w, v))
            append(solve_case(items, W))

    out = "\n".join(map(str, answers))
    if out:
        out += "\n"
    if out_path is None:
        sys.stdout.write(out)
    else:
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(out)
        # The grader reads outputs as another user: make sure the file is
        # world-readable regardless of the sandbox umask.
        os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()
