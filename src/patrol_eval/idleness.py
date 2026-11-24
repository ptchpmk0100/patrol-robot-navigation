"""Idleness per checkpoint (ticket 35): how long a checkpoint went unattended, read from the evaluator's own visit times (never from the stack).

For one pass of a patrol the record gives each checkpoint at most one visit, so two numbers are reported per checkpoint:
  first_s   time from the first pose row to the completion of the visit (None when never visited)
  final_s   time from the visit to the end of the record (the whole run, when never visited)
and worst_s = the larger of the two (the longest stretch without an attendance). A patrol that loops would use the gaps between visits; one pass
cannot show them. Skipped or unvisited checkpoints have first_s None and final_s = the run length, so they always have the largest idleness.
"""


def idleness(checkpoint_ids, done_at, t_start, t_end):
    """done_at: {id: completion time} of the visited checkpoints; times in the record's simulated seconds."""
    out = {}
    run = max(0.0, t_end - t_start)
    for cid in checkpoint_ids:
        t = done_at.get(cid)
        if t is None:
            out[cid] = {"first_s": None, "final_s": run, "worst_s": run}
        else:
            first, final = t - t_start, t_end - t
            out[cid] = {"first_s": first, "final_s": final, "worst_s": max(first, final)}
    return out


def summary(per_checkpoint):
    """Mean and worst of the worst_s over the checkpoints, for one verdict line."""
    w = [v["worst_s"] for v in per_checkpoint.values()]
    return {"mean_worst_s": sum(w) / len(w) if w else None, "max_worst_s": max(w) if w else None}
