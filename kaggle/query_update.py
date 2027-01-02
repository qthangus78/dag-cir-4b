"""Second search round: V10 scores of the first photos move the query vector, then the gallery is searched again.

Each query is refined alone from its own scores. No model weight changes, no label is read, and nothing is kept for the
next query. Follows ReFIT (arXiv 2305.11744) with the ridge anchor of TTT-Embed (arXiv 2608.12569).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from src.pipeline.stages import Stage1Record

Row = dict[str, Any]


def refine(queries: torch.Tensor, photos: torch.Tensor, scores: torch.Tensor, option: Row, cfg: Row) -> torch.Tensor:
    """Unit query vectors whose ranking of the scored photos follows the reranker.

    queries: (n, d) unit vectors. photos: (n, k, d) unit vectors. scores: (n, k) P(yes).
    """
    start, photos = queries.float(), photos.float()
    teacher = F.softmax(torch.logit(scores.float().clamp(1e-6, 1 - 1e-6)) / option["teacher_temperature"], dim=1)
    with torch.enable_grad():
        shift = torch.zeros_like(start, requires_grad=True)
        optimizer = torch.optim.Adam([shift], lr=cfg["lr"])
        for _ in range(cfg["steps"]):
            cosine = torch.einsum("nkd,nd->nk", photos, F.normalize(start + shift, dim=-1))
            student = F.log_softmax(cosine / cfg["student_temperature"], dim=1)
            loss = -(teacher * student).sum() + option["anchor"] * shift.square().sum()   # a sum, so queries stay independent
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return F.normalize(start + shift, dim=-1).detach()


def second_round(view: Any, records: list[Stage1Record], queries: torch.Tensor, option: Row, cfg: Row, depth: int
                 ) -> tuple[list[Stage1Record], list[Stage1Record]]:
    """The first photos of every record plus the best new photos of the refined query, `depth` in total.

    Returns the same photos twice: with the cosines of the original query, and with those of the refined query.
    """
    original, refined = [], []
    first = cfg["first"]
    for at in range(0, len(records), 64):
        part = records[at:at + 64]
        rows = torch.tensor([[view.place[i] for i in r.candidate_ids[:first]] for r in part], device=view.gallery.device)
        scores = torch.tensor([[view.p_yes[r.query_id, i] for i in r.candidate_ids[:first]] for r in part], device=view.gallery.device)
        before = queries[at:at + 64].to(view.gallery.device).float()
        after = refine(before, view.gallery[rows], scores, option, cfg["update"])
        for r, kept, old, new in zip(part, rows, before, after, strict=True):
            line = view.gallery @ new
            blocked = line.clone()
            blocked[kept] = -math.inf
            blocked[[view.place[i] for i in r.reference_ids if i in view.place]] = -math.inf
            chosen = torch.cat((kept, blocked.topk(depth - first).indices))
            near = (view.gallery[chosen] @ torch.stack([view.references[p] for p in r.reference_paths]).T).amax(dim=1).tolist()
            for target, cosine in ((original, view.gallery[chosen] @ old), (refined, line[chosen])):
                record = Stage1Record.from_json(r.to_json())
                record.candidate_ids = [view.ids[n] for n in chosen.tolist()]
                record.candidate_paths = [view.paths[n] for n in chosen.tolist()]
                record.stage1_scores, record.max_ref_sims = cosine.tolist(), list(near)
                target.append(record)
    return original, refined
