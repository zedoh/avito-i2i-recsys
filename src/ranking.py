"""Кандидаты и ранжирование для запросов (request_id, user, anchor, t).

Схема скоринга кандидата b для запроса (u, a, t):
    score(b) = W_ANCHOR * sim(a, b)
             + W_USER  * sum_i w_i * sim(u_item_i, b)
             + W_CAT   * cat_score(b | microcat(a))

где sim(a,b) — нормализованная ко-визит схожесть, u_item_i — айтемы, с которыми
юзер взаимодействовал в окне (t - USER_WINDOW, t), w_i — вес события с затуханием,
cat_score — нормализованная недавняя популярность в микрокатегории якоря.

Всё, что используется на инференсе, считается только по событиям до времени запроса t
(или до глобального cutoff при построении модели) — ликов нет.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from src.config import (
    OUT_DIR, USER_WINDOW, USER_TAU, MAX_USER_ITEMS, W_ANCHOR, W_USER, W_CAT,
    N_CAND_ANCHOR, N_CAND_USER, N_CAND_CAT, TOP_K, EXCLUDE_SEEN, US,
)


class Model:
    """Артефакты модели, загруженные в память в numpy-структурах."""

    def __init__(self, tag: str):
        i2i = pl.read_parquet(OUT_DIR / f"i2i_{tag}.parquet").sort("item_a", maintain_order=True)
        self.A = i2i["item_a"].to_numpy().astype(np.int32)
        self.B = i2i["item_b"].to_numpy().astype(np.int32)
        self.S = i2i["sim"].to_numpy().astype(np.float32)
        self.n = len(self.A)
        self.i2i = i2i  # полный фрейм для векторизованного ранжирования

        # обратный индекс: "кто смотрел перед item_b" (incoming пары)
        rev = (i2i.sort(["item_b", "sim"], descending=[False, True])
               .group_by("item_b", maintain_order=True).head(100))
        self.RA = rev["item_b"].to_numpy().astype(np.int32)
        self.RB = rev["item_a"].to_numpy().astype(np.int32)
        self.RS = rev["sim"].to_numpy().astype(np.float32)

        meta = pl.read_parquet(OUT_DIR / f"meta.parquet").sort("item_id")
        self.meta_items = meta["item_id"].to_numpy().astype(np.int32)
        self.meta_microcat = meta["microcat_id"].to_numpy().astype(np.int32)
        self.meta = meta  # полный фрейм (item_id, microcat_id, location_id, region_id)

        cat = pl.read_parquet(OUT_DIR / f"cat_pop_{tag}.parquet")
        self.cat = cat
        self.cat_items: dict[int, np.ndarray] = {}
        self.cat_scores: dict[int, np.ndarray] = {}
        for part in cat.partition_by("microcat_id"):
            mc = part["microcat_id"][0]
            self.cat_items[int(mc)] = part["item_id"].to_numpy().astype(np.int64)
            self.cat_scores[int(mc)] = part["score"].to_numpy().astype(np.float32)

    def neighbors(self, item: int) -> tuple[np.ndarray, np.ndarray]:
        """Соседи айтема (b, sim), отсортированные по sim."""
        lo = np.searchsorted(self.A, item, side="left")
        hi = np.searchsorted(self.A, item, side="right")
        return self.B[lo:hi], self.S[lo:hi]

    def incoming(self, item: int) -> tuple[np.ndarray, np.ndarray]:
        """Айтемы, которые часто смотрели перед item."""
        lo = np.searchsorted(self.RA, item, side="left")
        hi = np.searchsorted(self.RA, item, side="right")
        return self.RB[lo:hi], self.RS[lo:hi]

    def microcat_of(self, item: int) -> int:
        idx = np.searchsorted(self.meta_items, item)
        if idx < len(self.meta_items) and self.meta_items[idx] == item:
            return int(self.meta_microcat[idx])
        return -1


def build_user_features(hist: pl.DataFrame, requests: pl.DataFrame,
                        window_us: int = USER_WINDOW, tau: int = USER_TAU,
                        max_items: int = MAX_USER_ITEMS,
                        event_type_id: int | None = None) -> dict:
    """Вес айтемов из истории юзера до времени запроса.

    Возвращает {request_id: (items, weights)} — до max_items айтемов.
    event_type_id — если задан, берём только события этого типа.
    """
    reqs = requests.select(["request_id", "user_id", "anchor_item_id",
                            "anchor_view_offset_us"])
    # узкий срез: только нужные юзеры и события не раньше окна до первого якоря
    t_min = int(reqs["anchor_view_offset_us"].min())
    h = hist.filter(
        pl.col("user_id").is_in(reqs["user_id"].unique())
        & (pl.col("event_time_offset_us") >= t_min - window_us)
    )
    joined = h.join(reqs, on="user_id")
    cond = (
        (pl.col("event_time_offset_us") < pl.col("anchor_view_offset_us"))
        & (pl.col("event_time_offset_us") >= pl.col("anchor_view_offset_us") - window_us)
        & (pl.col("item_id") != pl.col("anchor_item_id"))
    )
    if event_type_id is not None:
        cond = cond & (pl.col("event_type_id") == event_type_id)
    joined = joined.filter(cond)
    joined = joined.with_columns(
        (pl.col("w") * (-(pl.col("anchor_view_offset_us") - pl.col("event_time_offset_us"))
                        / tau).exp()).alias("uw")
    )
    agg = (joined.group_by(["request_id", "item_id"], maintain_order=True)
           .agg(pl.col("uw").sum().alias("uw")))
    # детерминизм: округляем вес и добавляем tiebreaker по item_id,
    # иначе при равных uw набор топ-айтемов юзера плавает между запусками
    agg = agg.with_columns(pl.col("uw").round(9))
    agg = agg.sort(["request_id", "uw", "item_id"],
                   descending=[False, True, False])
    top = agg.group_by("request_id", maintain_order=True).head(max_items)
    out: dict = {}
    items = top["item_id"].to_numpy()
    ws = top["uw"].to_numpy()
    rids = top["request_id"].to_numpy()
    order = np.argsort(rids, kind="stable")
    rids, items, ws = rids[order], items[order], ws[order]
    for rid, it, w in zip(rids, items, ws):
        out.setdefault(rid, ([], []))[0].append(int(it))
        out[rid][1].append(float(w))
    return out


def merge_user_features(a: dict, b: dict) -> dict:
    """Объединить два словаря юзер-фич (например, 24ч окно + фавориты за 7 дней)."""
    out: dict = {}
    for rid in set(a) | set(b):
        ia, wa = a.get(rid, ([], []))
        ib, wb = b.get(rid, ([], []))
        out[rid] = (ia + ib, wa + wb)
    return out


def rank_requests(model: Model, requests: pl.DataFrame,
                  user_feats: dict,
                  seen: dict[int, np.ndarray] | None = None,
                  w_anchor: float = W_ANCHOR, w_user: float = W_USER,
                  w_cat: float = W_CAT, exclude_seen: bool = EXCLUDE_SEEN,
                  use_incoming: bool = False, cat_boost: float = 0.0,
                  w_incoming: float = 0.5) -> dict:
    """Топ-TOP_K айтемов на каждый запрос. Возвращает {request_id: [item,...]}."""
    result: dict = {}
    seen_set_cache: dict[int, set] = {}

    def seen_set(u) -> set | None:
        if not exclude_seen or seen is None:
            return None
        s = seen_set_cache.get(u)
        if s is None:
            s = set(int(x) for x in seen.get(u, ()))
            seen_set_cache[u] = s
        return s

    for row in requests.iter_rows(named=True):
        rid = row["request_id"]
        u = row["user_id"]
        a = int(row["anchor_item_id"])
        t = int(row["anchor_view_offset_us"])
        mc = model.microcat_of(a)

        # --- кандидаты от якоря ---
        cand: dict[int, float] = {}
        nb, sim = model.neighbors(a)
        if len(nb):
            order = np.argsort(-sim, kind="stable")[:N_CAND_ANCHOR]
            for b, s in zip(nb[order], sim[order]):
                boost = cat_boost if (cat_boost and model.microcat_of(int(b)) == mc) else 0.0
                cand[int(b)] = cand.get(int(b), 0.0) + w_anchor * (float(s) + boost)

        # --- обратные пары: что смотрели перед якорем ---
        if use_incoming:
            nb, sim = model.incoming(a)
            if len(nb):
                order = np.argsort(-sim, kind="stable")[:N_CAND_ANCHOR]
                for b, s in zip(nb[order], sim[order]):
                    cand[int(b)] = cand.get(int(b), 0.0) + w_incoming * w_anchor * float(s)

        # --- кандидаты от истории юзера ---
        u_items, u_ws = user_feats.get(rid, ([], []))
        for ui, w_i in zip(u_items, u_ws):
            nb, sim = model.neighbors(ui)
            if len(nb):
                order = np.argsort(-sim, kind="stable")[:N_CAND_USER]
                for b, s in zip(nb[order], sim[order]):
                    cand[int(b)] = cand.get(int(b), 0.0) + w_user * w_i * float(s)

        # --- популярность микрокатегории якоря ---
        if mc in model.cat_items:
            items = model.cat_items[mc]
            scores = model.cat_scores[mc]
            for b, s in zip(items[:N_CAND_CAT], scores[:N_CAND_CAT]):
                cand[int(b)] = cand.get(int(b), 0.0) + w_cat * float(s)

        # --- фильтры ---
        cand.pop(a, None)
        ss = seen_set(u)
        if ss:
            cand = {b: s for b, s in cand.items() if b not in ss}

        ranked = sorted(cand.items(), key=lambda kv: -kv[1])
        result[rid] = [b for b, _ in ranked[:TOP_K]]

        # добиваем до TOP_K популярными айтемами категории (если мало)
        if len(result[rid]) < TOP_K and mc in model.cat_items:
            for b in model.cat_items[mc]:
                b = int(b)
                if b == a or b in result[rid] or (ss and b in ss):
                    continue
                result[rid].append(b)
                if len(result[rid]) >= TOP_K:
                    break
    return result


def rank_requests_v2(model: Model, requests: pl.DataFrame,
                     user_feats: dict, tag: str,
                     seen_pairs: pl.DataFrame | None = None,
                     w_anchor: float = W_ANCHOR, w_user: float = W_USER,
                     w_cat: float = W_CAT, exclude_seen: bool = EXCLUDE_SEEN,
                     use_incoming: bool = False, cat_boost: float = 0.0,
                     w_incoming: float = 0.5, region_boost: float = 0.0,
                     cat_boost_user: float = 0.0,
                     cat_boost_user_scaled: bool = False,
                     limit_user_cands: bool = False) -> dict:
    """Векторизованный вариант rank_requests (polars, та же математика).

    Быстрее Python-цикла на порядки; используется для экспериментов
    и генерации финальных ответов.
    seen_pairs: DataFrame (request_id, item_id) — уже просмотренные айтемы.
    """
    reqs = requests.select(["request_id", "user_id", "anchor_item_id"])
    # фреймы берём из уже загруженной модели — без повторных чтений с диска
    i2i = model.i2i
    meta = model.meta.select(["item_id", "microcat_id"])
    cat_pop = model.cat.rename({"score": "cat_score"})

    parts = []

    # --- кандидаты от якоря: sim(a, b) ---
    ac = reqs.join(i2i, left_on="anchor_item_id", right_on="item_a")
    ac = ac.rename({"item_b": "item_id"})
    ac = ac.with_columns((w_anchor * pl.col("sim")).alias("score"))
    if cat_boost or region_boost:
        meta2 = model.meta.select(["item_id", "microcat_id", "region_id"])
        amc = reqs.join(meta2, left_on="anchor_item_id", right_on="item_id") \
            .select(["request_id",
                     pl.col("microcat_id").alias("anchor_mc"),
                     pl.col("region_id").alias("anchor_region")])
        ac = ac.join(meta2.rename({"microcat_id": "cand_mc", "region_id": "cand_region"}),
                     on="item_id", how="left")
        ac = ac.join(amc, on="request_id")
        if cat_boost:
            ac = ac.with_columns(
                pl.when(pl.col("cand_mc") == pl.col("anchor_mc"))
                .then(pl.col("score") + w_anchor * cat_boost)
                .otherwise(pl.col("score")).alias("score")
            )
        if region_boost:
            ac = ac.with_columns(
                pl.when(pl.col("cand_region") == pl.col("anchor_region"))
                .then(pl.col("score") + w_anchor * region_boost)
                .otherwise(pl.col("score")).alias("score")
            )
    parts.append(ac.select(["request_id", "user_id", "item_id", "score"]))

    # --- обратные пары: что смотрели перед якорем ---
    if use_incoming:
        rev = i2i.rename({"item_b": "anchor_item_id", "item_a": "item_id"})
        ic = reqs.join(rev, on="anchor_item_id")
        ic = ic.with_columns((w_incoming * w_anchor * pl.col("sim")).alias("score"))
        parts.append(ic.select(["request_id", "user_id", "item_id", "score"]))

    # --- кандидаты от истории юзера ---
    if user_feats:
        uf_rows = [(rid, ui, w) for rid, (its, ws) in user_feats.items()
                   for ui, w in zip(its, ws)]
        uf = pl.DataFrame(uf_rows, schema=["request_id", "ui", "w"], orient="row")
        uc = uf.join(i2i.rename({"item_a": "ui"}), on="ui")
        if limit_user_cands:
            # как в цикле rank_requests: только топ соседей по каждому айтему юзера
            uc = (uc.sort(["request_id", "ui", "sim"],
                          descending=[False, False, True])
                  .group_by(["request_id", "ui"], maintain_order=True)
                  .head(N_CAND_USER))
        uc = uc.with_columns((w_user * pl.col("w") * pl.col("sim")).alias("score"))
        uc = uc.join(reqs, on="request_id")
        if cat_boost_user:
            # буст кандидатам юзера из той же микрокатегории, что и якорь
            amcu = reqs.join(meta, left_on="anchor_item_id", right_on="item_id") \
                .select(["request_id", pl.col("microcat_id").alias("anchor_mc")])
            uc = uc.join(meta.rename({"microcat_id": "cand_mc"}), 
                         left_on="item_b", right_on="item_id", how="left")
            uc = uc.join(amcu, on="request_id")
            if cat_boost_user_scaled:
                uc = uc.with_columns(
                    pl.when(pl.col("cand_mc") == pl.col("anchor_mc"))
                    .then(pl.col("score") + cat_boost_user * pl.col("w"))
                    .otherwise(pl.col("score")).alias("score")
                )
            else:
                uc = uc.with_columns(
                    pl.when(pl.col("cand_mc") == pl.col("anchor_mc"))
                    .then(pl.col("score") + cat_boost_user)
                    .otherwise(pl.col("score")).alias("score")
                )
        parts.append(uc.select(["request_id", "user_id", pl.col("item_b").alias("item_id"),
                                "score"]))

    # --- популярность микрокатегории якоря ---
    amc = reqs.join(meta, left_on="anchor_item_id", right_on="item_id")
    cc = amc.join(cat_pop, on="microcat_id")
    cc = cc.with_columns((w_cat * pl.col("cat_score")).alias("score"))
    parts.append(cc.select(["request_id", "user_id", "item_id", "score"]))

    cands = pl.concat(parts)
    # возвращаем якорь и убираем его из кандидатов
    cands = cands.join(reqs.select(["request_id", "anchor_item_id"]), on="request_id")
    cands = cands.filter(pl.col("item_id") != pl.col("anchor_item_id"))
    # группируем: сумма вкладов источников
    cands = cands.group_by(["request_id", "item_id"]).agg(
        pl.col("score").sum(), pl.col("user_id").first())
    # убираем просмотренные (только до времени запроса)
    if exclude_seen and seen_pairs is not None:
        cands = cands.join(seen_pairs, on=["request_id", "item_id"], how="anti")
    # округляем скор и добавляем tiebreaker по item_id:
    # иначе при равных скор-ах порядок плавает между запусками
    # (group_by отдаёт строки в недетерминированном порядке)
    cands = cands.with_columns(pl.col("score").round(9))
    cands = cands.sort(["request_id", "score", "item_id"],
                       descending=[False, True, False])
    top = cands.group_by("request_id", maintain_order=True).head(TOP_K)

    out: dict = {}
    for rid, it in zip(top["request_id"].to_list(), top["item_id"].to_list()):
        out.setdefault(rid, []).append(int(it))

    # добиваем до TOP_K популярными айтемами категории якоря (если мало)
    need = [rid for rid, lst in out.items() if len(lst) < TOP_K]
    seen_by_req: dict = {}
    if need and exclude_seen and seen_pairs is not None:
        for rid, items in (seen_pairs.filter(pl.col("request_id").is_in(need))
                           .group_by("request_id").agg(pl.col("item_id"))
                           .iter_rows()):
            seen_by_req[rid] = set(items)
    for row in requests.iter_rows(named=True):
        rid = row["request_id"]
        if len(out.get(rid, [])) >= TOP_K:
            continue
        a = int(row["anchor_item_id"])
        mc = model.microcat_of(a)
        ss = seen_by_req.get(rid, set())
        cur = out.setdefault(rid, [])
        if mc in model.cat_items:
            for b in model.cat_items[mc]:
                b = int(b)
                if b == a or b in cur or b in ss:
                    continue
                cur.append(b)
                if len(cur) >= TOP_K:
                    break
    return out
