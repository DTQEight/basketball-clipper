# -*- coding: utf-8 -*-
"""按视频留一（LOOCV）评估 AI 复核阈值：min_precision 约束下的最大召回。

用法：
    env\\Scripts\\python.exe training\\eval_loocv.py
    env\\Scripts\\python.exe training\\eval_loocv.py --min-precision 0.92

数据来源：
  · 优先 cache/history/*.json 的 verify_snapshot.scores（覆盖全部场次）
  · 快照缺失时回退 cache/clip_cache.json 的 clips[].score
真值只用**人工**标签 labels.kept / labels.deleted，模型自动 √/× 不参与
（否则用阈值产出的 auto_kept 当真值评同一分数，AUC/精确率必然虚高）。

评估口径：
  1. 每折拿一场做测试集，其余场次做训练集；
  2. 用训练集分数的 Q95 作为参考分位，对测试场做与线上同形的校准
     shift = max(0, ref_train - q95_heldout)（只把偏难场次的分数整体上抬）；
  3. 在**训练集**上选「精确率 ≥ min_precision 的最大召回」阈值，应用到测试集；
  4. 汇总所有折的测试集预测，给出池化精确率/召回率，并报告线上现役阈值
     0.68 的同口径表现作为对照。
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from services import state  # noqa: E402
from services import goal_verifier as gv  # noqa: E402

try:
    import numpy as np
except ImportError:  # pragma: no cover
    sys.exit("缺少 numpy")


def _pairs_from_record(rec):
    """返回 [(label, score)]，label=1 人工 √ / 0 人工 ×。"""
    labels = rec.get("labels") or {}
    kept = {round(float(t), 3) for t in (labels.get("kept") or [])}
    dele = {round(float(t), 3) for t in (labels.get("deleted") or [])}
    if not kept and not dele:
        return []
    scores = {}
    snap = rec.get("verify_snapshot") or {}
    for ts, s in (snap.get("scores") or {}).items():
        if s is not None:
            scores[round(float(ts), 3)] = float(s)
    if not scores:
        try:
            data = json.loads((ROOT / "cache" / "clip_cache.json").read_text(
                encoding="utf-8"))
            for item in data:
                if item.get("video") != rec.get("video"):
                    continue
                for c in item.get("clips") or []:
                    if c.get("score") is not None:
                        scores[round(float(c["ts"]), 3)] = float(c["score"])
                break
        except (OSError, ValueError):
            pass
    out = []
    for ts, s in scores.items():
        if ts in kept:
            out.append((1, s))
        elif ts in dele:
            out.append((0, s))
    return out


def _q95(vals):
    return float(np.percentile(np.asarray(vals, dtype=float), 95)) if vals else 0.0


def _pr(y, s, thr):
    tp = sum(1 for a, b in zip(y, s) if b >= thr and a == 1)
    fp = sum(1 for a, b in zip(y, s) if b >= thr and a == 0)
    fn = sum(1 for a, b in zip(y, s) if b < thr and a == 1)
    return tp / max(tp + fp, 1), tp / max(tp + fn, 1), tp + fp


def _best_thr(y, s, min_precision):
    """训练集上：精确率 ≥ min_precision 的最大召回阈值（并列取更高阈值）。"""
    best = None
    for thr in sorted({round(x, 3) for x in s}, reverse=True):
        p, r, n = _pr(y, s, thr)
        if n == 0 or p < min_precision:
            continue
        if best is None or r > best[1] + 1e-9:
            best = (thr, r, p)
    return best


def _auc(y, s):
    pos = [b for a, b in zip(y, s) if a == 1]
    neg = [b for a, b in zip(y, s) if a == 0]
    if not pos or not neg:
        return None
    # Mann-Whitney U（含并列 1/2 计分），避免额外依赖 sklearn
    wins = 0.0
    for p in pos:
        for n in neg:
            wins += 1.0 if p > n else (0.5 if p == n else 0.0)
    return wins / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-precision", type=float, default=0.90)
    ap.add_argument("--fixed-thr", type=float, default=None,
                    help="额外用该固定阈值做同口径对照（默认取线上现役 keep_thr）")
    args = ap.parse_args()

    games = []
    for rec in state.load_history():
        pairs = _pairs_from_record(rec)
        if pairs:
            games.append((Path(rec.get("video") or "?").name, pairs))
    if len(games) < 2:
        sys.exit(f"只有 {len(games)} 场有人工标签+分数的数据，LOOCV 至少需要 2 场")

    print(f"参与评估 {len(games)} 场 / {sum(len(p) for _, p in games)} 个已标注片段")
    print(f"约束：精确率 ≥ {args.min_precision:.2f}\n")

    pooled_y, pooled_s = [], []
    print(f"{'留出场次':<34}{'n':>5}{'AUC':>8}{'阈值':>7}{'精确':>8}{'召回':>8}")
    for i, (name, pairs) in enumerate(games):
        train = [p for j, (_, ps) in enumerate(games) if j != i for p in ps]
        if not train:
            continue
        ty = [a for a, _ in train]
        ts = [b for _, b in train]
        ref_q = _q95(ts)
        hold_y = [a for a, _ in pairs]
        shift = max(0.0, ref_q - _q95([b for _, b in pairs]))
        hold_s = [b + shift for _, b in pairs]
        best = _best_thr(ty, ts, args.min_precision)
        if best is None:
            print(f"{name:<34}{len(pairs):>5}{'-':>8}{'无解':>7}")
            continue
        thr = best[0]
        p, r, n = _pr(hold_y, hold_s, thr)
        auc = _auc(hold_y, hold_s)
        pooled_y.extend(hold_y)
        pooled_s.extend(hold_s)
        print(f"{name:<34}{len(pairs):>5}"
              f"{(f'{auc:.3f}' if auc is not None else '-'):>8}"
              f"{thr:>7.2f}{p:>8.3f}{r:>8.3f}")

    if pooled_y:
        print("\n—— 池化（所有留出折的测试预测）——")
        best = None
        for thr in sorted({round(x, 3) for x in pooled_s}, reverse=True):
            p, r, n = _pr(pooled_y, pooled_s, thr)
            if not n or p < args.min_precision:
                continue
            if best is None or r > best[1] + 1e-9:
                best = (thr, r, p, n)
        if best is not None:
            print(f"最大召回阈值 {best[0]:.2f}：精确率 {best[2]:.3f}  召回 "
                  f"{best[1]:.3f}（自动通过 {best[3]} / 人工 √ {sum(pooled_y)}）")
        fixed = args.fixed_thr if args.fixed_thr is not None else gv._read_ensemble()
        p, r, n = _pr(pooled_y, pooled_s, fixed)
        print(f"对照 现役阈值 {fixed:.2f}：精确率 {p:.3f}  召回 {r:.3f} "
              f"（自动通过 {n}）")
        auc = _auc(pooled_y, pooled_s)
        if auc is not None:
            print(f"池化 AUC = {auc:.4f}")


if __name__ == "__main__":
    main()
