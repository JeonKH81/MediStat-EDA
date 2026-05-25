#!/usr/bin/env python3
"""
clinical-eda-report — 의학연구 tabular 데이터 EDA HTML 리포트 생성기

후향/전향 코호트, RCT·임상시험, case-control, cross-sectional, registry 등
디자인 무관. 행 = 관찰 단위(환자·내원·병변·검체 등), 열 = 변수인
모든 의학연구 tabular 데이터셋을 대상으로 한다.

Usage:
    python3 run_eda.py --input <file> --output <html> [--sheet <name>]
                       [--grouping-var <col>] [--id-cols col1,col2]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html as htmllib
import io
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# ---------- Skill bundled assets ----------
SKILL_ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = SKILL_ROOT / "assets" / "fonts"


# ---------- Font fallback (Pretendard preferred, then Korean system fonts) ----------
def setup_font() -> tuple[bool, Optional[str]]:
    """그래프 폰트 등록. (한글 가능 여부, 패밀리명) 반환.

    우선순위:
    1) 스킬 번들에 포함된 Pretendard (assets/fonts/Pretendard-*.ttf)
       — 한영 모두 일관된 가독성을 위해 우선 사용
    2) 시스템에 설치된 한글 폰트 (AppleGothic, NanumGothic 등)
    3) 둘 다 없으면 영문 라벨로 fallback (HAS_KO_FONT=False)
    """
    from matplotlib import font_manager as fm

    # 1) 번들 Pretendard 등록 시도
    if FONT_DIR.exists():
        for ttf in sorted(FONT_DIR.glob("Pretendard-*.ttf")):
            try:
                fm.fontManager.addfont(str(ttf))
            except Exception:
                pass  # 한 weight 실패해도 다른 weight 시도 계속
        available = {f.name for f in fm.fontManager.ttflist}
        if "Pretendard" in available:
            plt.rcParams["font.family"] = "Pretendard"
            plt.rcParams["axes.unicode_minus"] = False
            return True, "Pretendard"

    # 2) 시스템 한글 폰트 fallback
    candidates = [
        "AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "NanumBarunGothic",
        "Malgun Gothic", "Noto Sans CJK KR", "Noto Sans KR",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for cand in candidates:
        if cand in available:
            plt.rcParams["font.family"] = cand
            plt.rcParams["axes.unicode_minus"] = False
            return True, cand

    # 3) 영문 fallback
    plt.rcParams["axes.unicode_minus"] = False
    return False, None


HAS_KO_FONT, FONT_FAMILY = setup_font()


def L(ko: str, en: str) -> str:
    """Localised label: Korean if font available, else English."""
    return ko if HAS_KO_FONT else en


# ---------- ID column detection ----------
ID_PATTERN = re.compile(
    r"(?i)(^|_)(id|name|rrn|registration|patient|chart|mrn|phone|"
    r"address|birth|dob|ssn)($|_)"
)
# Korean identifier keywords — substring match because Korean rarely uses underscores
KOREAN_ID_TOKENS = (
    "환자번호", "환자명", "환자이름", "환자_id", "환자ID",
    "이름", "성명", "주민", "주민번호", "등록번호", "차트번호",
    "연락처", "전화", "주소", "생년월일",
)


def detect_id_cols(df: pd.DataFrame, explicit: Optional[list[str]] = None) -> list[str]:
    if explicit:
        return [c for c in explicit if c in df.columns]
    out = []
    for c in df.columns:
        s = str(c)
        if ID_PATTERN.search(s):
            out.append(c)
            continue
        if any(tok in s for tok in KOREAN_ID_TOKENS):
            out.append(c)
    return out


# ---------- Plot helpers ----------
def fig_to_b64(fig, dpi: int = 110) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_img(b64: str, alt: str = "") -> str:
    return f'<img src="data:image/png;base64,{b64}" alt="{htmllib.escape(alt)}">'


# ---------- Type inference ----------
# Common medical variable names that are *categorical* even when stored as numeric.
# Covers binary (HTN/DM 0/1) and multi-level ordinal/nominal (NYHA 1-4, site codes).
_CATEGORICAL_NAME_PATTERN = re.compile(
    r"(?i)(?:^|_)("
    # binary comorbidities
    r"htn|hypertens|"
    r"dm|diabet|t1dm|t2dm|"
    r"dyslip|hyperlip|"
    r"ckd|esrd|"
    r"chf|hf|heart_failure|"
    r"cad|ihd|"
    r"mi|stemi|nstemi|"
    r"stroke|tia|cva|"
    r"af|afib|"
    r"pad|pvd|"
    r"copd|asthma|"
    r"cancer|malign|"
    r"hcv|hbv|hiv|tb|"
    r"smok|"
    r"male|female|sex|"
    r"alive|dead|death|mortality|"
    r"event|outcome|"
    r"yes|no|yn|"
    r"present|absent|"
    # site / center / institution (multi-level nominal)
    r"site|center|centre|hospital|institution|clinic|"
    # clinical class scales (multi-level ordinal)
    r"nyha|killip|ccs|ecog|kps|asa|"
    r"child|childpugh|child_pugh|"
    r"grade|stage|class|severity|"
    r"type|category|group|arm|treatment|cohort"
    r")(?:_|$)"
)

def _looks_like_integer_codes(s: pd.Series, max_levels: int = 15) -> bool:
    """True if numeric column appears to be integer category codes (e.g., NYHA 1-4)."""
    x = s.dropna()
    if len(x) == 0:
        return False
    if x.nunique() > max_levels:
        return False
    # All values are integers (no fractional part)
    try:
        return bool(np.all(np.floor(x) == x))
    except Exception:
        return False


def classify_columns(
    df: pd.DataFrame,
    id_cols: list[str],
    force_categorical: Optional[set] = None,
    force_numeric: Optional[set] = None,
) -> dict:
    """
    Classify each column as numeric / categorical / datetime / text / allmissing.

    Heuristics (in order):
      0. User forced: --force-categorical / --force-numeric overrides everything
      1. All missing -> allmissing
      2. Object column parseable as datetime (>=70%) -> datetime
      3. Numeric with <= 2 unique values -> categorical (binary, e.g. HTN/DM 0/1)
      4. Numeric with <= 10 unique integer values -> categorical (ordinal/nominal codes,
         e.g. NYHA 1-4, Killip 1-4, site 1-12, mi_type 1/2 etc.)
      5. Numeric variable name matches common medical binary pattern -> categorical
         (covers cases where the column has only 0s or only 1s in the sample)
      6. Otherwise numeric -> numeric (continuous)
      7. Datetime dtype -> datetime
      8. Object column: low cardinality -> categorical, else -> text
    """
    force_categorical = force_categorical or set()
    force_numeric = force_numeric or set()

    numeric, categorical, datetime_cols, text, allmissing = [], [], [], [], []
    for col in df.columns:
        if col in id_cols:
            continue
        s = df[col]
        if s.isna().all():
            allmissing.append(col)
            continue

        # User override
        if col in force_categorical:
            categorical.append(col)
            continue
        if col in force_numeric:
            numeric.append(col)
            continue

        # Try datetime (object cols)
        if s.dtype == "object":
            try_parsed = pd.to_datetime(s, errors="coerce")
            if try_parsed.notna().mean() >= 0.7:
                datetime_cols.append(col)
                df[col] = try_parsed
                continue

        if pd.api.types.is_numeric_dtype(s):
            n_unique = s.dropna().nunique()
            # (3) binary numeric -> categorical
            if n_unique <= 2:
                categorical.append(col)
                continue
            # (4) low-cardinality integer codes -> categorical
            if _looks_like_integer_codes(s, max_levels=10):
                categorical.append(col)
                continue
            # (5) name pattern match (covers single-value-in-sample edge cases)
            if _CATEGORICAL_NAME_PATTERN.search(col):
                categorical.append(col)
                continue
            numeric.append(col)
        elif pd.api.types.is_datetime64_any_dtype(s):
            datetime_cols.append(col)
        else:
            # Treat low-cardinality object as categorical, otherwise text
            n_unique = s.nunique(dropna=True)
            if n_unique <= max(20, int(0.05 * len(s))):
                categorical.append(col)
            else:
                text.append(col)
    return {
        "numeric": numeric,
        "categorical": categorical,
        "datetime": datetime_cols,
        "text": text,
        "allmissing": allmissing,
    }


# ---------- Summary stats ----------
def numeric_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c]
        n_missing = s.isna().sum()
        valid = s.dropna()
        if len(valid) == 0:
            rows.append({"변수": c, "n": 0, "결측(%)": "100.0%",
                         "mean±SD": "—", "median [IQR]": "—",
                         "min": "—", "max": "—"})
            continue
        q1, q3 = np.percentile(valid, [25, 75])
        rows.append({
            "변수": c,
            "n": int(len(valid)),
            "결측(%)": f"{100*n_missing/len(s):.1f}%",
            "mean±SD": f"{valid.mean():.3g} ± {valid.std():.3g}",
            "median [IQR]": f"{np.median(valid):.3g} [{q1:.3g}, {q3:.3g}]",
            "min": f"{valid.min():.3g}",
            "max": f"{valid.max():.3g}",
        })
    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c]
        n_missing = s.isna().sum()
        valid = s.dropna()
        vc = valid.value_counts()
        top3 = ", ".join([f"{k}={v}" for k, v in vc.head(3).items()])
        rows.append({
            "변수": c,
            "n": int(len(valid)),
            "결측(%)": f"{100*n_missing/len(s):.1f}%",
            "unique": int(vc.shape[0]),
            "top 3": top3 if top3 else "—",
        })
    return pd.DataFrame(rows)


# ---------- Missingness plots ----------
def missingness_bar(df: pd.DataFrame, exclude: list[str]) -> str:
    use_cols = [c for c in df.columns if c not in exclude]
    miss = (df[use_cols].isna().mean() * 100).sort_values(ascending=True)
    if miss.empty:
        return ""
    fig, ax = plt.subplots(figsize=(8, max(3, 0.28 * len(miss))))
    colors = ["#d62728" if v >= 30 else "#1f77b4" for v in miss.values]
    ax.barh(miss.index, miss.values, color=colors)
    ax.set_xlabel(L("결측률 (%)", "Missing rate (%)"))
    ax.set_title(L("변수별 결측률", "Missing rate by variable"))
    ax.axvline(30, color="grey", linestyle="--", linewidth=0.8)
    return fig_to_b64(fig)


def missingness_heatmap(df: pd.DataFrame, exclude: list[str], max_rows: int = 50) -> str:
    use_cols = [c for c in df.columns if c not in exclude]
    if not use_cols:
        return ""
    if len(df) > max_rows:
        sample = df[use_cols].sample(max_rows, random_state=42)
    else:
        sample = df[use_cols]
    fig, ax = plt.subplots(figsize=(min(14, max(6, 0.35 * len(use_cols))), 4))
    ax.imshow(sample.isna().values, aspect="auto", cmap="gray_r", interpolation="nearest")
    ax.set_xticks(range(len(use_cols)))
    ax.set_xticklabels(use_cols, rotation=90, fontsize=8)
    ax.set_yticks([])
    ax.set_title(L(f"결측 패턴 (sample {len(sample)} rows)",
                   f"Missingness pattern (sample {len(sample)} rows)"))
    return fig_to_b64(fig)


# ---------- Distribution plots (inline SVG, interactive via hover) ----------
def _fmt_axis(v: float) -> str:
    """축 라벨용 짧은 숫자 포맷."""
    abs_v = abs(v)
    if abs_v >= 10000:
        return f"{v/1000:.1f}K"
    if abs_v >= 100:
        return f"{v:.0f}"
    if abs_v >= 1:
        return f"{v:.1f}"
    return f"{v:.2g}"


def numeric_histogram(s: pd.Series, name: str) -> str:
    """수치형 변수의 인터랙티브 SVG 히스토그램.

    각 bar에 data-low/data-high/data-count를 박아두어 JS가 hover 툴팁을 띄운다.
    Vector 출력이므로 인쇄·확대에 강하고 다크모드 색상도 CSS 변수로 추적된다.
    """
    valid = s.dropna()
    if len(valid) == 0:
        return ('<svg class="chart" viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg">'
                '<text x="160" y="90" text-anchor="middle" class="axis-label">no data</text></svg>')
    n_bins = min(40, max(8, int(np.sqrt(len(valid)))))
    counts, edges = np.histogram(valid, bins=n_bins)
    width, height = 360, 210
    pad_l, pad_r, pad_t, pad_b = 38, 10, 26, 36
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_count = int(counts.max()) if counts.max() > 0 else 1
    bar_w = plot_w / len(counts)

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" '
             f'xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet" '
             f'role="img" aria-label="{htmllib.escape(name)} 분포">']

    # Y grid + ticks
    y_levels = 4
    for i in range(y_levels + 1):
        v = max_count * i / y_levels
        ty = pad_t + plot_h - (v / max_count) * plot_h if max_count > 0 else pad_t + plot_h
        parts.append(f'<line class="chart-grid" x1="{pad_l}" y1="{ty:.1f}" '
                     f'x2="{width - pad_r}" y2="{ty:.1f}"/>')
        parts.append(f'<text class="chart-axis" x="{pad_l - 6}" y="{ty + 3.5:.1f}" '
                     f'text-anchor="end">{int(round(v))}</text>')

    # Bars
    for i, c in enumerate(counts):
        bar_h = (c / max_count) * plot_h if max_count > 0 else 0
        x = pad_l + i * bar_w
        y = pad_t + plot_h - bar_h
        low, high = float(edges[i]), float(edges[i+1])
        parts.append(
            f'<rect class="chart-bar chart-bar-num" '
            f'x="{x:.1f}" y="{y:.1f}" width="{max(bar_w-1, 0.5):.1f}" height="{bar_h:.1f}" '
            f'data-low="{low:.4g}" data-high="{high:.4g}" data-count="{int(c)}" data-var="{htmllib.escape(name)}">'
            f'<title>{htmllib.escape(name)}: [{low:.3g}, {high:.3g}] · n={int(c)}</title>'
            f'</rect>'
        )

    # X ticks (5 evenly)
    n_xticks = 5
    for i in range(n_xticks):
        v = edges[0] + (edges[-1] - edges[0]) * i / (n_xticks - 1)
        tx = pad_l + plot_w * i / (n_xticks - 1)
        parts.append(f'<text class="chart-axis" x="{tx:.1f}" y="{height - pad_b + 14}" '
                     f'text-anchor="middle">{_fmt_axis(v)}</text>')

    # Axis lines
    parts.append(f'<line class="chart-axis-line" x1="{pad_l}" y1="{height - pad_b}" '
                 f'x2="{width - pad_r}" y2="{height - pad_b}"/>')
    parts.append(f'<line class="chart-axis-line" x1="{pad_l}" y1="{pad_t}" '
                 f'x2="{pad_l}" y2="{height - pad_b}"/>')

    # Footer summary annotation: n, median, IQR — gives quick reference
    median = float(np.median(valid))
    q1, q3 = float(np.percentile(valid, 25)), float(np.percentile(valid, 75))
    summary = f'n={len(valid):,} · median={_fmt_axis(median)} · IQR={_fmt_axis(q1)}–{_fmt_axis(q3)}'
    parts.append(f'<text class="chart-summary" x="{width - pad_r}" y="16" '
                 f'text-anchor="end">{htmllib.escape(summary)}</text>')

    parts.append('</svg>')
    return "".join(parts)


def categorical_bar(s: pd.Series, name: str, max_levels: int = 20) -> str:
    """범주형 변수의 인터랙티브 SVG 가로 막대그래프.

    Top max_levels를 보여주고 그 이하는 '기타'로 묶음.
    """
    vc = s.dropna().value_counts()
    if len(vc) == 0:
        return ('<svg class="chart" viewBox="0 0 320 180" xmlns="http://www.w3.org/2000/svg">'
                '<text x="160" y="90" text-anchor="middle" class="chart-axis">no data</text></svg>')
    if len(vc) > max_levels:
        top = vc.head(max_levels)
        other = int(vc.iloc[max_levels:].sum())
        vc = pd.concat([top, pd.Series({L("기타", "Other"): other})])
    labels = [str(x) for x in vc.index]
    counts = vc.values.tolist()
    n_total = int(sum(counts))

    # Adapt height to number of levels
    n_lev = len(labels)
    row_h = 22
    height = max(140, 60 + n_lev * row_h)
    width = 360
    pad_l, pad_r, pad_t, pad_b = 110, 50, 26, 18
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_count = max(counts) if counts else 1

    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" '
             f'xmlns="http://www.w3.org/2000/svg" preserveAspectRatio="xMidYMid meet" '
             f'role="img" aria-label="{htmllib.escape(name)} 빈도">']

    actual_row_h = plot_h / n_lev
    bar_h = max(actual_row_h * 0.65, 4)

    for i, (lab, c) in enumerate(zip(labels, counts)):
        y = pad_t + i * actual_row_h + (actual_row_h - bar_h) / 2
        w = (c / max_count) * plot_w if max_count > 0 else 0
        pct = (c / n_total * 100) if n_total > 0 else 0
        lab_short = lab if len(lab) <= 14 else (lab[:13] + "…")
        # Label
        parts.append(f'<text class="chart-axis chart-cat-label" x="{pad_l - 6}" '
                     f'y="{y + bar_h/2 + 3.5:.1f}" text-anchor="end">'
                     f'{htmllib.escape(lab_short)}</text>')
        # Bar
        parts.append(
            f'<rect class="chart-bar chart-bar-cat" '
            f'x="{pad_l}" y="{y:.1f}" width="{w:.1f}" height="{bar_h:.1f}" '
            f'data-label="{htmllib.escape(lab)}" data-count="{c}" data-pct="{pct:.1f}" data-var="{htmllib.escape(name)}">'
            f'<title>{htmllib.escape(name)}={htmllib.escape(lab)} · n={c} ({pct:.1f}%)</title>'
            f'</rect>'
        )
        # Value at bar end
        parts.append(f'<text class="chart-value" x="{pad_l + w + 4:.1f}" '
                     f'y="{y + bar_h/2 + 3.5:.1f}" text-anchor="start">{c:,}</text>')

    # Footer summary
    summary = f'n={n_total:,} · levels={len(vc)}'
    parts.append(f'<text class="chart-summary" x="{width - pad_r}" y="16" '
                 f'text-anchor="end">{htmllib.escape(summary)}</text>')

    parts.append('</svg>')
    return "".join(parts)


# ---------- Outlier detection ----------
def detect_outliers(df: pd.DataFrame, numeric_cols: list[str], datetime_cols: list[str]) -> pd.DataFrame:
    rows = []
    today = pd.Timestamp.today()
    # Variables where 0 or negative is clinically implausible
    name_lower_no_zero = re.compile(r"(?i)(weight|height|bmi|sbp|dbp|hr|heart_rate|"
                                    r"hemoglobin|hgb|creatinine|cr|glucose|chol|ldl|hdl|tg)")
    name_lower_age = re.compile(r"(?i)\bage\b")
    for c in numeric_cols:
        s = df[c].dropna()
        if len(s) == 0:
            continue
        # Skip binary indicators — 0/1 will always trigger IQR rule but it's a false positive
        n_unique = s.nunique()
        if n_unique <= 2:
            continue
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        low, high = q1 - 3 * iqr, q3 + 3 * iqr
        iqr_out = ((df[c] < low) | (df[c] > high)).sum()
        notes = []
        if iqr_out > 0:
            notes.append(L(f"IQR×3 바깥 {iqr_out}건 (예: {df[c][(df[c]<low)|(df[c]>high)].iloc[0]:.3g})",
                           f"{iqr_out} outside IQR×3"))
        if name_lower_no_zero.search(c):
            zn = ((df[c] <= 0)).sum()
            if zn > 0:
                notes.append(L(f"0 또는 음수 {zn}건 (임상적으로 불가)",
                               f"{zn} non-positive (implausible)"))
        if name_lower_age.search(c):
            ext = ((df[c] > 120) | (df[c] < 0)).sum()
            if ext > 0:
                notes.append(L(f"age 범위 초과 {ext}건", f"{ext} age out of range"))
        if notes:
            rows.append({"변수": c, "유형": "numeric", "이상치 후보": "; ".join(notes)})
    for c in datetime_cols:
        s = pd.to_datetime(df[c], errors="coerce")
        future = (s > today).sum()
        very_old = (s < pd.Timestamp("1900-01-01")).sum()
        notes = []
        if future > 0:
            notes.append(L(f"미래 날짜 {future}건", f"{future} future dates"))
        if very_old > 0:
            notes.append(L(f"1900년 이전 {very_old}건", f"{very_old} pre-1900 dates"))
        if notes:
            rows.append({"변수": c, "유형": "datetime", "이상치 후보": "; ".join(notes)})
    return pd.DataFrame(rows)


# ---------- Table 1 ----------
def table_one(df: pd.DataFrame, group: str, numeric_cols: list[str],
              categorical_cols: list[str]) -> pd.DataFrame:
    if group not in df.columns:
        return pd.DataFrame()
    groups = df[group].dropna().unique()
    if len(groups) < 2:
        return pd.DataFrame()
    rows = []
    # Header row: group sizes
    n_row = {"변수": L("n (그룹별)", "n (per group)")}
    for g in groups:
        n_row[str(g)] = int((df[group] == g).sum())
    n_row["p-value"] = "—"
    n_row["test"] = "—"
    rows.append(n_row)
    # Numeric
    for c in numeric_cols:
        if c == group:
            continue
        cells = {"변수": c}
        arrays = []
        for g in groups:
            vals = df.loc[df[group] == g, c].dropna().values
            arrays.append(vals)
            if len(vals) == 0:
                cells[str(g)] = "—"
            else:
                cells[str(g)] = f"{np.mean(vals):.3g} ± {np.std(vals, ddof=1):.3g}"
        if all(len(a) >= 2 for a in arrays):
            try:
                if len(arrays) == 2:
                    # Use t-test for numeric
                    t, p = stats.ttest_ind(arrays[0], arrays[1], equal_var=False)
                    cells["p-value"] = f"{p:.3g}"
                    cells["test"] = "Welch t"
                else:
                    f, p = stats.f_oneway(*arrays)
                    cells["p-value"] = f"{p:.3g}"
                    cells["test"] = "ANOVA"
            except Exception:
                cells["p-value"] = "—"
                cells["test"] = "—"
        else:
            cells["p-value"] = "—"
            cells["test"] = "—"
        rows.append(cells)
    # Categorical
    for c in categorical_cols:
        if c == group:
            continue
        cross = pd.crosstab(df[c], df[group])
        if cross.empty:
            continue
        # Add a header row for the variable
        header = {"변수": c}
        for g in groups:
            header[str(g)] = ""
        try:
            chi2, p, dof, exp = stats.chi2_contingency(cross.values)
            header["p-value"] = f"{p:.3g}"
            header["test"] = "chi-sq"
        except Exception:
            header["p-value"] = "—"
            header["test"] = "—"
        rows.append(header)
        for level in cross.index:
            row = {"변수": f"  {level}"}
            for g in groups:
                cnt = int(cross.loc[level, g]) if g in cross.columns else 0
                total = int((df[group] == g).sum())
                pct = (100 * cnt / total) if total > 0 else 0
                row[str(g)] = f"{cnt} ({pct:.1f}%)"
            row["p-value"] = ""
            row["test"] = ""
            rows.append(row)
    return pd.DataFrame(rows)


# ---------- Correlation + VIF ----------
def correlation_heatmap(df: pd.DataFrame, numeric_cols: list[str]) -> Optional[str]:
    if len(numeric_cols) < 2:
        return None
    sub = df[numeric_cols].dropna(how="all", axis=1)
    if sub.shape[1] < 2:
        return None
    corr = sub.corr(method="spearman")
    fig, ax = plt.subplots(figsize=(max(5, 0.5 * len(corr)),
                                    max(4, 0.5 * len(corr))))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr.columns)))
    ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}",
                    ha="center", va="center", fontsize=6,
                    color="white" if abs(corr.values[i, j]) > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title(L("Spearman 상관관계", "Spearman correlation"))
    return fig_to_b64(fig)


def vif_table(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    sub = df[numeric_cols].dropna()
    if sub.shape[1] < 2 or sub.shape[0] < sub.shape[1] + 5:
        return pd.DataFrame()
    rows = []
    for i, c in enumerate(sub.columns):
        y = sub[c].values
        X = sub.drop(columns=c).values
        # Add intercept
        X_ = np.column_stack([np.ones(len(X)), X])
        try:
            beta, *_ = np.linalg.lstsq(X_, y, rcond=None)
            y_hat = X_ @ beta
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            vif = 1 / (1 - r2) if r2 < 0.9999 else float("inf")
            rows.append({"변수": c, "VIF": f"{vif:.2f}",
                         "경고": "⚠" if vif >= 10 else ""})
        except Exception:
            rows.append({"변수": c, "VIF": "—", "경고": ""})
    return pd.DataFrame(rows)


# ---------- HTML assembly ----------
def build_font_face_css() -> str:
    """assets/fonts/의 Pretendard Regular/Bold를 @font-face base64로 임베딩.

    Regular(400)과 Bold(700) 2개 weight만 임베딩하여 HTML 용량을 ~6.5MB 추가로 제한.
    폰트 파일이 없으면 빈 문자열 반환 (브라우저는 다음 fallback 폰트 사용).
    """
    if not FONT_DIR.exists():
        return ""
    weights = {"Regular": 400, "Bold": 700}
    rules = []
    for name, weight in weights.items():
        path = FONT_DIR / f"Pretendard-{name}.ttf"
        if not path.exists():
            continue
        try:
            b64 = base64.b64encode(path.read_bytes()).decode("ascii")
        except Exception:
            continue
        rules.append(
            f"@font-face {{ font-family: 'Pretendard'; font-style: normal; "
            f"font-weight: {weight}; font-display: swap; "
            f"src: url(data:font/ttf;base64,{b64}) format('truetype'); }}"
        )
    if not rules:
        return ""
    return "<style>" + "\n".join(rules) + "</style>"


CSS = """
<style>
:root {
  --ink-950: #020617; --ink-900: #0f172a; --ink-800: #1e293b;
  --ink-700: #334155; --ink-600: #475569; --ink-500: #64748b;
  --ink-400: #94a3b8; --ink-300: #cbd5e1; --ink-200: #e2e8f0;
  --ink-100: #f1f5f9; --ink-50:  #f8fafc;
  --bg: #f6f7f9;
  --surface: #ffffff;
  --accent: #1e40af; --accent-soft: #eff6ff;
  --success: #047857; --success-soft: #ecfdf5;
  --warning: #b45309; --warning-soft: #fffbeb;
  --danger: #b91c1c; --danger-soft: #fef2f2;
  --chart-bar: #1e40af;
  --chart-bar-hover: #1e3a8a;
  --chart-grid: #f1f5f9;
  --chart-axis-text: #64748b;
  --chart-axis-line: #cbd5e1;
  --max-w: 1400px;
  --radius: 10px; --radius-sm: 6px;
  --shadow-sm: 0 1px 2px rgba(15, 23, 42, 0.04);
}

/* ===== Dark mode ===== */
[data-theme="dark"] {
  --ink-950: #f8fafc; --ink-900: #f1f5f9; --ink-800: #e2e8f0;
  --ink-700: #cbd5e1; --ink-600: #94a3b8; --ink-500: #94a3b8;
  --ink-400: #64748b; --ink-300: #475569; --ink-200: #334155;
  --ink-100: #1e293b; --ink-50:  #0f172a;
  --bg: #020617;
  --surface: #0f172a;
  --accent: #60a5fa; --accent-soft: rgba(96, 165, 250, 0.12);
  --success: #34d399; --success-soft: rgba(52, 211, 153, 0.12);
  --warning: #fbbf24; --warning-soft: rgba(251, 191, 36, 0.12);
  --danger: #f87171; --danger-soft: rgba(248, 113, 113, 0.12);
  --chart-bar: #60a5fa;
  --chart-bar-hover: #93c5fd;
  --chart-grid: #1e293b;
  --chart-axis-text: #94a3b8;
  --chart-axis-line: #334155;
  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.4);
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: "Pretendard", -apple-system, BlinkMacSystemFont, "Segoe UI",
               "Apple SD Gothic Neo", "Malgun Gothic", sans-serif;
  font-weight: 400; color: var(--ink-800); background: var(--bg);
  line-height: 1.6; font-size: 14px;
  -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale;
  transition: background-color 0.2s, color 0.2s;
}

/* ===== Header ===== */
.app-header { background: var(--surface); border-bottom: 1px solid var(--ink-200); }
.header-inner {
  max-width: var(--max-w); margin: 0 auto; padding: 28px 32px;
  display: flex; justify-content: space-between; align-items: flex-start;
  gap: 32px; flex-wrap: wrap;
}
.brand-eyebrow {
  display: block; font-size: 11px; font-weight: 700; letter-spacing: 0.12em;
  color: var(--ink-500); text-transform: uppercase; margin-bottom: 6px;
}
.brand-title {
  font-size: 28px; font-weight: 700; color: var(--ink-900);
  margin: 0; letter-spacing: -0.02em;
}
.header-meta { display: flex; flex-direction: column; gap: 6px; font-size: 13px; }
.meta-row { display: flex; gap: 12px; align-items: center; }
.meta-key {
  color: var(--ink-500); min-width: 80px; font-size: 11px;
  text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700;
}
.meta-val { color: var(--ink-800); }
.header-controls {
  display: flex; gap: 8px; margin-top: 4px; justify-content: flex-end;
}
.theme-toggle, .print-btn {
  background: transparent; color: var(--ink-700);
  border: 1px solid var(--ink-200); border-radius: var(--radius-sm);
  padding: 6px 12px; font-family: inherit; font-size: 12px; font-weight: 700;
  cursor: pointer; transition: background 0.15s, color 0.15s, border-color 0.15s;
  letter-spacing: 0.04em;
}
.theme-toggle:hover, .print-btn:hover {
  background: var(--ink-50); color: var(--ink-900); border-color: var(--ink-300);
}

.badge {
  display: inline-block; font-size: 12px; font-weight: 700;
  padding: 3px 10px; border-radius: 999px;
  background: var(--ink-100); color: var(--ink-700);
  border: 1px solid var(--ink-200);
}
.badge-rct { background: var(--accent-soft); color: var(--accent); border-color: var(--accent); }
.badge-observational { background: var(--success-soft); color: var(--success); border-color: var(--success); }

/* ===== Banners ===== */
.banners { max-width: var(--max-w); margin: 16px auto 0; padding: 0 32px; }

/* ===== Callouts ===== */
.callout {
  border-radius: var(--radius-sm); padding: 12px 16px;
  font-size: 13px; margin: 10px 0; line-height: 1.6;
}
.callout.info { background: var(--accent-soft); color: var(--ink-800); border-left: 3px solid var(--accent); }
.callout.guide { background: var(--ink-50); color: var(--ink-700); border-left: 3px solid var(--ink-400); margin-top: 14px; }
.callout.warn { background: var(--warning-soft); color: var(--ink-800); border-left: 3px solid var(--warning); margin-top: 14px; }
.callout-title { display: block; font-weight: 700; color: var(--ink-900); margin-bottom: 4px; font-size: 13px; }
.ref { margin-top: 8px; font-size: 12px; color: var(--ink-600); }

/* ===== KPI strip ===== */
.kpi-strip {
  max-width: var(--max-w); margin: 24px auto 0; padding: 0 32px;
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px;
}
.kpi-card {
  background: var(--surface); border: 1px solid var(--ink-200);
  border-radius: var(--radius); padding: 20px 22px;
  box-shadow: var(--shadow-sm); position: relative; overflow: hidden;
  display: block; text-decoration: none; color: inherit;
  transition: transform 0.15s, border-color 0.15s, box-shadow 0.15s;
}
a.kpi-card { cursor: pointer; }
a.kpi-card:hover {
  transform: translateY(-1px);
  border-color: var(--ink-300);
  box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
}
a.kpi-card:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 2px;
}
.kpi-card::before {
  content: ''; position: absolute; left: 0; top: 0; bottom: 0;
  width: 3px; background: var(--ink-300);
}
.kpi-good::before { background: var(--success); }
.kpi-warning::before { background: var(--warning); }
.kpi-danger::before { background: var(--danger); }
.kpi-value {
  font-size: 32px; font-weight: 700; color: var(--ink-900);
  font-variant-numeric: tabular-nums; letter-spacing: -0.02em; line-height: 1.1;
}
.kpi-label {
  font-size: 11px; font-weight: 700; color: var(--ink-600);
  text-transform: uppercase; letter-spacing: 0.08em; margin-top: 10px;
}
.kpi-sublabel { font-size: 12px; color: var(--ink-500); margin-top: 4px; line-height: 1.4; }

/* ===== Dashboard layout ===== */
.dashboard {
  max-width: var(--max-w); margin: 32px auto 0; padding: 0 32px;
  display: grid; grid-template-columns: 220px 1fr; gap: 32px;
}
.sidebar { position: sticky; top: 24px; align-self: start; height: fit-content; }
.sidebar-nav {
  display: flex; flex-direction: column; gap: 2px;
  background: var(--surface); border: 1px solid var(--ink-200);
  border-radius: var(--radius); padding: 12px; box-shadow: var(--shadow-sm);
}
.nav-item {
  display: flex; align-items: center; gap: 12px;
  padding: 10px 12px; border-radius: var(--radius-sm);
  text-decoration: none; color: var(--ink-600); font-size: 13px;
  transition: background 0.15s, color 0.15s;
}
.nav-item:hover { background: var(--ink-50); color: var(--ink-900); }
.nav-item.active { background: var(--accent-soft); color: var(--accent); }
.nav-item.active .nav-num { color: var(--accent); }
.nav-num {
  font-weight: 700; font-size: 11px; color: var(--ink-400);
  font-variant-numeric: tabular-nums; letter-spacing: 0.04em;
}
.nav-item.active .nav-name { font-weight: 700; }

/* ===== Panels ===== */
.main-content { display: flex; flex-direction: column; gap: 24px; }
.panel {
  background: var(--surface); border: 1px solid var(--ink-200);
  border-radius: var(--radius); padding: 28px 32px;
  box-shadow: var(--shadow-sm); scroll-margin-top: 16px;
}
.panel-header { margin-bottom: 20px; padding-bottom: 16px; border-bottom: 1px solid var(--ink-100); }
.eyebrow {
  display: block; font-size: 11px; font-weight: 700; color: var(--ink-500);
  letter-spacing: 0.12em; text-transform: uppercase;
}
.panel-title {
  font-size: 20px; font-weight: 700; color: var(--ink-900);
  margin: 4px 0 0; letter-spacing: -0.01em;
}
.panel-subtitle { font-size: 13px; color: var(--ink-600); margin: 8px 0 0; }
.subsection {
  font-size: 12px; font-weight: 700; color: var(--ink-700);
  margin: 20px 0 8px; letter-spacing: 0.08em; text-transform: uppercase;
}

/* ===== Tables ===== */
table { width: 100%; border-collapse: collapse; font-size: 13px; margin: 4px 0; }
th, td { padding: 8px 12px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--ink-100); }
th {
  font-weight: 700; font-size: 11px; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--ink-600);
  background: var(--ink-50); border-bottom: 2px solid var(--ink-200);
}
tr:hover td { background: var(--ink-50); }
td { color: var(--ink-800); font-variant-numeric: tabular-nums; }

/* ===== Distribution grid + interactive charts ===== */
.dist-grid {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr));
  gap: 16px; margin: 8px 0;
}
.dist-figure {
  margin: 0; padding: 16px; background: var(--ink-50);
  border-radius: var(--radius-sm); border: 1px solid var(--ink-200);
}
.dist-figure figcaption {
  font-size: 11px; font-weight: 700; color: var(--ink-700);
  text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 8px;
}
.chart-wrap { width: 100%; }
.chart { width: 100%; height: auto; display: block; }
.chart-bar { fill: var(--chart-bar); transition: fill 0.1s; cursor: crosshair; }
.chart-bar:hover { fill: var(--chart-bar-hover); }
.chart-grid { stroke: var(--chart-grid); stroke-width: 1; }
.chart-axis-line { stroke: var(--chart-axis-line); stroke-width: 1; }
.chart-axis {
  font-family: "Pretendard", sans-serif; font-size: 10px;
  fill: var(--chart-axis-text); font-variant-numeric: tabular-nums;
}
.chart-cat-label { font-size: 11px; }
.chart-value { font-size: 10px; fill: var(--ink-600); font-variant-numeric: tabular-nums; }
.chart-summary {
  font-family: "Pretendard", sans-serif; font-size: 10px;
  fill: var(--ink-500); font-variant-numeric: tabular-nums;
}

/* Custom tooltip */
.chart-tooltip {
  position: fixed; z-index: 1000; pointer-events: none;
  background: var(--ink-900); color: var(--ink-50);
  padding: 6px 10px; border-radius: 4px;
  font-size: 12px; font-weight: 700; letter-spacing: 0.02em;
  font-variant-numeric: tabular-nums;
  box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
  display: none; max-width: 280px;
}
[data-theme="dark"] .chart-tooltip {
  background: var(--ink-50); color: var(--ink-900);
}

img { max-width: 100%; height: auto; display: block; }

/* ===== Misc ===== */
.empty-msg { color: var(--ink-500); font-size: 13px; font-style: italic; padding: 16px 0; }
code {
  background: var(--ink-100); color: var(--ink-800);
  padding: 1px 6px; border-radius: 4px; font-size: 12px;
  font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
}

/* ===== Footer ===== */
.app-footer { max-width: var(--max-w); margin: 48px auto 32px; padding: 0 32px; }
.footer-inner {
  background: var(--ink-900); color: var(--ink-300);
  border-radius: var(--radius); padding: 28px 32px;
  display: grid; grid-template-columns: 1fr auto; gap: 32px;
}
[data-theme="dark"] .footer-inner {
  background: var(--ink-100); color: var(--ink-700);
  border: 1px solid var(--ink-200);
}
.footer-inner .eyebrow { color: var(--ink-400); margin-bottom: 8px; }
[data-theme="dark"] .footer-inner .eyebrow { color: var(--ink-600); }
.footer-list { margin: 0; padding-left: 20px; font-size: 13px; line-height: 1.7; }
.footer-list li { margin-bottom: 4px; }
.footer-list strong { color: white; font-weight: 700; }
[data-theme="dark"] .footer-list strong { color: var(--ink-900); }
.footer-credit { text-align: right; }
.footer-credit p { margin: 0; font-size: 12px; color: var(--ink-400); line-height: 1.7; }
.footer-credit .hash {
  display: inline-block; margin-top: 6px;
  font-family: ui-monospace, "SF Mono", Menlo, Consolas, monospace;
  font-size: 11px; padding: 2px 8px; border-radius: 4px;
  background: rgba(255, 255, 255, 0.08); color: var(--ink-200);
}
[data-theme="dark"] .footer-credit .hash {
  background: rgba(0, 0, 0, 0.06); color: var(--ink-700);
}

/* ===== Responsive ===== */
@media (max-width: 900px) {
  .dashboard { grid-template-columns: 1fr; }
  .sidebar { position: static; }
  .header-inner { flex-direction: column; }
  .footer-inner { grid-template-columns: 1fr; }
  .footer-credit { text-align: left; }
  .panel { padding: 20px; }
  .header-inner, .banners, .kpi-strip, .dashboard, .app-footer {
    padding-left: 16px; padding-right: 16px;
  }
}

/* ===== Print / PDF ===== */
@media print {
  /* Force light theme for print, ignore dark mode */
  :root, [data-theme="dark"] {
    --ink-950: #020617; --ink-900: #0f172a; --ink-800: #1e293b;
    --ink-700: #334155; --ink-600: #475569; --ink-500: #64748b;
    --ink-400: #94a3b8; --ink-300: #cbd5e1; --ink-200: #e2e8f0;
    --ink-100: #f1f5f9; --ink-50:  #f8fafc;
    --bg: #ffffff; --surface: #ffffff;
    --accent: #1e40af; --accent-soft: #eff6ff;
    --chart-bar: #1e40af; --chart-grid: #e2e8f0;
    --chart-axis-text: #475569; --chart-axis-line: #94a3b8;
    --shadow-sm: none;
  }
  body { background: white; font-size: 11px; }
  .sidebar, .header-controls, .chart-tooltip { display: none !important; }
  .dashboard { grid-template-columns: 1fr; padding: 0; max-width: 100%; }
  .header-inner, .banners, .kpi-strip, .app-footer { padding: 0; max-width: 100%; margin: 0 0 12px 0; }
  .panel {
    box-shadow: none; border: 1px solid var(--ink-300);
    page-break-inside: avoid; break-inside: avoid;
    padding: 16px 20px; margin-bottom: 16px;
  }
  .kpi-card { box-shadow: none; page-break-inside: avoid; }
  .kpi-card:hover, a.kpi-card:hover { transform: none; box-shadow: none; }
  a.kpi-card { pointer-events: none; }
  .panel-header { page-break-after: avoid; }
  .dist-figure { page-break-inside: avoid; }
  .footer-inner {
    background: white; color: var(--ink-800);
    border: 1px solid var(--ink-300);
  }
  .footer-inner .eyebrow, .footer-list strong, .footer-credit p { color: var(--ink-800); }
  a[href^="#"]::after { content: ""; }  /* don't append URL for anchor links */
  @page { margin: 14mm; }
}
</style>
"""


# ---------- Format helpers ----------
def _fmt_n(n: int) -> str:
    """관찰 수를 짧게 표시: 1234 -> '1.2K', 12345 -> '12.3K', 1234567 -> '1.2M'"""
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 10_000:
        return f"{n/1_000:.1f}K"
    return f"{n:,}"


def df_to_html(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p class='empty-msg'>(해당 사항 없음)</p>"
    return df.to_html(index=False, escape=True, border=0)


# ---------- Components ----------
def _kpi_card(label: str, value: str, sublabel: str, state: str,
              target: str = "") -> str:
    """state: neutral | good | warning | danger
    target: 클릭 시 이동할 section id (없으면 div, 있으면 a)."""
    sub = f'<div class="kpi-sublabel">{htmllib.escape(sublabel)}</div>' if sublabel else ''
    inner = (f'<div class="kpi-value">{htmllib.escape(value)}</div>'
             f'<div class="kpi-label">{htmllib.escape(label)}</div>'
             f'{sub}')
    if target:
        return (f'<a href="#{target}" class="kpi-card kpi-{state}" '
                f'aria-label="{htmllib.escape(label)}: {htmllib.escape(value)}">'
                f'{inner}</a>')
    return f'<div class="kpi-card kpi-{state}">{inner}</div>'


def build_kpi_strip(ctx: dict) -> str:
    k = ctx["kpis"]
    cards = []

    # Each KPI links to the most relevant section
    # 1) Observations -> Overview
    cards.append(_kpi_card("관찰 단위 (n)", _fmt_n(k["n_rows"]),
                           f'{k["n_rows"]:,} rows', "neutral", target="overview"))

    # 2) Variables -> Overview/Summary
    type_sub = f'수치 {k["n_numeric"]} · 범주 {k["n_categorical"]} · 날짜 {k["n_datetime"]}'
    cards.append(_kpi_card("변수 수", str(k["n_cols"]), type_sub, "neutral",
                           target="summary"))

    # 3) Overall missing -> Missing patterns
    pct = k["overall_missing_pct"]
    miss_state = "danger" if pct >= 30 else ("warning" if pct >= 10 else "good")
    cards.append(_kpi_card("전체 결측률", f'{pct:.1f}%',
                           f'{k["total_missing"]:,} / {k["total_cells"]:,} cells',
                           miss_state, target="missing"))

    # 4) High-missing vars -> Missing patterns
    hm_state = "warning" if k["n_high_missing"] > 0 else "good"
    hm_sub = "분석 전 imputation/제외 결정 필요" if k["n_high_missing"] > 0 else "변수 없음"
    cards.append(_kpi_card("고결측 변수 (≥30%)", str(k["n_high_missing"]),
                           hm_sub, hm_state, target="missing"))

    # 5) Outlier-flagged -> Outliers section
    out_state = "warning" if k["n_outlier_vars"] > 0 else "good"
    out_sub = "자동 규칙 기반 (FP 가능)" if k["n_outlier_vars"] > 0 else "변수 없음"
    cards.append(_kpi_card("이상치 후보 변수", str(k["n_outlier_vars"]),
                           out_sub, out_state, target="outliers"))

    # 6) VIF ≥ 10 -> Correlation section
    vif_state = "danger" if k["n_vif_high"] > 0 else "good"
    vif_sub = "회귀모형 변수 검토 필요" if k["n_vif_high"] > 0 else "다중공선성 통과"
    cards.append(_kpi_card("VIF ≥ 10 변수", str(k["n_vif_high"]),
                           vif_sub, vif_state, target="correlation"))

    return '<section class="kpi-strip">' + "".join(cards) + "</section>"


def build_sidebar_nav() -> str:
    items = [
        ("overview",      "01", "데이터셋 개요"),
        ("summary",       "02", "변수별 요약통계"),
        ("missing",       "03", "결측 패턴"),
        ("distributions", "04", "분포 플롯"),
        ("outliers",      "05", "이상치 후보"),
        ("table-one",     "06", "Table 1"),
        ("correlation",   "07", "상관관계 · VIF"),
    ]
    links = []
    for sid, num, name in items:
        links.append(
            f'<a href="#{sid}" class="nav-item">'
            f'<span class="nav-num">{num}</span>'
            f'<span class="nav-name">{htmllib.escape(name)}</span></a>'
        )
    return '<aside class="sidebar"><nav class="sidebar-nav">' + "".join(links) + '</nav></aside>'


def _panel(section_id: str, eyebrow: str, title: str, body: str,
           subtitle: str = "") -> str:
    sub = f'<p class="panel-subtitle">{subtitle}</p>' if subtitle else ""
    return (f'<section id="{section_id}" class="panel">'
            f'<header class="panel-header">'
            f'<span class="eyebrow">{htmllib.escape(eyebrow)}</span>'
            f'<h2 class="panel-title">{htmllib.escape(title)}</h2>'
            f'{sub}'
            f'</header>'
            f'<div class="panel-body">{body}</div>'
            f'</section>')


def _guide(text_html: str) -> str:
    return f'<div class="callout guide">{text_html}</div>'


def _warn(text_html: str, title: str = "") -> str:
    title_html = f'<strong class="callout-title">{htmllib.escape(title)}</strong>' if title else ""
    return f'<div class="callout warn">{title_html}{text_html}</div>'


def _info(text_html: str) -> str:
    return f'<div class="callout info">{text_html}</div>'


def build_html(ctx: dict) -> str:
    parts = ['<!doctype html><html lang="ko"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             f'<title>EDA Report — {htmllib.escape(ctx["filename"])}</title>',
             build_font_face_css(),
             CSS,
             '</head><body>']

    # ----- Header -----
    sd_class = ctx.get("sd_class", "unspecified")
    design_label = htmllib.escape(ctx.get("study_design", "(unspecified)"))
    design_badge = f'<span class="badge badge-{sd_class}">{design_label}</span>'
    parts.append(
        '<header class="app-header"><div class="header-inner">'
        '<div class="header-main">'
        '<span class="brand-eyebrow">CLINICAL EDA REPORT</span>'
        '<h1 class="brand-title">의학연구 데이터 탐색 리포트</h1>'
        '</div>'
        '<div class="header-meta">'
        f'<div class="meta-row"><span class="meta-key">파일</span>'
        f'<span class="meta-val"><code>{htmllib.escape(ctx["filename"])}</code></span></div>'
        f'<div class="meta-row"><span class="meta-key">생성</span>'
        f'<span class="meta-val">{htmllib.escape(ctx["timestamp"])}</span></div>'
        f'<div class="meta-row"><span class="meta-key">연구 디자인</span>'
        f'<span class="meta-val">{design_badge}</span></div>'
        '<div class="header-controls">'
        '<button class="theme-toggle" type="button" id="themeToggle" '
        'aria-label="다크모드 전환" title="다크모드 전환">☼ 다크모드</button>'
        '<button class="print-btn" type="button" id="printBtn" '
        'aria-label="PDF로 인쇄" title="PDF로 인쇄 / 저장">⎙ 인쇄·PDF</button>'
        '</div>'
        '</div></div></header>'
    )

    # ----- Info banners -----
    banners = []
    if not HAS_KO_FONT:
        banners.append(_info('시스템에 한글 폰트가 없어 그래프 라벨은 영문으로 표시했습니다. '
                             '본문은 한국어 그대로입니다.'))
    if ctx.get("sampled_for_plots"):
        banners.append(_info(
            f'전체 {ctx["n_rows"]:,}행 중 무작위 {ctx["sampled_for_plots"]:,}행을 '
            '분포·결측 그래프 생성에 사용했습니다 (요약통계는 전체 데이터 기준).'
        ))
    if ctx.get("id_cols"):
        id_html = ", ".join(f'<code>{htmllib.escape(c)}</code>' for c in ctx["id_cols"])
        banners.append(_info(f'식별자 후보 열은 분석에서 제외했습니다: {id_html}'))
    if banners:
        parts.append('<section class="banners">' + "".join(banners) + '</section>')

    # ----- KPI strip -----
    parts.append(build_kpi_strip(ctx))

    # ----- Dashboard grid -----
    parts.append('<div class="dashboard">')
    parts.append(build_sidebar_nav())
    parts.append('<main class="main-content">')

    # §1 Overview
    parts.append(_panel(
        "overview", "SECTION 01", "데이터셋 개요",
        df_to_html(ctx["overview"]) +
        _guide('n_rows는 관찰 단위(행) 수, 변수 타입별 개수는 자동 추정 결과입니다. '
               '예상과 다르면 원본 코딩(예: 0/1로 저장된 binary가 numeric으로 분류됨)을 점검하세요.')
    ))

    # §2 Summary stats
    parts.append(_panel(
        "summary", "SECTION 02", "변수별 요약통계",
        '<h3 class="subsection">수치형 (numeric)</h3>' +
        df_to_html(ctx["numeric_summary"]) +
        '<h3 class="subsection">범주형 (categorical)</h3>' +
        df_to_html(ctx["categorical_summary"]) +
        _guide('평균±SD는 정규분포 가정, median[IQR]은 분포 무관. '
               '두 값이 크게 다르면 skewness 또는 이상치가 있다는 신호입니다.')
    ))

    # §3 Missing patterns
    miss_body = []
    if ctx.get("miss_bar"):
        miss_body.append(b64_img(ctx["miss_bar"], "missing rate by variable"))
    if ctx.get("miss_heatmap"):
        miss_body.append(b64_img(ctx["miss_heatmap"], "missingness heatmap"))
    if ctx.get("high_missing"):
        hm_html = ", ".join(f'<code>{htmllib.escape(c)}</code>' for c in ctx["high_missing"])
        miss_body.append(_warn(
            f'결측률 30% 이상 변수: {hm_html}. 분석 전에 imputation 전략 또는 변수 제외 여부를 결정해야 합니다.',
            "고결측 변수 경고"))
    if ctx.get("allmissing"):
        am_html = ", ".join(f'<code>{htmllib.escape(c)}</code>' for c in ctx["allmissing"])
        miss_body.append(_warn(f'전 행이 결측인 변수: {am_html}', "전열 결측"))
    miss_body.append(_guide(
        '결측 패턴이 그룹별·시간별로 다르면 MAR/MNAR을 의심해야 합니다. '
        '이 리포트는 결측 메커니즘은 판정하지 않습니다.'
    ))
    parts.append(_panel("missing", "SECTION 03", "결측 패턴", "".join(miss_body)))

    # §4 Distributions (interactive SVG)
    dist_body = []
    if ctx["dist_plots"]:
        dist_body.append('<div class="dist-grid">')
        for name, svg in ctx["dist_plots"]:
            dist_body.append('<figure class="dist-figure">'
                             f'<figcaption>{htmllib.escape(name)}</figcaption>'
                             f'<div class="chart-wrap">{svg}</div>'
                             '</figure>')
        dist_body.append('</div>')
    else:
        dist_body.append('<p class="empty-msg">그릴 수 있는 변수가 없습니다.</p>')
    dist_body.append(_guide(
        '정규성에서 멀거나 multimodal한 분포는 변수 변환·층화를 고려하세요. '
        '범주형은 level 불균형이 크면 분석 power가 떨어집니다. '
        '각 막대 위에 마우스를 올리면 정확한 구간과 빈도가 표시됩니다.'
    ))
    parts.append(_panel("distributions", "SECTION 04", "분포 플롯", "".join(dist_body)))

    # §5 Outliers
    out_body = df_to_html(ctx["outliers"]) + _guide(
        '이 표는 자동 규칙 기반이므로 false positive가 있을 수 있습니다. '
        '임상적 판단으로 최종 처리(제외·imputation·원자료 확인)를 결정하세요.'
    )
    parts.append(_panel("outliers", "SECTION 05", "이상치 / Implausible value 후보", out_body))

    # §6 Table 1 (design-aware)
    t1_body = []
    if ctx.get("group_var"):
        t1_body.append(f'<p class="panel-subtitle">Grouping variable: '
                       f'<code>{htmllib.escape(ctx["group_var"])}</code></p>')
        t1_body.append(df_to_html(ctx["table_one"]))
        if sd_class == "rct":
            t1_body.append(_warn(
                'Randomized clinical trial의 baseline characteristics에 대해서는 CONSORT 2010 권고에 따라 '
                '군간 통계검정·p-value 보고가 일반적으로 권장되지 않습니다. 군간 차이는 정의상 randomization에 '
                '의한 우연이며, baseline 균형 평가는 Standardized Mean Difference (SMD &lt; 0.1)나 임상적 의미로 '
                '판단하는 것이 표준입니다. 따라서 위 표의 p-value는 데이터 점검용으로만 사용하고 '
                'publication용 Table 1에는 옮기지 마세요.'
                '<div class="ref">참고: Moher D, et al. <em>BMJ</em> 2010;340:c869 '
                '(CONSORT 2010 elaboration); Senn S, <em>Stat Med</em> 1994;13:1715–26.</div>',
                "해석 가이드 — RCT"))
        elif sd_class == "observational":
            t1_body.append(_warn(
                '관찰연구의 baseline 비교는 confounding 검토에 유용하지만, 위 p-value는 unadjusted이며 multiple '
                'comparison correction이 적용되지 않았습니다. 그대로 논문 Table 1에 옮기지 말고, 본 분석 단계에서 '
                '사전등록된 방법(PSM, IPTW, multivariable adjustment 등)으로 confounding을 다시 평가하세요. '
                '표본 크기가 큰 경우 임상적으로 무의미한 차이도 통계적 유의로 나올 수 있으므로 SMD(절댓값 &lt; 0.1을 '
                '균형 기준으로 흔히 사용) 같은 보조 지표를 함께 참고하길 권장합니다.'
                '<div class="ref">참고: Austin PC, <em>Stat Med</em> 2009;28:3083–3107.</div>',
                "해석 가이드 — 관찰연구"))
        else:
            t1_body.append(_warn(
                '여기 p-value는 unadjusted이며 multiple comparison correction이 없습니다. '
                '그대로 논문 Table 1에 옮기지 말고, 본 분석 단계에서 사전등록된 방법으로 재계산하세요. '
                '(연구 디자인이 명시되지 않아 디자인별 권고는 생략했습니다 — RCT라면 CONSORT 2010, '
                '관찰연구라면 SMD 권고를 추가로 검토하세요.)',
                "해석 가이드"))
    else:
        t1_body.append('<p class="empty-msg">grouping_var이 지정되지 않아 Table 1은 생략했습니다. '
                       '필요 시 <code>--grouping-var</code> 옵션을 주어 다시 실행하세요.</p>')
    parts.append(_panel("table-one", "SECTION 06", "소그룹별 Table 1", "".join(t1_body)))

    # §7 Correlation + VIF
    corr_body = []
    if ctx.get("corr_img"):
        corr_body.append(b64_img(ctx["corr_img"], "correlation heatmap"))
    else:
        corr_body.append('<p class="empty-msg">수치형 변수가 2개 미만이라 상관관계 분석을 생략했습니다.</p>')
    if not ctx["vif"].empty:
        corr_body.append('<h3 class="subsection">VIF (Variance Inflation Factor)</h3>')
        corr_body.append(df_to_html(ctx["vif"]))
        corr_body.append(_guide(
            'VIF ≥ 10이면 심한 다중공선성 (warning). '
            '회귀모형에서 변수 제외·결합·정규화를 고려하세요.'
        ))
    else:
        corr_body.append('<p class="empty-msg">VIF 계산을 위한 조건(numeric ≥ 2, n ≥ p+5)을 만족하지 못해 생략했습니다.</p>')
    parts.append(_panel("correlation", "SECTION 07", "상관관계 · 다중공선성", "".join(corr_body)))

    parts.append('</main></div>')  # end main-content, dashboard

    # ----- Footer (limitations + credit + hash) -----
    data_hash = ctx.get("data_hash", "")
    hash_html = (f'<span class="hash" title="입력 파일의 SHA-256 (앞 12자) — 같은 파일로 만든 두 리포트가 동일한지 검증용">'
                 f'data: {htmllib.escape(data_hash)}</span>' if data_hash else '')
    parts.append(
        '<footer class="app-footer"><div class="footer-inner">'
        '<div class="footer-section">'
        '<span class="eyebrow">LIMITATIONS — 이 리포트의 적용 범위</span>'
        '<ul class="footer-list">'
        '<li>본 리포트는 <strong>descriptive only</strong>이며, 인과 추론이나 가설 검정 결과가 아닙니다.</li>'
        '<li>Table 1의 p-value는 <strong>unadjusted</strong>이며 multiple comparison correction이 없습니다.</li>'
        '<li>이상치는 자동 규칙(IQR×3, 임상적 implausible value)으로 탐지했으며, 최종 판정은 임상적 판단을 거쳐야 합니다.</li>'
        '<li>결측 메커니즘(MCAR/MAR/MNAR) 분류는 다루지 않습니다.</li>'
        '<li>PHI 보호를 위해 식별자 후보 열은 값을 표시하지 않습니다.</li>'
        '</ul></div>'
        '<div class="footer-section footer-credit">'
        '<span class="eyebrow">GENERATED BY</span>'
        '<p>clinical-eda-report skill<br>Typography: Pretendard (SIL OFL 1.1)</p>'
        f'{hash_html}'
        '</div>'
        '</div></footer>'
    )

    # ----- JS: theme toggle + scrollspy + smooth scroll + chart tooltips + print -----
    parts.append("""
<script>
(function() {
  /* === Theme: respect prefers-color-scheme, persist if storage available === */
  var STORAGE_KEY = 'clinical-eda-theme';
  function getStoredTheme() {
    try { return localStorage.getItem(STORAGE_KEY); } catch (e) { return null; }
  }
  function setStoredTheme(t) {
    try { localStorage.setItem(STORAGE_KEY, t); } catch (e) { /* silently fail */ }
  }
  function applyTheme(t) {
    if (t === 'dark') { document.documentElement.setAttribute('data-theme', 'dark'); }
    else { document.documentElement.removeAttribute('data-theme'); }
    var btn = document.getElementById('themeToggle');
    if (btn) btn.textContent = (t === 'dark') ? '☀ 라이트모드' : '☾ 다크모드';
  }
  var initial = getStoredTheme();
  if (!initial) {
    initial = (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches)
              ? 'dark' : 'light';
  }
  applyTheme(initial);
  var themeBtn = document.getElementById('themeToggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', function() {
      var cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
      var next = (cur === 'dark') ? 'light' : 'dark';
      applyTheme(next);
      setStoredTheme(next);
    });
  }

  /* === Print button === */
  var printBtn = document.getElementById('printBtn');
  if (printBtn) {
    printBtn.addEventListener('click', function() { window.print(); });
  }

  /* === Scrollspy === */
  var obs = new IntersectionObserver(function(entries) {
    entries.forEach(function(e) {
      if (e.isIntersecting) {
        document.querySelectorAll('.nav-item').forEach(function(n) { n.classList.remove('active'); });
        var link = document.querySelector('.nav-item[href="#' + e.target.id + '"]');
        if (link) link.classList.add('active');
      }
    });
  }, {rootMargin: '-30% 0px -50% 0px'});
  document.querySelectorAll('.panel').forEach(function(p) { obs.observe(p); });

  /* === Smooth scroll for any #anchor links (nav + KPI cards) === */
  document.querySelectorAll('a[href^="#"]').forEach(function(a) {
    a.addEventListener('click', function(e) {
      var href = a.getAttribute('href');
      if (!href || href === '#') return;
      var target = document.querySelector(href);
      if (target) {
        e.preventDefault();
        target.scrollIntoView({behavior: 'smooth', block: 'start'});
      }
    });
  });

  /* === Chart tooltips (numeric histograms + categorical bars) === */
  var tip = document.createElement('div');
  tip.className = 'chart-tooltip';
  document.body.appendChild(tip);
  function showTip(html, x, y) {
    tip.innerHTML = html;
    tip.style.display = 'block';
    /* clamp to viewport */
    var pad = 16;
    var rect = tip.getBoundingClientRect();
    var maxX = window.innerWidth - rect.width - pad;
    var maxY = window.innerHeight - rect.height - pad;
    tip.style.left = Math.min(x + 12, maxX) + 'px';
    tip.style.top = Math.min(y + 12, maxY) + 'px';
  }
  function hideTip() { tip.style.display = 'none'; }

  document.querySelectorAll('.chart-bar-num').forEach(function(b) {
    b.addEventListener('mouseenter', function(e) {
      var v = b.dataset.var || '';
      var low = parseFloat(b.dataset.low).toPrecision(4);
      var high = parseFloat(b.dataset.high).toPrecision(4);
      var c = b.dataset.count;
      showTip('<strong>' + v + '</strong><br>[' + low + ', ' + high + ')<br>n = ' + c, e.clientX, e.clientY);
    });
    b.addEventListener('mousemove', function(e) { showTip(tip.innerHTML, e.clientX, e.clientY); });
    b.addEventListener('mouseleave', hideTip);
  });
  document.querySelectorAll('.chart-bar-cat').forEach(function(b) {
    b.addEventListener('mouseenter', function(e) {
      var v = b.dataset.var || '';
      var lab = b.dataset.label;
      var c = b.dataset.count;
      var pct = b.dataset.pct;
      showTip('<strong>' + v + '</strong> = ' + lab + '<br>n = ' + c + ' (' + pct + '%)', e.clientX, e.clientY);
    });
    b.addEventListener('mousemove', function(e) { showTip(tip.innerHTML, e.clientX, e.clientY); });
    b.addEventListener('mouseleave', hideTip);
  });
})();
</script>
""")

    parts.append('</body></html>')
    return "\n".join(parts)


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--grouping-var", default=None)
    ap.add_argument("--id-cols", default=None, help="comma-separated")
    ap.add_argument("--study-design", default=None,
                    help="연구 디자인 (예: 'RCT', 'Retrospective cohort', "
                         "'Case-control', 'Cross-sectional', 'Registry'). "
                         "미지정 또는 빈 값이면 '(unspecified)'로 처리.")
    ap.add_argument("--force-categorical", default=None,
                    help="comma-separated; force these variables to be treated as "
                         "categorical even if dtype is numeric")
    ap.add_argument("--force-numeric", default=None,
                    help="comma-separated; force these variables to be treated as "
                         "numeric/continuous even if heuristics would classify them "
                         "as categorical (e.g., low-cardinality integer counts)")
    args = ap.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if not in_path.exists():
        print(f"FAIL input file not found: {in_path}")
        sys.exit(1)

    # SHA-256 hash of input bytes (short, for traceability/idempotence checks)
    try:
        h = hashlib.sha256()
        with open(in_path, "rb") as fp:
            for chunk in iter(lambda: fp.read(65536), b""):
                h.update(chunk)
        data_hash = h.hexdigest()[:12]
    except Exception:
        data_hash = ""

    # Load
    try:
        if in_path.suffix.lower() in {".xlsx", ".xls", ".xlsm"}:
            xls = pd.ExcelFile(in_path)
            sheets = xls.sheet_names
            sheet = args.sheet or sheets[0]
            df = xls.parse(sheet)
        else:
            df = None
            for enc in ("utf-8", "utf-8-sig", "cp949", "euc-kr"):
                try:
                    df = pd.read_csv(in_path, encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if df is None:
                print("FAIL could not decode CSV (tried utf-8, cp949, euc-kr)")
                sys.exit(1)
            sheets = []
    except Exception as e:
        print(f"FAIL load error: {e}")
        sys.exit(1)

    n_rows, n_cols = df.shape
    if n_rows == 0:
        print("FAIL empty dataset")
        sys.exit(1)

    # ID columns
    explicit_ids = [c.strip() for c in args.id_cols.split(",")] if args.id_cols else None
    id_cols = detect_id_cols(df, explicit_ids)

    # Down-sample for plots only
    sample_size = None
    df_for_plots = df
    if n_rows > 100_000:
        sample_size = 100_000
        df_for_plots = df.sample(sample_size, random_state=42).reset_index(drop=True)

    # Classify (with optional user overrides)
    force_cat = set(c.strip() for c in args.force_categorical.split(",")) if args.force_categorical else set()
    force_num = set(c.strip() for c in args.force_numeric.split(",")) if args.force_numeric else set()
    cls = classify_columns(df.copy(), id_cols, force_cat, force_num)
    cls_plot = classify_columns(df_for_plots.copy(), id_cols, force_cat, force_num)

    # Overview
    overview = pd.DataFrame([
        {"항목": "n_rows", "값": f"{n_rows:,}"},
        {"항목": "n_cols", "값": f"{n_cols:,}"},
        {"항목": "수치형 (numeric)", "값": len(cls["numeric"])},
        {"항목": "범주형 (categorical)", "값": len(cls["categorical"])},
        {"항목": "날짜형 (datetime)", "값": len(cls["datetime"])},
        {"항목": "텍스트 (text)", "값": len(cls["text"])},
        {"항목": "전 행 결측 변수", "값": len(cls["allmissing"])},
        {"항목": "식별자 후보 (제외)", "값": len(id_cols)},
        {"항목": "시트 목록", "값": ", ".join(sheets) if sheets else "—"},
    ])

    num_sum = numeric_summary(df, cls["numeric"])
    cat_sum = categorical_summary(df, cls["categorical"])

    miss_exclude = id_cols + cls["allmissing"]
    miss_bar = missingness_bar(df_for_plots, miss_exclude)
    miss_hm = missingness_heatmap(df_for_plots, miss_exclude)
    high_missing = [c for c in df.columns
                    if c not in miss_exclude and df[c].isna().mean() >= 0.30]

    # Distributions
    dist_plots = []
    for c in cls["numeric"][:30]:
        try:
            dist_plots.append((c, numeric_histogram(df_for_plots[c], c)))
        except Exception:
            pass
    for c in cls["categorical"][:20]:
        try:
            dist_plots.append((c, categorical_bar(df_for_plots[c], c)))
        except Exception:
            pass

    # Outliers
    outliers = detect_outliers(df, cls["numeric"], cls["datetime"])

    # Table 1
    group_var = args.grouping_var
    t1 = pd.DataFrame()
    if group_var:
        if group_var in df.columns:
            t1 = table_one(df, group_var, cls["numeric"], cls["categorical"])
        else:
            print(f"WARN grouping variable '{group_var}' not in columns; skipping Table 1",
                  file=sys.stderr)
            group_var = None

    # Correlation + VIF
    corr_img = correlation_heatmap(df, cls["numeric"])
    vif = vif_table(df, cls["numeric"])

    # Normalize study design
    sd_raw = (args.study_design or "").strip()
    study_design = sd_raw if sd_raw else "(unspecified)"
    # Normalized key for branching Table 1 guide (case-insensitive)
    sd_lower = study_design.lower()
    if "rct" in sd_lower or "randomized" in sd_lower or "임상시험" in sd_lower:
        sd_class = "rct"
    elif ("cohort" in sd_lower or "case-control" in sd_lower or "case control" in sd_lower
          or "cross-sectional" in sd_lower or "cross sectional" in sd_lower
          or "registry" in sd_lower or "observational" in sd_lower
          or "코호트" in sd_lower or "단면" in sd_lower or "환자-대조" in sd_lower):
        sd_class = "observational"
    else:
        sd_class = "unspecified"

    # Compute KPI metrics for dashboard top strip
    total_cells = int(n_rows) * int(n_cols)
    total_missing = int(df.isna().sum().sum())
    overall_missing_pct = (total_missing / total_cells * 100) if total_cells > 0 else 0.0
    if not vif.empty and "경고" in vif.columns:
        n_vif_high = int((vif["경고"] == "⚠").sum())
    else:
        n_vif_high = 0
    kpis = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "n_numeric": len(cls["numeric"]),
        "n_categorical": len(cls["categorical"]),
        "n_datetime": len(cls["datetime"]),
        "total_cells": total_cells,
        "total_missing": total_missing,
        "overall_missing_pct": overall_missing_pct,
        "n_high_missing": len(high_missing),
        "n_outlier_vars": len(outliers),
        "n_vif_high": n_vif_high,
    }

    ctx = {
        "filename": in_path.name,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "n_rows": n_rows,
        "sampled_for_plots": sample_size,
        "id_cols": id_cols,
        "study_design": study_design,
        "sd_class": sd_class,
        "data_hash": data_hash,
        "kpis": kpis,
        "overview": overview,
        "numeric_summary": num_sum,
        "categorical_summary": cat_sum,
        "miss_bar": miss_bar,
        "miss_heatmap": miss_hm,
        "high_missing": high_missing,
        "allmissing": cls["allmissing"],
        "dist_plots": dist_plots,
        "outliers": outliers,
        "group_var": group_var,
        "table_one": t1,
        "corr_img": corr_img,
        "vif": vif,
    }

    html = build_html(ctx)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"OK {out_path}")


if __name__ == "__main__":
    main()
