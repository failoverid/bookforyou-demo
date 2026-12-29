"""BookForYou — Antarmuka Demo Interaktif & Evaluasi Sistem Rekomendasi Buku.

    streamlit run app.py
"""
import csv
import html
import json
import re
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from analyze_human_study import summarize_human_responses, write_summary_reports
from engine import DEMO_PRESETS, FREETEXT_PRESETS, BookForYouEngine

BASE_DIR = Path(__file__).resolve().parent
EVAL_MD_PATH = BASE_DIR / "results" / "eval.md"
EVAL_JSON_PATH = BASE_DIR / "results" / "eval.json"
EXTRACTION_EVAL_MD_PATH = BASE_DIR / "results" / "extraction_eval.md"
LATENCY_JSON_PATH = BASE_DIR / "results" / "latency.json"
STUDY_ITEMS_PATH = BASE_DIR / "results" / "human_study" / "study_items.json"
ANSWER_KEY_PATH = BASE_DIR / "results" / "human_study" / "answer_key.json"
RESPONSES_CSV_PATH = BASE_DIR / "results" / "human_study" / "responses.csv"

st.set_page_config(
    page_title="BookForYou — Sistem Rekomendasi Buku Berbasis Trope",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
.stApp {
    background-color: #FAF8F5;
    color: #1E1B18;
}
.block-container {
    max-width: 1220px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
.bfy-header {
    border-bottom: 1px solid #E6E0D6;
    padding-bottom: 1rem;
    margin-bottom: 1.5rem;
}
.bfy-title {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 2.15rem;
    font-weight: 700;
    color: #1E1B18;
    margin: 0;
    line-height: 1.15;
}
.bfy-sub {
    color: #6B6258;
    font-size: 0.98rem;
    margin-top: 0.35rem;
    margin-bottom: 0;
}
.bfy-card {
    background: #FFFFFF;
    border: 1px solid #E6E0D6;
    border-radius: 10px;
    padding: 1rem 1.2rem;
    margin-bottom: 0.85rem;
}
.bfy-card-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    flex-wrap: wrap;
}
.bfy-rank {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.85rem;
    font-weight: 700;
    color: #B45309;
    background: #FEF3C7;
    border: 1px solid #FDE68A;
    border-radius: 6px;
    padding: 0.18rem 0.55rem;
    display: inline-block;
}
.bfy-book-title {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 1.16rem;
    font-weight: 700;
    color: #1E1B18;
    margin: 0.25rem 0 0.15rem 0;
}
.bfy-meta {
    color: #6B6258;
    font-size: 0.85rem;
}
.bfy-score-box {
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
}
.bfy-score-main {
    font-size: 1.2rem;
    font-weight: 700;
    color: #1E1B18;
}
.bfy-score-sub {
    font-size: 0.82rem;
    color: #6B6258;
}
.bfy-shift-up {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    color: #166534;
    background: #ECFDF5;
    border: 1px solid #A7F3D0;
    border-radius: 6px;
    padding: 0.15rem 0.5rem;
    margin-left: 0.4rem;
}
.bfy-shift-down {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    color: #991B1B;
    background: #FEF2F2;
    border: 1px solid #FECACA;
    border-radius: 6px;
    padding: 0.15rem 0.5rem;
    margin-left: 0.4rem;
}
.bfy-shift-flat {
    display: inline-block;
    font-size: 0.78rem;
    font-weight: 600;
    color: #57534E;
    background: #F5F5F4;
    border: 1px solid #E7E5E4;
    border-radius: 6px;
    padding: 0.15rem 0.5rem;
    margin-left: 0.4rem;
}
.bfy-pill-row {
    margin-top: 0.45rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.35rem;
}
.bfy-pill-query {
    font-size: 0.78rem;
    font-weight: 600;
    color: #92400E;
    background: #FEF3C7;
    border: 1px solid #FCD34D;
    border-radius: 5px;
    padding: 0.14rem 0.5rem;
}
.bfy-pill-match {
    font-size: 0.78rem;
    font-weight: 600;
    color: #14532D;
    background: #DDF3E4;
    border: 1px solid #86EFAC;
    border-radius: 5px;
    padding: 0.14rem 0.5rem;
}
.bfy-pill-extra {
    font-size: 0.78rem;
    color: #475569;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    padding: 0.14rem 0.5rem;
}
.bfy-case-box {
    background: #FFFFFF;
    border: 1px solid #E6E0D6;
    border-radius: 10px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.bfy-case-label {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #B45309;
    margin-bottom: 0.3rem;
}
.bfy-math {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.85rem;
    background: #FAF8F5;
    border: 1px solid #E6E0D6;
    border-radius: 6px;
    padding: 0.45rem 0.65rem;
    margin: 0.45rem 0;
    color: #1E1B18;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memuat katalog 22.656 buku dan vektor SBERT...")
def get_engine() -> BookForYouEngine:
    return BookForYouEngine(base_dir=BASE_DIR)


def _parse_markdown_tables(md_text: str) -> dict[str, pd.DataFrame]:
    """Parse section-headed Markdown tables from results/eval.md."""
    tables: dict[str, pd.DataFrame] = {}
    current_section = "root"
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        if len(buf) >= 3:
            headers = [c.strip() for c in buf[0].strip("|").split("|")]
            rows = []
            for raw in buf[2:]:
                cols = [c.strip() for c in raw.strip("|").split("|")]
                if len(cols) == len(headers):
                    rows.append(cols)
            if rows:
                tables[current_section] = pd.DataFrame(rows, columns=headers)
        buf = []

    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("## "):
            flush()
            current_section = s[3:].strip()
        elif s.startswith("|") and s.endswith("|"):
            buf.append(s)
        else:
            if buf:
                flush()
    flush()
    return tables


@st.cache_data
def load_eval_artifacts() -> tuple[dict, dict[str, pd.DataFrame]]:
    eval_json = json.loads(EVAL_JSON_PATH.read_text(encoding="utf-8")) if EVAL_JSON_PATH.exists() else {}
    eval_tables = (
        _parse_markdown_tables(EVAL_MD_PATH.read_text(encoding="utf-8"))
        if EVAL_MD_PATH.exists()
        else {}
    )
    return eval_json, eval_tables


def load_latency_json() -> dict | None:
    if LATENCY_JSON_PATH.exists():
        return json.loads(LATENCY_JSON_PATH.read_text(encoding="utf-8"))
    return None


def _set_lam(val: float) -> None:
    st.session_state["lam_slider"] = float(val)


def _apply_freetext_preset() -> None:
    choice = st.session_state.get("ft_preset_choice")
    if choice in FREETEXT_PRESETS:
        st.session_state["freetext_input"] = FREETEXT_PRESETS[choice]


def _render_pills(tags: list[str], variant: str = "query", max_show: int | None = None) -> str:
    cls_map = {
        "query": "bfy-pill-query",
        "match": "bfy-pill-match",
        "extra": "bfy-pill-extra",
    }
    cls = cls_map.get(variant, "bfy-pill-query")
    if not tags:
        return '<span class="bfy-meta">-</span>'
    shown = tags[:max_show] if max_show else tags
    parts = [f'<span class="{cls}">{html.escape(t)}</span>' for t in shown]
    if max_show and len(tags) > max_show:
        parts.append(f'<span class="{cls}">+{len(tags) - max_show} lainnya</span>')
    return "".join(parts)


def _format_shift_badge(delta: int, rank_sbert: int) -> str:
    if delta > 0:
        return f'<span class="bfy-shift-up">Naik +{delta} (dari SBERT #{rank_sbert})</span>'
    if delta < 0:
        return f'<span class="bfy-shift-down">Turun {delta} (dari SBERT #{rank_sbert})</span>'
    return f'<span class="bfy-shift-flat">Tetap #{rank_sbert}</span>'


def _to_float_col(series: pd.Series) -> pd.Series:
    def _parse(val):
        m = re.match(r"[-+]?\d+(?:\.\d+)?", str(val).strip())
        return float(m.group(0)) if m else float("nan")

    return series.map(_parse)


def render_demo_tab(eng: BookForYouEngine) -> None:
    if "lam_slider" not in st.session_state:
        st.session_state["lam_slider"] = 0.50
    if "freetext_input" not in st.session_state:
        first_key = next(iter(FREETEXT_PRESETS))
        st.session_state["freetext_input"] = FREETEXT_PRESETS[first_key]
    if "live_extracted" not in st.session_state:
        st.session_state["live_extracted"] = {}

    has_cuda = torch.cuda.is_available()

    with st.container(border=True):
        col_left, col_right = st.columns([1.45, 1.0], gap="large")

        with col_left:
            query_mode = st.radio(
                "Mode Kueri",
                [
                    "Pilih Buku dari Katalog (22.656 Buku)",
                    "Sinopsis Bebas",
                    "Studi Kasus Laporan (5 Buku — sample.json)",
                ],
                horizontal=True,
                key="query_mode_radio",
            )

            selected_idxs: list[int] = []
            freetext_val: str = ""
            sample_qids: list[str] = []
            exec_mode: str = "precomputed"
            live_device: str = "cuda" if has_cuda else "cpu"
            trigger_live = False

            if query_mode.startswith("Pilih Buku"):
                source_mode = st.radio(
                    "Sumber Pemilihan Buku",
                    ["Skenario Preset Demo (5 Buku Held-Out)", "Cari di Seluruh Katalog (22.656 Buku)"],
                    horizontal=True,
                    key="catalog_source_radio",
                )
                if source_mode.startswith("Skenario Preset"):
                    preset_options = {
                        f"{p['query_id']} — {p['label']} ({p['theme']})": p["catalog_idx"]
                        for p in DEMO_PRESETS
                    }
                    preset_labels = list(preset_options.keys())
                    chosen_labels = st.multiselect(
                        "Pilih 1 atau lebih Buku Demo (multi-buku digabung otomatis)",
                        preset_labels,
                        default=[preset_labels[0]],
                        key="preset_books_ms",
                    )
                    selected_idxs = [preset_options[lbl] for lbl in chosen_labels]
                else:
                    search_q = st.text_input(
                        "Cari Judul atau Trope Katalog",
                        value="school",
                        placeholder="Ketik kata kunci judul atau trope (contoh: red queen, witch, thriller)...",
                        key="catalog_search_input",
                    )
                    hits = eng.search_catalog(search_q, limit=40)
                    if not hits:
                        st.info("Tidak ada buku yang cocok dengan kata kunci tersebut. Coba kata kunci lain.")
                    else:
                        hit_map = {
                            f"{h['title']} ({h['n_ratings']:,} rating)": h["catalog_idx"]
                            for h in hits
                        }
                        hit_labels = list(hit_map.keys())
                        chosen_hits = st.multiselect(
                            f"Pilih 1 atau lebih Buku dari Hasil ({len(hits)} teratas menurut rating)",
                            hit_labels,
                            default=[hit_labels[0]],
                            key="catalog_search_ms",
                        )
                        selected_idxs = [hit_map[lbl] for lbl in chosen_hits]

                exec_label = st.radio(
                    "Mode Eksekusi",
                    [
                        "Modular / Pre-computed Lookup (<0,1 dtk)",
                        "Live Inference (BART Fine-tuned + SBERT)",
                    ],
                    horizontal=True,
                    key="cat_exec_radio",
                )
                exec_mode = "precomputed" if exec_label.startswith("Modular") else "live"

                if exec_mode == "live":
                    c_dev, c_btn = st.columns([1.2, 1.0])
                    with c_dev:
                        dev_choices = ["GPU (CUDA)", "CPU"] if has_cuda else ["CPU"]
                        dev_pick = st.radio("Perangkat Inferensi", dev_choices, horizontal=True, key="cat_live_dev")
                        live_device = "cuda" if dev_pick.startswith("GPU") else "cpu"
                    with c_btn:
                        st.write("")
                        trigger_live = st.button(
                            "Jalankan Live Inference",
                            type="primary",
                            width="stretch",
                            key="btn_cat_live",
                        )

            elif query_mode == "Sinopsis Bebas":
                c_pre, c_load = st.columns([2.2, 1.0])
                with c_pre:
                    st.selectbox(
                        "Contoh Sinopsis Cepat",
                        list(FREETEXT_PRESETS.keys()),
                        key="ft_preset_choice",
                    )
                with c_load:
                    st.write("")
                    st.button(
                        "Muat Contoh",
                        on_click=_apply_freetext_preset,
                        width="stretch",
                        key="btn_load_ft_preset",
                    )

                freetext_val = st.text_area(
                    "Sinopsis Buku (Bahasa Inggris)",
                    height=130,
                    placeholder="Tempel atau tulis sinopsis buku berbahasa Inggris (minimal 1-2 kalimat)...",
                    key="freetext_input",
                )
                exec_label = st.radio(
                    "Mode Eksekusi Sinopsis Bebas",
                    [
                        "Modular Fast (SBERT + k-NN + Cache)",
                        "Fast Closed-Vocab (Regex + SBERT Tag Match)",
                        "Live BART Fine-tuned (models/bart-tropes)",
                        "Live BART Zero-Shot (bart-large-mnli)",
                    ],
                    horizontal=True,
                    key="ft_exec_radio",
                )
                if exec_label.startswith("Modular Fast"):
                    exec_mode = "modular_fast"
                elif exec_label.startswith("Fast Closed-Vocab"):
                    exec_mode = "closed_vocab"
                elif exec_label.startswith("Live BART Fine-tuned"):
                    exec_mode = "live"
                else:
                    exec_mode = "bart_zeroshot"

                if exec_mode in ("live", "bart_zeroshot"):
                    c_dev, c_btn = st.columns([1.2, 1.0])
                    with c_dev:
                        dev_choices = ["GPU (CUDA)", "CPU"] if has_cuda else ["CPU"]
                        dev_pick = st.radio("Perangkat Inferensi", dev_choices, horizontal=True, key="ft_live_dev")
                        live_device = "cuda" if dev_pick.startswith("GPU") else "cpu"
                    with c_btn:
                        st.write("")
                        trigger_live = st.button(
                            "Jalankan Live Inference",
                            type="primary",
                            width="stretch",
                            key="btn_ft_live",
                        )
            else:
                sdata = eng.load_sample_dataset()
                q_opts = list(sdata["queries"].keys())
                sample_qids = st.multiselect(
                    "Pilih Buku Kueri Studi Kasus (bisa pilih Q1, Q2, atau keduanya)",
                    q_opts,
                    default=["Q1"],
                    format_func=lambda q: f"{q} — {sdata['queries'][q]['description'][:65]}...",
                    key="sample_qids_ms",
                )
                sample_exec = st.radio(
                    "Sumber Trope Studi Kasus",
                    ["Pre-computed (t_q laporan)", "Live BART Zero-Shot (bart-large-mnli)"],
                    horizontal=True,
                    key="sample_exec_radio",
                )
                exec_mode = "precomputed" if sample_exec.startswith("Pre-computed") else "bart_zeroshot"
                if exec_mode == "bart_zeroshot":
                    c_dev, c_btn = st.columns([1.2, 1.0])
                    with c_dev:
                        dev_choices = ["GPU (CUDA)", "CPU"] if has_cuda else ["CPU"]
                        dev_pick = st.radio("Perangkat Inferensi", dev_choices, horizontal=True, key="smp_live_dev")
                        live_device = "cuda" if dev_pick.startswith("GPU") else "cpu"
                    with c_btn:
                        st.write("")
                        trigger_live = st.button(
                            "Jalankan Live Zero-Shot",
                            type="primary",
                            width="stretch",
                            key="btn_smp_live",
                        )

        with col_right:
            lam = st.slider(
                "Bobot Late Fusion (lambda)",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="lam_slider",
                help="Skor Akhir = lambda * SBERT + (1 - lambda) * ATO",
            )
            st.caption(f"Formula aktif: `Skor = {lam:.2f} x SBERT + {1.0 - lam:.2f} x ATO`")
            b1, b2, b3 = st.columns(3)
            b1.button("SBERT-Only (1.0)", on_click=_set_lam, args=(1.0,), width="stretch", key="btn_lam_1")
            b2.button("Hybrid (0.5)", on_click=_set_lam, args=(0.5,), width="stretch", key="btn_lam_05")
            b3.button("ATO-Only (0.0)", on_click=_set_lam, args=(0.0,), width="stretch", key="btn_lam_0")

            if query_mode.startswith("Studi Kasus"):
                top_k = st.radio("Jumlah Rekomendasi (K)", [3, 5], index=0, horizontal=True, key="topk_sample_radio")
            else:
                top_k = st.radio("Jumlah Rekomendasi (K)", [5, 10], index=0, horizontal=True, key="topk_main_radio")

    # Execute recommendation
    res = None
    if query_mode.startswith("Pilih Buku"):
        if not selected_idxs:
            st.warning("Pilih minimal satu buku dari katalog untuk melihat rekomendasi.")
            return
        if exec_mode == "precomputed":
            res = eng.recommend_multi_catalog(selected_idxs, lam=lam, top_k=top_k, mode="precomputed")
        else:
            cache_id = f"cat:{','.join(map(str, selected_idxs))}:{live_device}"
            if trigger_live or cache_id not in st.session_state["live_extracted"]:
                with st.spinner(f"Menjalankan inferensi live BART + SBERT di {live_device.upper()}..."):
                    live_res = eng.recommend_multi_catalog(
                        selected_idxs, lam=lam, top_k=top_k, mode="live", device=live_device
                    )
                st.session_state["live_extracted"][cache_id] = live_res
            res = st.session_state["live_extracted"][cache_id]
            if res["config"]["lam"] != lam or res["config"]["top_k"] != top_k:
                res = eng.rescore_result(res, lam=lam, top_k=top_k)

    elif query_mode == "Sinopsis Bebas":
        cleaned = " ".join((freetext_val or "").split())
        if not cleaned:
            st.info("Masukkan sinopsis terlebih dahulu untuk menjalankan rekomendasi.")
            return
        if exec_mode in ("modular_fast", "closed_vocab"):
            res = eng.recommend_text(
                cleaned, lam=lam, top_k=top_k, mode=exec_mode, device=live_device, use_cache=True
            )
        else:
            cache_id = f"ft:{exec_mode}:{hash(cleaned)}:{live_device}"
            if trigger_live or cache_id not in st.session_state["live_extracted"]:
                with st.spinner(f"Menjalankan {exec_mode} di {live_device.upper()}..."):
                    live_res = eng.recommend_text(
                        cleaned, lam=lam, top_k=top_k, mode=exec_mode, device=live_device
                    )
                st.session_state["live_extracted"][cache_id] = live_res
            res = st.session_state["live_extracted"][cache_id]
            if res["config"]["lam"] != lam or res["config"]["top_k"] != top_k:
                res = eng.rescore_result(res, lam=lam, top_k=top_k)
    else:
        if not sample_qids:
            st.warning("Pilih minimal satu buku kueri (Q1 atau Q2) untuk studi kasus.")
            return
        if exec_mode == "precomputed":
            res = eng.recommend_sample(sample_qids, lam=lam, top_k=top_k, mode="precomputed")
        else:
            cache_id = f"smp:{','.join(sample_qids)}:{live_device}"
            if trigger_live or cache_id not in st.session_state["live_extracted"]:
                with st.spinner(f"Menjalankan BART Zero-Shot di {live_device.upper()}..."):
                    live_res = eng.recommend_sample(
                        sample_qids, lam=lam, top_k=top_k, mode="bart_zeroshot", device=live_device
                    )
                st.session_state["live_extracted"][cache_id] = live_res
            res = st.session_state["live_extracted"][cache_id]
            if res["config"]["lam"] != lam or res["config"]["top_k"] != top_k:
                res = eng.rescore_result(res, lam=lam, top_k=top_k)

    if res is None:
        return

    # 1. Real-Time Latency Strip
    tm = res["timings_ms"]
    st.markdown("### Waktu Eksekusi Real-Time & Kueri Aktif")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Stage 1a (Ekstraksi / Lookup Trope)", f"{tm['stage1a_ms']:.2f} ms")
    m2.metric("Stage 1b (SBERT + Retrieval)", f"{tm['stage1b_ms']:.2f} ms")
    m3.metric("Stage 2 (ATO + Late Fusion)", f"{tm['stage2_ms']:.2f} ms")
    speed_note = "Target < 0,1 dtk tercapai" if tm["total_ms"] < 100.0 else f"{tm['total_ms'] / 1000.0:.3f} detik"
    m4.metric("Total Latensi", f"{tm['total_ms']:.2f} ms", delta=speed_note, delta_color="off")

    # 2. Query Info Card
    q_info = res["query"]
    q_pills = _render_pills(q_info["tags"], variant="query")
    short_desc = q_info["description"][:360] + ("..." if len(q_info["description"]) > 360 else "")
    st.markdown(
        f"""
        <div class="bfy-card">
          <div class="bfy-card-top">
            <div>
              <div class="bfy-meta">Sumber Trope: <strong>{html.escape(q_info['tag_source'])}</strong> &middot; Jumlah Trope Kueri (|T_q|): <strong>{q_info['n_tags']}</strong></div>
              <div class="bfy-book-title">{html.escape(q_info['title'])}</div>
            </div>
          </div>
          <p style="margin:0.35rem 0 0.5rem 0; color:#44403C; font-size:0.93rem;">{html.escape(short_desc)}</p>
          <div class="bfy-pill-row">{q_pills}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if len(q_info["description"]) > 360 or len(q_info.get("query_books", [])) > 1:
        with st.expander("Lihat sinopsis lengkap kueri aktif"):
            if len(q_info.get("query_books", [])) > 1:
                for qb in q_info["query_books"]:
                    st.markdown(f"**{qb['title']}**")
                    st.write(qb["description"])
                    st.caption(f"Trope ({len(qb['tags'])}): {', '.join(qb['tags'])}")
            else:
                st.write(q_info["description"])

    # 3. Output Recommendations (Top-K)
    st.markdown(f"### Hasil Rekomendasi Top-{len(res['items'])}")
    for item in res["items"]:
        shift_html = _format_shift_badge(item["rank_delta"], item["rank_sbert"])
        matched_html = (
            _render_pills(item["matched_tags"], variant="match")
            if item["matched_tags"]
            else '<span class="bfy-meta">Tidak ada trope kueri yang cocok pada kandidat ini.</span>'
        )
        extra_html = _render_pills(item["extra_candidate_tags"], variant="extra", max_show=8)
        st.markdown(
            f"""
            <div class="bfy-card">
              <div class="bfy-card-top">
                <div style="flex:1 1 60%;">
                  <span class="bfy-rank">Peringkat #{item['rank_final']}</span>
                  {shift_html}
                  <div class="bfy-book-title">{html.escape(item['title'])}</div>
                  <div class="bfy-meta">ID: {html.escape(str(item['book_id']))} &middot; {item['n_ratings']:,} rating &middot; Trope cocok: <strong>{item['n_matched']}/{item['n_query_tags']}</strong> &middot; Tag tambahan: <strong>{item['n_extra']}</strong></div>
                </div>
                <div class="bfy-score-box">
                  <div class="bfy-score-main">Skor {item['final_score']:.4f}</div>
                  <div class="bfy-score-sub">SBERT {item['sbert_score']:.4f} &middot; ATO {item['ato_score']:.4f}</div>
                </div>
              </div>
              <div style="margin-top:0.55rem; font-size:0.84rem; color:#14532D;"><strong>Alasan Cocok ({item['n_matched']}/{item['n_query_tags']} trope):</strong></div>
              <div class="bfy-pill-row">{matched_html}</div>
              <div style="margin-top:0.45rem; font-size:0.82rem; color:#475569;"><strong>Tag Tambahan (tidak dihukum ATO):</strong></div>
              <div class="bfy-pill-row">{extra_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander(f"Detail sinopsis & trope lengkap — #{item['rank_final']} {item['title']}"):
            st.write(item["description"])
            st.caption(f"Trope cocok ({item['n_matched']}): {', '.join(item['matched_tags']) or '-'}")
            st.caption(f"Trope kueri tidak ada di kandidat ({len(item['unmatched_query_tags'])}): {', '.join(item['unmatched_query_tags']) or '-'}")
            st.caption(f"Tag tambahan milik kandidat ({item['n_extra']}): {', '.join(item['extra_candidate_tags']) or '-'}")

    # 4. Panel Transparansi Perhitungan (Babak 3)
    st.markdown("### Transparansi Perhitungan Real-Time")
    table_rows = []
    for it in res["items"]:
        delta_str = f"+{it['rank_delta']}" if it["rank_delta"] > 0 else str(it["rank_delta"])
        table_rows.append(
            {
                "Peringkat": it["rank_final"],
                "Rank SBERT": it["rank_sbert"],
                "Geser": delta_str,
                "Judul Buku": it["title"],
                "Skor SBERT": round(it["sbert_score"], 4),
                "Trope Cocok": f"{it['n_matched']}/{it['n_query_tags']}",
                "Tag Tambahan": it["n_extra"],
                "Skor ATO": round(it["ato_score"], 4),
                "λ × SBERT": round(lam * it["sbert_score"], 4),
                "(1 − λ) × ATO": round((1.0 - lam) * it["ato_score"], 4),
                "Skor Akhir": round(it["final_score"], 4),
            }
        )
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    with st.expander("Lihat perbandingan Top-5 Baseline SBERT-Only dan pergeserannya saat re-ranking"):
        sbert_rows = []
        for it in res["sbert_top5"]:
            delta_str = f"+{it['rank_delta']}" if it["rank_delta"] > 0 else str(it["rank_delta"])
            sbert_rows.append(
                {
                    "Rank SBERT": it["rank_sbert"],
                    "Rank Akhir": it["rank_final"],
                    "Geser": delta_str,
                    "Judul Buku": it["title"],
                    "Skor SBERT": round(it["sbert_score"], 4),
                    "Trope Cocok": f"{it['n_matched']}/{it['n_query_tags']}",
                    "Tag Tambahan": it["n_extra"],
                    "Skor ATO": round(it["ato_score"], 4),
                    "Skor Akhir": round(it["final_score"], 4),
                }
            )
        st.dataframe(pd.DataFrame(sbert_rows), hide_index=True, width="stretch")

    # Bedah Kasus Otomatis (Babak 3)
    st.markdown("#### Bedah Kasus Pergeseran Peringkat & Tiebreaker")
    c_rise, c_drop, c_tie = st.columns(3, gap="medium")

    riser = res["biggest_riser"]
    with c_rise:
        if riser:
            s_term = lam * riser["sbert_score"]
            a_term = (1.0 - lam) * riser["ato_score"]
            st.markdown(
                f"""
                <div class="bfy-case-box">
                  <div class="bfy-case-label">Contoh Naik Peringkat</div>
                  <strong>{html.escape(riser['title'])}</strong>
                  <div class="bfy-meta" style="margin-top:0.25rem;">SBERT #{riser['rank_sbert']} &rarr; Akhir #{riser['rank_final']} (<strong>+{riser['rank_delta']}</strong>)</div>
                  <div class="bfy-math">
                    SBERT = {riser['sbert_score']:.4f}<br/>
                    ATO = {riser['n_matched']}/{riser['n_query_tags']} = {riser['ato_score']:.4f}<br/>
                    Skor = ({lam:.2f}&times;{riser['sbert_score']:.4f}) + ({1-lam:.2f}&times;{riser['ato_score']:.4f})<br/>
                    = {s_term:.4f} + {a_term:.4f} = <strong>{riser['final_score']:.4f}</strong>
                  </div>
                  <div class="bfy-meta">Trope cocok: {html.escape(', '.join(riser['matched_tags'][:6]))}{'...' if len(riser['matched_tags']) > 6 else ''}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="bfy-case-box">
                  <div class="bfy-case-label">Contoh Naik Peringkat</div>
                  <div class="bfy-meta">Tidak ada kenaikan peringkat pada bobot lambda aktif (misal saat lambda = 1,00 murni SBERT-Only). Geser lambda ke 0,50 untuk melihat efek re-ranking ATO.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    dropper = res["biggest_dropper"]
    with c_drop:
        if dropper:
            s_term = lam * dropper["sbert_score"]
            a_term = (1.0 - lam) * dropper["ato_score"]
            st.markdown(
                f"""
                <div class="bfy-case-box">
                  <div class="bfy-case-label">Contoh Turun Peringkat (SBERT Terkecoh)</div>
                  <strong>{html.escape(dropper['title'])}</strong>
                  <div class="bfy-meta" style="margin-top:0.25rem;">SBERT #{dropper['rank_sbert']} &rarr; Akhir #{dropper['rank_final']} (<strong>{dropper['rank_delta']}</strong>)</div>
                  <div class="bfy-math">
                    SBERT = {dropper['sbert_score']:.4f}<br/>
                    ATO = {dropper['n_matched']}/{dropper['n_query_tags']} = {dropper['ato_score']:.4f}<br/>
                    Skor = ({lam:.2f}&times;{dropper['sbert_score']:.4f}) + ({1-lam:.2f}&times;{dropper['ato_score']:.4f})<br/>
                    = {s_term:.4f} + {a_term:.4f} = <strong>{dropper['final_score']:.4f}</strong>
                  </div>
                  <div class="bfy-meta">Kemiripan kata sinopsis tinggi, tetapi pola trope hanya cocok {dropper['n_matched']}/{dropper['n_query_tags']}.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="bfy-case-box">
                  <div class="bfy-case-label">Contoh Turun Peringkat</div>
                  <div class="bfy-meta">Tidak ada buku di Top-5 SBERT yang turun peringkat pada konfigurasi lambda ini.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    ties = res["tiebreakers"]
    with c_tie:
        if ties:
            tb_a, tb_b = ties[0]
            st.markdown(
                f"""
                <div class="bfy-case-box">
                  <div class="bfy-case-label">Contoh Kasus Tiebreaker</div>
                  <div class="bfy-meta">Dua buku dengan ATO identik ({tb_a['n_matched']}/{tb_a['n_query_tags']} = <strong>{tb_a['ato_score']:.4f}</strong>), peringkatnya dipecah oleh SBERT:</div>
                  <div class="bfy-math">
                    1) #{tb_a['rank_final']} {html.escape(tb_a['title'][:34])}<br/>
                    &nbsp;&nbsp;&nbsp;SBERT = {tb_a['sbert_score']:.4f} &rarr; Skor {tb_a['final_score']:.4f}<br/>
                    2) #{tb_b['rank_final']} {html.escape(tb_b['title'][:34])}<br/>
                    &nbsp;&nbsp;&nbsp;SBERT = {tb_b['sbert_score']:.4f} &rarr; Skor {tb_b['final_score']:.4f}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="bfy-case-box">
                  <div class="bfy-case-label">Contoh Kasus Tiebreaker</div>
                  <div class="bfy-meta">Tidak ditemukan pasangan kandidat dengan skor ATO identik di Top-10 pada kueri ini.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 5. Evaluasi Langsung pada Kueri Aktif
    st.markdown("### Evaluasi Langsung pada Kueri Aktif")
    c_thr, c_note = st.columns([1.2, 2.0])
    with c_thr:
        min_shared = st.slider(
            "Ambang Relevan (min. tag asli sama)",
            min_value=2,
            max_value=8,
            value=5,
            step=1,
            key="eval_min_shared_slider",
        )
    q_eval = eng.compute_query_eval(res, min_shared=min_shared)
    with c_note:
        st.write("")
        if q_eval["ground_truth_available"]:
            st.caption(
                f"K = {q_eval['k']} · Total tag asli kueri: {q_eval['n_query_orig_tags']} · "
                f"Buku relevan di korpus (>= {min_shared} tag sama): **{q_eval['total_relevant_in_corpus']:,}**"
            )
        else:
            st.caption(
                "Sinopsis bebas tidak memiliki label komunitas (ground truth) di katalog, "
                "sehingga metrik yang dapat dihitung langsung adalah Trope Match."
            )

    eval_df = pd.DataFrame(q_eval["rows"])
    if not q_eval["ground_truth_available"]:
        eval_df = eval_df[["Sistem", "Urutan", "Trope Match"]]
    st.dataframe(eval_df, hide_index=True, width="stretch")


def render_latency_tab(eng: BookForYouEngine) -> None:
    st.markdown("### Uji Perbandingan Latensi Langsung (Live vs Pre-computed)")
    st.write(
        "Uji ini mengukur waktu eksekusi nyata pada perangkat ini: menjalankan model fine-tuned BART + SBERT "
        "secara *live* dibandingkan dengan arsitektur *Modular / Pre-computed Lookup*."
    )

    has_cuda = torch.cuda.is_available()
    c1, c2, c3 = st.columns([2.0, 1.0, 1.2])
    with c1:
        preset_map = {f"{p['query_id']} — {p['label']}": p["catalog_idx"] for p in DEMO_PRESETS}
        chosen = st.selectbox("Pilih Buku Kueri untuk Uji Latensi", list(preset_map.keys()), key="lat_preset_sel")
    with c2:
        dev_opts = ["CPU", "GPU (CUDA)"] if has_cuda else ["CPU"]
        dev_choice = st.radio("Perangkat Live", dev_opts, horizontal=True, key="lat_dev_radio")
        dev_arg = "cuda" if dev_choice.startswith("GPU") else "cpu"
    with c3:
        st.write("")
        run_now = st.button("Jalankan Uji Latensi Sekarang", type="primary", width="stretch", key="btn_run_lat")

    if run_now:
        c_idx = preset_map[chosen]
        with st.status(f"Menjalankan pengukuran Live ({dev_choice}) vs Pre-computed Lookup...", expanded=True) as status:
            st.write("1. Memuat model ke memori (warmup)...")
            eng.warm_models(device=dev_arg, include_bart=True, include_sbert=True)
            st.write("2. Menjalankan Live Inference (BART beam=4 + SBERT)...")
            res_live = eng.recommend_catalog(c_idx, lam=0.5, top_k=5, mode="live", device=dev_arg)
            st.write("3. Menjalankan Modular Pre-computed Lookup...")
            res_pre = eng.recommend_catalog(c_idx, lam=0.5, top_k=5, mode="precomputed")
            status.update(label="Pengukuran selesai", state="complete", expanded=False)
        st.session_state["live_latency_test"] = {
            "book": chosen,
            "device": dev_choice,
            "live": res_live["timings_ms"],
            "pre": res_pre["timings_ms"],
        }

    test_res = st.session_state.get("live_latency_test")
    if test_res:
        t_live = test_res["live"]["total_ms"]
        t_pre = max(test_res["pre"]["total_ms"], 0.001)
        speedup = t_live / t_pre
        saving = 100.0 * (1.0 - t_pre / t_live) if t_live > 0 else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"Live Inference ({test_res['device']})", f"{t_live:.1f} ms ({t_live / 1000:.3f} s)")
        k2.metric("Pre-computed Lookup", f"{t_pre:.2f} ms ({t_pre / 1000:.4f} s)")
        k3.metric("Speedup", f"{speedup:.0f}x lebih cepat")
        k4.metric("Penghematan Waktu", f"{saving:.2f}%")

        comp_df = pd.DataFrame(
            [
                {"Tahap": "Stage 1a (Trope)", "Live (ms)": test_res["live"]["stage1a_ms"], "Pre-computed (ms)": test_res["pre"]["stage1a_ms"]},
                {"Tahap": "Stage 1b (SBERT + Retrieval)", "Live (ms)": test_res["live"]["stage1b_ms"], "Pre-computed (ms)": test_res["pre"]["stage1b_ms"]},
                {"Tahap": "Stage 2 (ATO + Fusion)", "Live (ms)": test_res["live"]["stage2_ms"], "Pre-computed (ms)": test_res["pre"]["stage2_ms"]},
                {"Tahap": "Total", "Live (ms)": test_res["live"]["total_ms"], "Pre-computed (ms)": test_res["pre"]["total_ms"]},
            ]
        )
        st.dataframe(comp_df, hide_index=True, width="stretch")

    st.divider()
    st.markdown("### Hasil Benchmark Tersimpan (5 Buku Kueri x 4 Mode Eksekusi)")
    lat_data = load_latency_json()
    if not lat_data:
        st.info("File `results/latency.json` belum ditemukan. Jalankan `python benchmark_latency.py` terlebih dahulu.")
        return

    hw = lat_data.get("hardware", {})
    st.caption(
        f"Diukur pada `{lat_data.get('generated_at')}` · Katalog `{lat_data.get('catalog_size'):,}` buku · "
        f"CPU: `{hw.get('cpu')}` · GPU: `{hw.get('gpu') or 'Tidak ada'}`"
    )

    modes = lat_data.get("modes", [])
    use_log = st.checkbox("Gunakan skala logaritmik pada grafik latensi", value=True, key="lat_log_cb")

    labels = [m["label"] for m in modes]
    totals = [m["mean_total_ms"] for m in modes]
    colors = ["#78716C" if "CPU" in m["label"] else ("#D97706" if "GPU" in m["label"] else "#166534") for m in modes]

    fig = go.Figure(
        go.Bar(
            x=totals,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.2f} ms ({v/1000:.4f} s)" for v in totals],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Berapa Rata-rata Waktu Respon per Mode Eksekusi (ms, lebih kecil lebih baik)?",
        xaxis_title="Rata-rata Latensi Total (ms)",
        xaxis_type="log" if use_log else "linear",
        yaxis={"autorange": "reversed"},
        height=320,
        margin={"l": 20, "r": 110, "t": 50, "b": 40},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAF8F5",
    )
    st.plotly_chart(fig, width="stretch")

    summary_rows = []
    for m in modes:
        summary_rows.append(
            {
                "Mode Eksekusi": m["label"],
                "Stage 1a (ms)": round(m["mean_stage1a_ms"], 2),
                "Stage 1b (ms)": round(m["mean_stage1b_ms"], 2),
                "Stage 2 (ms)": round(m["mean_stage2_ms"], 2),
                "Rata-rata Total (ms)": round(m["mean_total_ms"], 2),
                "Detik": round(m["mean_total_s"], 4),
                "Speedup vs CPU": f"{m['speedup_vs_cpu_live']:.1f}x",
                "Hemat vs CPU": f"{m['reduction_vs_cpu_pct']:.2f}%",
                "Speedup vs GPU": f"{m['speedup_vs_gpu_live']:.1f}x" if m.get("speedup_vs_gpu_live") else "-",
                "Hemat vs GPU": f"{m['reduction_vs_gpu_pct']:.2f}%" if m.get("reduction_vs_gpu_pct") is not None else "-",
            }
        )
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")


def render_evaluation_tab() -> None:
    eval_json, eval_tables = load_eval_artifacts()
    st.markdown("### Evaluasi Offline (500 Kueri Uji, K = 10, Pool = 100)")

    main_df = eval_tables.get("Tabel utama (test)")
    if main_df is not None and not main_df.empty:
        plot_df = main_df.copy()
        plot_df["NDCG_num"] = _to_float_col(plot_df["NDCG@10 [95% CI]"])
        plot_df["MRR_num"] = _to_float_col(plot_df["MRR"])
        plot_df["P10_num"] = _to_float_col(plot_df["P@10"])
        plot_df["Seren_num"] = _to_float_col(plot_df["Serendipity"])

        col_c1, col_c2 = st.columns([1.35, 1.0], gap="medium")
        with col_c1:
            fig = go.Figure()
            for metric_col, label, color in [
                ("NDCG_num", "NDCG@10", "#B45309"),
                ("MRR_num", "MRR", "#1E1B18"),
                ("P10_num", "P@10", "#57534E"),
                ("Seren_num", "Serendipity", "#A8A29E"),
            ]:
                fig.add_trace(go.Bar(name=label, x=plot_df["Sistem"], y=plot_df[metric_col], marker_color=color))
            fig.update_layout(
                barmode="group",
                title="Perbandingan Performa 8 Sistem pada 500 Kueri Uji (K = 10)",
                yaxis_title="Skor Metrik (0 - 1)",
                yaxis_range=[0, 1.0],
                height=370,
                margin={"l": 20, "r": 20, "t": 50, "b": 40},
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FAF8F5",
                legend={"orientation": "h", "y": -0.25},
            )
            st.plotly_chart(fig, width="stretch")

        with col_c2:
            lam_sweep = eval_json.get("lam_sweep", {})
            if lam_sweep:
                xs = [float(k) for k in lam_sweep.keys()]
                ys = [float(v) for v in lam_sweep.values()]
                fig_lam = go.Figure(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines+markers",
                        line={"color": "#B45309", "width": 3},
                        marker={"size": 7, "color": "#1E1B18"},
                    )
                )
                fig_lam.update_layout(
                    title="Pengaruh Bobot lambda terhadap NDCG@10 Validasi",
                    xaxis_title="lambda (1.0 = SBERT-Only, 0.0 = Trope-Only)",
                    yaxis_title="NDCG@10 (500 Kueri Validasi)",
                    yaxis_range=[0.45, 0.82],
                    height=370,
                    margin={"l": 20, "r": 20, "t": 50, "b": 40},
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FAF8F5",
                )
                st.plotly_chart(fig_lam, width="stretch")

        st.dataframe(main_df, hide_index=True, width="stretch")

        with st.expander("Lihat Uji Signifikansi Wilcoxon dan Sensitivitas Ambang Relevansi"):
            wil_df = eval_tables.get("Uji signifikansi (Wilcoxon dua sisi, Hybrid vs sistem lain, NDCG@10)")
            thr_df = eval_tables.get("Ambang relevansi (test, NDCG@10)")
            c_w, c_t = st.columns(2)
            if wil_df is not None:
                c_w.markdown("**Uji Wilcoxon (Hybrid vs Pembanding)**")
                c_w.dataframe(wil_df, hide_index=True, width="stretch")
            if thr_df is not None:
                c_t.markdown("**Sensitivitas Ambang Tag Relevan (5–10 Tag)**")
                c_t.dataframe(thr_df, hide_index=True, width="stretch")

        if EVAL_MD_PATH.exists():
            with st.expander("Lihat laporan mentah lengkap (results/eval.md)"):
                st.markdown(EVAL_MD_PATH.read_text(encoding="utf-8"))
    else:
        st.warning("File `results/eval.md` tidak ditemukan.")

    if EXTRACTION_EVAL_MD_PATH.exists():
        st.divider()
        st.markdown("### Perbandingan Metode Ekstraksi Stage 1A (Paper BART vs 3 Metode Tambahan)")
        st.markdown(EXTRACTION_EVAL_MD_PATH.read_text(encoding="utf-8"))

    st.divider()
    st.markdown("### Evaluasi Manusia (*Human Proofing* — Blind A/B)")

    hp_mode = st.radio(
        "Pilih Tampilan Human Proofing",
        ["Ringkasan & Perbandingan dengan Offline", "Isi Kuesioner Blind A/B (Mode Responden)"],
        horizontal=True,
        key="hp_mode_radio",
    )

    if hp_mode == "Ringkasan & Perbandingan dengan Offline":
        uploaded = st.file_uploader(
            "Unggah file CSV hasil Google Form (opsional, jika tidak memakai data bawaan `results/human_study/responses.csv`)",
            type=["csv"],
            key="hp_csv_uploader",
        )
        df_resp = None
        source_label = str(RESPONSES_CSV_PATH)
        if uploaded is not None:
            df_resp = pd.read_csv(uploaded, encoding="utf-8")
            source_label = uploaded.name
        elif RESPONSES_CSV_PATH.exists():
            try:
                df_resp = pd.read_csv(RESPONSES_CSV_PATH, encoding="utf-8")
            except pd.errors.EmptyDataError:
                df_resp = pd.DataFrame()

        if df_resp is None or df_resp.empty:
            st.info(
                f"Belum ada data responden di `{source_label}`. "
                "Kumpulkan respons nyata dari 10–15 responden melalui mode **Isi Kuesioner Blind A/B (Mode Responden)** di sebelah, "
                "atau gunakan template kuesioner di `results/human_study/kuesioner_blind_ab.md` untuk Google Form lalu unggah ekspor CSV-nya di sini."
            )
            return

        if not ANSWER_KEY_PATH.exists():
            st.error("File `results/human_study/answer_key.json` tidak ditemukan. Jalankan `python generate_human_study.py`.")
            return

        answer_key = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
        summary = summarize_human_responses(df_resp, answer_key, eval_json)
        if summary.get("status") != "ok":
            st.info("File CSV terbaca tetapi belum memiliki baris penilaian yang lengkap.")
            return

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Responden Unik", str(summary["n_respondents"]))
        m2.metric("Relevansi SBERT-Only", f"{summary['sbert_relevance_mean']:.2f} / 5")
        m3.metric("Relevansi BookForYou", f"{summary['bookforyou_relevance_mean']:.2f} / 5", delta=f"{summary['relevance_diff_mean']:+.2f}")
        m4.metric("Explainability Trope", f"{summary['explainability_mean']:.2f} / 5")
        m5.metric("Preferensi BookForYou", f"{summary['bookforyou_win_rate_pct']:.1f}%", delta=f"{summary['bookforyou_wins']}/{summary['bookforyou_wins'] + summary['sbert_wins']} suara")

        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            fig_hp = go.Figure(
                go.Bar(
                    x=["SBERT-Only", "BookForYou"],
                    y=[summary["sbert_relevance_mean"], summary["bookforyou_relevance_mean"]],
                    marker_color=["#78716C", "#B45309"],
                    text=[f"{summary['sbert_relevance_mean']:.2f}", f"{summary['bookforyou_relevance_mean']:.2f}"],
                    textposition="outside",
                )
            )
            fig_hp.update_layout(
                title="Rata-rata Skor Relevansi Cerita Menurut Responden (Likert 1–5)",
                yaxis_range=[0, 5.5],
                height=320,
                margin={"l": 20, "r": 20, "t": 50, "b": 40},
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FAF8F5",
            )
            st.plotly_chart(fig_hp, width="stretch")

        with c_right:
            off = summary.get("offline_comparison") or {}
            comp_rows = [
                {
                    "Dimensi Evaluasi": "Evaluasi Offline — NDCG@10 (500 kueri)",
                    "SBERT-Only": f"{off.get('sbert_ndcg10', 0):.3f}",
                    "BookForYou (Hybrid)": f"{off.get('hybrid_ndcg10', 0):.3f}",
                },
                {
                    "Dimensi Evaluasi": f"Human Proofing — Relevansi Likert ({summary['n_respondents']} resp.)",
                    "SBERT-Only": f"{summary['sbert_relevance_mean']:.2f} ± {summary['sbert_relevance_sd']:.2f}",
                    "BookForYou (Hybrid)": f"{summary['bookforyou_relevance_mean']:.2f} ± {summary['bookforyou_relevance_sd']:.2f}",
                },
                {
                    "Dimensi Evaluasi": "Human Proofing — Preferensi Akhir",
                    "SBERT-Only": f"{summary['sbert_win_rate_pct']:.1f}% ({summary['sbert_wins']})",
                    "BookForYou (Hybrid)": f"{summary['bookforyou_win_rate_pct']:.1f}% ({summary['bookforyou_wins']})",
                },
                {
                    "Dimensi Evaluasi": "Human Proofing — Kejelasan Trope",
                    "SBERT-Only": "-",
                    "BookForYou (Hybrid)": f"{summary['explainability_mean']:.2f} ± {summary['explainability_sd']:.2f}",
                },
            ]
            st.markdown("**Kesesuaian Hasil Offline vs Human Proofing**")
            st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch")
            st.caption(
                f"Wilcoxon p (relevansi) = {summary['wilcoxon_p']} · Binomial p (preferensi) = {summary['binom_p']}"
            )

        st.markdown("**Rincian Penilaian per Buku Kueri**")
        st.dataframe(pd.DataFrame(summary["per_query"]), hide_index=True, width="stretch")

    else:
        if not STUDY_ITEMS_PATH.exists():
            st.error("File `results/human_study/study_items.json` tidak ditemukan. Jalankan `python generate_human_study.py`.")
            return
        study = json.loads(STUDY_ITEMS_PATH.read_text(encoding="utf-8"))
        st.write(
            "Petunjuk: Untuk setiap buku acuan, bandingkan **Daftar A** dan **Daftar B** secara objektif. "
            "Identitas metode kedua daftar disembunyikan (*blind*)."
        )

        with st.form("human_study_form"):
            resp_id = st.text_input("ID / Nama Singkat Responden", placeholder="Contoh: R01 atau Nama Anda")
            answers: list[dict] = []

            for q in study["queries"]:
                qid = q["query_id"]
                st.markdown(f"---\n#### {qid}: {q['title']}")
                st.caption(f"Tema: {q['theme']} · Trope acuan: {', '.join(q['query_tags'])}")
                st.write(q["description_short"])

                ca, cb = st.columns(2, gap="medium")
                with ca:
                    st.markdown("**Daftar A**")
                    for it in q["list_a"]:
                        st.markdown(
                            f"{it['rank']}. **{it['title']}**  \n"
                            f"<small style='color:#6B6258;'>Trope cocok: {html.escape(', '.join(it['matched_tags']) or '-')}</small>",
                            unsafe_allow_html=True,
                        )
                with cb:
                    st.markdown("**Daftar B**")
                    for it in q["list_b"]:
                        st.markdown(
                            f"{it['rank']}. **{it['title']}**  \n"
                            f"<small style='color:#6B6258;'>Trope cocok: {html.escape(', '.join(it['matched_tags']) or '-')}</small>",
                            unsafe_allow_html=True,
                        )

                q1, q2, q3, q4 = st.columns(4)
                rel_a = q1.slider(f"Relevansi Daftar A ({qid})", 1, 5, 3, key=f"hp_ra_{qid}")
                rel_b = q2.slider(f"Relevansi Daftar B ({qid})", 1, 5, 3, key=f"hp_rb_{qid}")
                expl = q3.slider(f"Kejelasan Trope ({qid})", 1, 5, 4, key=f"hp_ex_{qid}")
                pref = q4.radio(f"Pilihan Akhir ({qid})", ["Daftar A", "Daftar B"], horizontal=True, key=f"hp_pr_{qid}")
                answers.append(
                    {
                        "query_id": qid,
                        "relevance_a": rel_a,
                        "relevance_b": rel_b,
                        "explainability": expl,
                        "preference": "A" if pref == "Daftar A" else "B",
                    }
                )

            notes = st.text_input("Catatan Tambahan (Opsional)", placeholder="Tulis catatan singkat mengenai rekomendasi...")
            submitted = st.form_submit_button("Simpan Penilaian Responden", type="primary")

        if submitted:
            rid = resp_id.strip()
            if not rid:
                st.error("Mohon isi ID / Nama Singkat Responden sebelum menyimpan.")
            else:
                RESPONSES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
                write_header = not RESPONSES_CSV_PATH.exists() or RESPONSES_CSV_PATH.stat().st_size == 0
                now_iso = datetime.now().astimezone().isoformat(timespec="seconds")
                with RESPONSES_CSV_PATH.open("a", encoding="utf-8", newline="") as f:
                    writer = csv.writer(f)
                    if write_header:
                        writer.writerow(
                            ["timestamp", "respondent_id", "query_id", "relevance_a", "relevance_b", "explainability", "preference", "notes"]
                        )
                    for ans in answers:
                        writer.writerow(
                            [
                                now_iso,
                                rid,
                                ans["query_id"],
                                ans["relevance_a"],
                                ans["relevance_b"],
                                ans["explainability"],
                                ans["preference"],
                                notes.strip(),
                            ]
                        )
                if ANSWER_KEY_PATH.exists():
                    df_all = pd.read_csv(RESPONSES_CSV_PATH, encoding="utf-8")
                    ak = json.loads(ANSWER_KEY_PATH.read_text(encoding="utf-8"))
                    sm = summarize_human_responses(df_all, ak, eval_json)
                    if sm.get("status") == "ok":
                        write_summary_reports(sm, RESPONSES_CSV_PATH.parent)
                st.success(f"Terima kasih, penilaian untuk responden '{rid}' berhasil disimpan ke {RESPONSES_CSV_PATH.name}.")


def main() -> None:
    eng = get_engine()
    st.markdown(
        f"""
        <div class="bfy-header">
          <h1 class="bfy-title">BookForYou</h1>
          <p class="bfy-sub">
            Rekomendasi buku berbasis kemiripan semantik sinopsis (SBERT) dan tumpang tindih trope (ATO) &middot;
            Katalog <strong>{len(eng.catalog):,}</strong> buku Goodreads &middot; <strong>{len(eng.vocab)}</strong> trope terkurasi
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_demo, tab_lat, tab_eval = st.tabs(
        [
            "Demo & Bedah Perhitungan",
            "Optimasi Latensi",
            "Evaluasi Offline & Human Proofing",
        ]
    )

    with tab_demo:
        render_demo_tab(eng)
    with tab_lat:
        render_latency_tab(eng)
    with tab_eval:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
