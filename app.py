# Owner: M1 | Builds and launches the multi-tab Gradio 6 application with Paris 2024 design system.
import os
from pathlib import Path

import gradio as gr

import ai_lab
from tabs import tab1_overview, tab2_global, tab3_athletes, tab4_arena
from tabs.filters import build_filters

gr.set_static_paths(paths=[Path("assets")])

PARIS_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.blue,
    secondary_hue=gr.themes.colors.amber,
    neutral_hue=gr.themes.colors.slate,
    font=["Olympic Sans", "sans-serif"],
    font_mono=["ui-monospace", "SFMono-Regular", "monospace"],
).set(
    body_background_fill="#ffffff",
    body_background_fill_dark="#ffffff",
    body_text_color="#111827",
    body_text_color_dark="#111827",
    body_text_color_subdued="#4b5563",
    body_text_color_subdued_dark="#4b5563",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#ffffff",
    background_fill_secondary="#f4f5f7",
    background_fill_secondary_dark="#f4f5f7",
    block_background_fill="#ffffff",
    block_background_fill_dark="#ffffff",
    block_border_color="#e5e7eb",
    block_border_color_dark="#e5e7eb",
    block_border_width="1px",
    block_radius="14px",
    container_radius="14px",
    border_color_primary="#e5e7eb",
    border_color_primary_dark="#e5e7eb",
    border_color_accent="#0081c8",
    border_color_accent_dark="#0081c8",
    color_accent="#0081c8",
    input_background_fill="#ffffff",
    input_background_fill_dark="#ffffff",
    input_border_color="#d1d5db",
    input_border_color_dark="#d1d5db",
    input_radius="10px",
    button_primary_background_fill="#0081c8",
    button_primary_background_fill_dark="#0081c8",
    button_primary_background_fill_hover="#006aa6",
    button_primary_background_fill_hover_dark="#006aa6",
    button_primary_text_color="#ffffff",
    button_primary_text_color_dark="#ffffff",
    button_large_radius="9999px",
    button_medium_radius="9999px",
    button_small_radius="9999px",
)

PARIS_CSS = """
@font-face {
    font-family: 'Olympic Headline';
    src: url('/gradio_api/file=assets/fonts/olympicHeadlineRegular.woff2') format('woff2');
    font-weight: 400;
    font-style: normal;
    font-display: swap;
}
@font-face {
    font-family: 'Olympic Sans';
    src: url('/gradio_api/file=assets/fonts/olympicSans.woff2') format('woff2');
    font-weight: 400;
    font-style: normal;
    font-display: swap;
}
@font-face {
    font-family: 'Olympic Sans';
    src: url('/gradio_api/file=assets/fonts/olympicSansBold.woff2') format('woff2');
    font-weight: 700;
    font-style: normal;
    font-display: swap;
}

body, .gradio-container {
    background-color: #ffffff !important;
    color: #111827 !important;
    font-family: 'Olympic Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container .main {
    max-width: 1280px !important;
    margin: 0 auto !important;
    padding: 18px 24px 32px 24px !important;
}

/* Sidebar with Paris 2024 illustration + navy gradient overlay */
#paris-sidebar {
    background:
        linear-gradient(180deg, rgba(10, 18, 36, 0.74) 0%, rgba(12, 22, 44, 0.86) 52%, rgba(8, 13, 26, 0.96) 100%),
        url('/gradio_api/file=assets/img/wganxha7is1rwzqw9qs7.jpg') center center / cover no-repeat !important;
    border-right: 1px solid rgba(214, 194, 120, 0.35) !important;
    color: #f8fafc !important;
}
#paris-sidebar .sidebar-content,
#paris-sidebar .form,
#paris-sidebar .wrap:not(:has(.wrap-inner)) {
    background: transparent !important;
    border-color: transparent !important;
}
#paris-sidebar .block {
    background: rgba(15, 23, 42, 0.84) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 14px !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25) !important;
    overflow: visible !important;
}
#paris-sidebar .block:focus-within {
    z-index: 50 !important;
}
#paris-sidebar .block.paris-sidebar-header-block {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#paris-sidebar [data-testid="block-label"],
#paris-sidebar label[data-testid="block-label"] span,
#paris-sidebar .label-wrap span {
    color: #f1f5f9 !important;
    font-family: 'Olympic Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
#paris-sidebar [data-testid="block-info"],
#paris-sidebar .info,
#paris-sidebar span.info {
    color: #cbd5e1 !important;
    opacity: 0.95 !important;
}
#paris-sidebar .wrap:has(.wrap-inner) {
    background: #ffffff !important;
    border: 1px solid #d1d5db !important;
    border-radius: 10px !important;
    color: #111827 !important;
}
#paris-sidebar .wrap-inner,
#paris-sidebar .secondary-wrap,
#paris-sidebar input {
    background: transparent !important;
    color: #111827 !important;
}
#paris-sidebar .icon-wrap,
#paris-sidebar .remove-all {
    color: #374151 !important;
}
#paris-sidebar .token {
    background: #eff6ff !important;
    border: 1px solid #93c5fd !important;
    color: #111827 !important;
}
#paris-sidebar .token span {
    color: #111827 !important;
}
#paris-sidebar .options,
.options {
    background: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #d1d5db !important;
    border-radius: 12px !important;
    box-shadow: 0 12px 28px rgba(15, 23, 42, 0.28) !important;
    z-index: 9999 !important;
}
#paris-sidebar .option-list,
.option-list {
    background: #ffffff !important;
    color: #111827 !important;
}
#paris-sidebar .option-list .item,
.option-list .item,
[data-testid="dropdown-option"],
[data-testid="dropdown-option"] span {
    color: #111827 !important;
    background: #ffffff !important;
}
#paris-sidebar .option-list .item:hover,
#paris-sidebar .option-list .item.active,
.option-list .item:hover,
.option-list .item.active,
[data-testid="dropdown-option"]:hover {
    background: #eff6ff !important;
    color: #0081c8 !important;
}
#paris-sidebar .option-list .item:hover span,
#paris-sidebar .option-list .item.active span,
[data-testid="dropdown-option"]:hover span {
    color: #0081c8 !important;
}
#paris-sidebar [data-testid="checkbox-group"] label,
#paris-sidebar fieldset label,
#paris-sidebar .wrap label {
    background: rgba(255, 255, 255, 0.14) !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 10px !important;
    color: #ffffff !important;
    transition: all 0.15s ease;
}
#paris-sidebar [data-testid="checkbox-group"] label span,
#paris-sidebar fieldset label span,
#paris-sidebar .wrap label span {
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    text-transform: none !important;
    letter-spacing: normal !important;
}
#paris-sidebar [data-testid="checkbox-group"] label:hover,
#paris-sidebar fieldset label:hover,
#paris-sidebar .wrap label:hover {
    background: rgba(255, 255, 255, 0.22) !important;
    border-color: rgba(214, 194, 120, 0.75) !important;
}
#paris-sidebar [data-testid="checkbox-group"] label.selected,
#paris-sidebar fieldset label.selected,
#paris-sidebar .wrap label.selected {
    background: rgba(214, 194, 120, 0.30) !important;
    border-color: #d6c278 !important;
}
#reset-filters-btn,
button#reset-filters-btn {
    background: rgba(214, 194, 120, 0.22) !important;
    border: 1px solid rgba(214, 194, 120, 0.75) !important;
    color: #fef3c7 !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    border-radius: 9999px !important;
}
#reset-filters-btn *,
button#reset-filters-btn * {
    color: #fef3c7 !important;
}
#reset-filters-btn:hover,
button#reset-filters-btn:hover {
    background: rgba(214, 194, 120, 0.36) !important;
    color: #ffffff !important;
}

.paris-sidebar-brand {
    padding: 4px 2px 10px 2px;
}
.paris-sidebar-kicker {
    font-family: 'Olympic Sans', sans-serif;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #d6c278;
}
.paris-sidebar-title {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 24px;
    line-height: 1.05;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #ffffff;
    margin: 4px 0 4px 0;
}
.paris-sidebar-sub {
    font-size: 12px;
    color: #cbd5e1;
    line-height: 1.35;
}

/* Hero Banner */
.paris-hero-wrap {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
.paris-hero {
    position: relative;
    border-radius: 18px;
    overflow: hidden;
    min-height: 205px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 20px 28px 24px 28px;
    background:
        linear-gradient(180deg, rgba(11, 18, 34, 0.18) 0%, rgba(11, 18, 34, 0.52) 52%, rgba(11, 18, 34, 0.92) 100%),
        url('/gradio_api/file=assets/img/wganxha7is1rwzqw9qs7.jpg') center 36% / cover no-repeat;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.14);
}
.paris-hero-top {
    display: flex;
    align-items: center;
    justify-content: flex-start;
    gap: 12px;
}
.paris-hero-title {
    font-family: 'Olympic Headline', sans-serif !important;
    font-size: clamp(28px, 4vw, 44px) !important;
    line-height: 1.0 !important;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: #ffffff !important;
    margin: 28px 0 6px 0 !important;
    text-shadow: 0 2px 14px rgba(0, 0, 0, 0.45);
}
.paris-hero-meta {
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #e2e8f0;
}
.paris-hero-meta span {
    color: #d6c278;
    margin: 0 8px;
}

/* Pill Tabs matching Olympics.com navigation */
#paris-main-tabs .tab-nav,
#paris-ailab-tabs .tab-nav {
    border-bottom: none !important;
    gap: 8px !important;
    flex-wrap: wrap !important;
    padding: 6px 0 14px 0 !important;
    background: transparent !important;
}
#paris-main-tabs .tab-nav button,
#paris-ailab-tabs .tab-nav button {
    border-radius: 9999px !important;
    padding: 8px 18px !important;
    font-family: 'Olympic Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 13px !important;
    border: 1px solid #d1d5db !important;
    background: #ffffff !important;
    color: #111827 !important;
    transition: all 0.15s ease;
    margin-bottom: 0 !important;
}
#paris-main-tabs .tab-nav button:hover,
#paris-ailab-tabs .tab-nav button:hover {
    border-color: #111827 !important;
    background: #f3f4f6 !important;
}
#paris-main-tabs .tab-nav button.selected,
#paris-ailab-tabs .tab-nav button.selected {
    background: #111827 !important;
    color: #ffffff !important;
    border-color: #111827 !important;
}
#paris-main-tabs .tab-nav button::after,
#paris-ailab-tabs .tab-nav button::after {
    display: none !important;
}
#paris-main-tabs .tabitem,
#paris-ailab-tabs .tabitem {
    border: none !important;
    padding: 4px 0 0 0 !important;
    background: transparent !important;
}

/* Section Headers & Cards */
.paris-section-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    margin: 6px 0 14px 0;
}
.paris-section-title {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 26px;
    line-height: 1.05;
    letter-spacing: 0.025em;
    text-transform: uppercase;
    color: #111827;
    margin: 0;
}
.paris-section-tag {
    font-size: 12px;
    font-weight: 700;
    color: #4b5563;
    background: #f3f4f6;
    border: 1px solid #e5e7eb;
    border-radius: 9999px;
    padding: 4px 12px;
}

/* By The Numbers 5-Card Olympic Ring KPI Grid */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}
.kpi-card {
    position: relative;
    overflow: hidden;
    border-radius: 14px;
    padding: 16px 18px;
    color: #ffffff !important;
    min-height: 92px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
}
.kpi-card,
.kpi-card .kpi-label,
.kpi-card .kpi-value,
.kpi-card .kpi-watermark {
    color: #ffffff !important;
}
.kpi-blue  { background: #0081c8; }
.kpi-gold  { background: #e69d00; }
.kpi-black { background: #18181b; }
.kpi-green { background: #00a651; }
.kpi-red   { background: #ee334e; }
.kpi-label {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    opacity: 0.92;
}
.kpi-value {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 36px;
    line-height: 1.0;
    letter-spacing: 0.02em;
    margin-top: 6px;
}
.kpi-watermark {
    position: absolute;
    right: -6px;
    bottom: -10px;
    font-family: 'Olympic Headline', sans-serif;
    font-size: 56px;
    opacity: 0.16;
    pointer-events: none;
    line-height: 1;
}

/* Dark Navy Medals & Sport Band */
.navy-band {
    background: linear-gradient(135deg, #121d33 0%, #1a2a47 100%);
    border-radius: 18px;
    padding: 22px;
    color: #ffffff !important;
    margin-bottom: 16px;
}
.navy-band-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 20px;
}
@media (max-width: 900px) {
    .navy-band-grid { grid-template-columns: 1fr; }
}
.navy-col-title {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 22px;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    color: #ffffff !important;
    margin: 0 0 12px 0;
}
.medal-table-row {
    display: grid;
    grid-template-columns: 28px 1fr 44px 44px 44px 52px;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.09);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 10px;
    padding: 9px 12px;
    margin-bottom: 8px;
    font-size: 13px;
    color: #f8fafc !important;
}
.medal-table-row span,
.medal-table-row strong {
    color: #f8fafc !important;
}
.medal-table-head {
    background: transparent !important;
    border: none !important;
    color: #cbd5e1 !important;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    padding: 0 12px 6px 12px;
    margin-bottom: 4px;
}
.medal-table-head span {
    color: #cbd5e1 !important;
}
.medal-dot {
    display: inline-block;
    width: 14px;
    height: 14px;
    border-radius: 9999px;
    vertical-align: middle;
}
.dot-gold   { background: #d4af37; }
.dot-silver { background: #c0c6d0; }
.dot-bronze { background: #cd7f32; }
.sport-pill-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: #ffffff;
    color: #111827 !important;
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 8px;
    font-size: 13px;
    font-weight: 700;
}
.sport-pill-item span {
    color: #111827 !important;
}
.sport-pill-item .sport-pill-count {
    font-size: 12px;
    color: #0081c8 !important;
    background: #eff6ff;
    padding: 2px 9px;
    border-radius: 9999px;
}

/* White Editorial Cards */
.paris-card {
    background: #ffffff;
    border: 1px solid #e5e7eb;
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.paris-card .block {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
.paris-card-kicker {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0081c8;
    background: #eff6ff;
    padding: 4px 10px;
    border-radius: 9999px;
    margin-bottom: 10px;
}
.paris-card-gold-kicker {
    color: #8a6d1b;
    background: #fef9e7;
    border: 1px solid #eadba5;
}
.paris-card h3 {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 22px;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: #111827;
    margin: 0 0 8px 0;
}
.paris-card p {
    color: #4b5563;
    font-size: 14px;
    line-height: 1.5;
    margin: 0;
}
.paris-stat-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 14px;
}
.paris-stat-chip {
    background: #f4f5f7;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 8px 14px;
    font-size: 13px;
    color: #111827;
}
.paris-stat-chip strong {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 20px;
    letter-spacing: 0.02em;
    margin-right: 6px;
}

/* Footer */
.paris-footer-wrap {
    border: none !important;
    padding: 0 !important;
    background: transparent !important;
    margin-top: 20px !important;
}
.paris-footer {
    background: #0b0b0c;
    color: #d1d5db !important;
    border-radius: 16px;
    padding: 18px 24px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    font-size: 12px;
}
.paris-footer div,
.paris-footer span {
    color: #d1d5db !important;
}
.paris-footer strong {
    color: #ffffff !important;
    font-family: 'Olympic Headline', sans-serif;
    font-size: 16px;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

/* AI Lab Form Groups, Result Cards & Feedback */
.ailab-section-group {
    border: 1px solid #e5e7eb !important;
    border-radius: 14px !important;
    padding: 14px 18px 16px 18px !important;
    background: #ffffff !important;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
    margin-top: 8px !important;
}
.ailab-section-group .block,
.ailab-section-group .form,
.ailab-section-group .styler {
    border: none !important;
    box-shadow: none !important;
    background: transparent !important;
}
.ailab-section-group > .block {
    padding: 0 !important;
}
.ailab-section-title {
    font-family: 'Olympic Sans', sans-serif;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0081c8;
    margin-bottom: 4px;
}
#paris-ailab-tabs input[type="number"] {
    border: 1px solid #d1d5db !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
    background: #ffffff !important;
    color: #111827 !important;
}
#paris-ailab-tabs .ailab-section-group .wrap:has(.wrap-inner),
#paris-ailab-tabs .ailab-section-group fieldset .wrap {
    border: 1px solid #d1d5db !important;
    border-radius: 10px !important;
}
.m2-result-card .m2-cluster-title {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 30px;
    line-height: 1.05;
    letter-spacing: 0.02em;
    text-transform: uppercase;
    color: #111827;
    margin: 2px 0 8px 0;
}
.m2-fit-note {
    font-size: 13px !important;
    color: #4b5563 !important;
}
.m2-sponsor-heading {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #4b5563;
    margin: 18px 0 10px 0;
}
.m2-sponsor-list {
    display: flex;
    flex-direction: column;
    gap: 10px;
}
.m2-sponsor-item {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 16px;
    background: #f9fafb;
    border: 1px solid #e5e7eb;
    border-radius: 12px;
}
.m2-sponsor-main {
    display: flex;
    align-items: center;
    gap: 12px;
}
.m2-sponsor-rank {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 20px;
    color: #0081c8;
    min-width: 26px;
}
.m2-sponsor-name {
    font-family: 'Olympic Headline', sans-serif;
    font-size: 22px;
    line-height: 1.05;
    letter-spacing: 0.02em;
    color: #111827;
}
.m2-sponsor-meta {
    font-size: 13px;
    color: #4b5563;
    margin-top: 2px;
}
.m2-sponsor-score {
    text-align: right;
    min-width: 64px;
}
.m2-sponsor-score strong {
    display: block;
    font-family: 'Olympic Headline', sans-serif;
    font-size: 26px;
    line-height: 1.0;
    color: #0081c8;
}
.m2-sponsor-score span {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    color: #6b7280;
}
.m2-empty-match {
    margin-top: 14px;
    padding: 12px 14px;
    background: #fef9e7;
    border: 1px solid #eadba5;
    border-radius: 10px;
    font-size: 14px;
    color: #8a6d1b;
}
.m2-disclaimer {
    margin-top: 12px !important;
    font-size: 12px !important;
    color: #6b7280 !important;
    font-style: italic;
}
.ailab-feedback-row {
    align-items: center !important;
    gap: 10px !important;
    margin-top: 8px !important;
}
.ailab-feedback-status p {
    margin: 0 !important;
    font-size: 13px;
    color: #4b5563;
}
"""

_OLYMPIC_RINGS_SVG = """
<svg width="58" height="27" viewBox="0 0 116 54" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <circle cx="20" cy="20" r="15" stroke="#FFFFFF" stroke-width="3.8"/>
  <circle cx="58" cy="20" r="15" stroke="#FFFFFF" stroke-width="3.8"/>
  <circle cx="96" cy="20" r="15" stroke="#FFFFFF" stroke-width="3.8"/>
  <circle cx="39" cy="34" r="15" stroke="#FFFFFF" stroke-width="3.8"/>
  <circle cx="77" cy="34" r="15" stroke="#FFFFFF" stroke-width="3.8"/>
</svg>
"""

_HERO_HTML = f"""
<div class="paris-hero">
  <div class="paris-hero-top">
    {_OLYMPIC_RINGS_SVG}
  </div>
  <div>
    <h1 class="paris-hero-title">Olympic Games Paris 2024</h1>
    <div class="paris-hero-meta">26 July – 11 August 2024 <span>·</span> Analytics &amp; AI Lab</div>
  </div>
</div>
"""

_FOOTER_HTML = f"""
<div class="paris-footer">
  <div style="display:flex;align-items:center;gap:14px;">
    {_OLYMPIC_RINGS_SVG}
    <div>
      <strong>Paris 2024 Analytics &amp; AI Lab</strong><br/>
      <span>Kaggle piterfm/paris-2024-olympic-summer-games · Paris 2024 competition sites (data.gouv.fr, Licence Ouverte 2.0)</span>
    </div>
  </div>
  <div>W&amp;B Lineage &amp; Monitoring · Gradio 6</div>
</div>
"""

with gr.Blocks(title="Paris 2024 Olympics Analytics & AI Lab") as demo:
    filters = build_filters()
    gr.HTML(_HERO_HTML, elem_classes=["paris-hero-wrap"])
    with gr.Tabs(elem_id="paris-main-tabs"):
        with gr.Tab("Overview"):
            tab1_overview.build(filters)
        with gr.Tab("Global"):
            tab2_global.build(filters)
        with gr.Tab("Athletes"):
            tab3_athletes.build(filters)
        with gr.Tab("Arena"):
            tab4_arena.build(filters)
        with gr.Tab("AI Lab"):
            with gr.Tabs(elem_id="paris-ailab-tabs"):
                for module in ai_lab.MODULES:
                    with gr.Tab(module.TITLE):
                        module.build_tab()
    gr.HTML(_FOOTER_HTML, elem_classes=["paris-footer-wrap"])


if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", 7860)),
        theme=PARIS_THEME,
        css=PARIS_CSS,
        js="() => { document.documentElement.classList.remove('dark'); document.body.classList.remove('dark'); }",
        allowed_paths=["assets"],
        footer_links=["gradio"],
    )
