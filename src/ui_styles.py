"""Production Red, Black & Ash 3D UI theme and components for Streamlit."""

from __future__ import annotations

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

@keyframes floatOrbSlow {
    0%, 100% { transform: translate3d(0px, 0px, 0px) scale(1); }
    33% { transform: translate3d(26px, -20px, 0px) scale(1.06); }
    66% { transform: translate3d(-18px, 16px, 0px) scale(0.95); }
}

@keyframes fadeSlideUp {
    from {
        opacity: 0;
        transform: perspective(800px) translateY(14px) rotateX(4deg);
    }
    to {
        opacity: 1;
        transform: perspective(800px) translateY(0) rotateX(0deg);
    }
}

@keyframes pulseCrimson {
    0%, 100% {
        box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.6);
        transform: scale(1);
    }
    50% {
        box-shadow: 0 0 0 7px rgba(239, 68, 68, 0);
        transform: scale(1.12);
    }
}

@keyframes rotateCube3D {
    0% { transform: rotateX(-20deg) rotateY(0deg); }
    100% { transform: rotateX(-20deg) rotateY(360deg); }
}

@keyframes shimmerSweep {
    0% { background-position: -200% 0; }
    100% { background-position: 200% 0; }
}

/* Ambient 3D floating Red & Ash orbs */
.ambient-bg {
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    overflow: hidden;
}
.ambient-orb {
    position: absolute;
    border-radius: 50%;
    filter: blur(85px);
    opacity: 0.22;
    animation: floatOrbSlow 16s ease-in-out infinite;
}
.ambient-orb.orb-1 {
    width: 400px;
    height: 400px;
    top: -100px;
    right: 6%;
    background: radial-gradient(circle, #dc2626 0%, transparent 70%);
}
.ambient-orb.orb-2 {
    width: 340px;
    height: 340px;
    bottom: 4%;
    left: 12%;
    background: radial-gradient(circle, #52525b 0%, transparent 70%);
    animation-delay: -6s;
}

/* Main container */
.block-container {
    position: relative;
    z-index: 1;
    padding-top: 1.5rem;
    padding-bottom: 2.5rem;
    max-width: 1080px;
}

/* 3D Perspective Hero Banner (Black / Ash / Crimson) */
.hero-card {
    position: relative;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1.5rem;
    background: linear-gradient(135deg, rgba(220, 38, 38, 0.16) 0%, rgba(24, 24, 27, 0.92) 55%, rgba(9, 9, 11, 0.96) 100%);
    border: 1px solid rgba(220, 38, 38, 0.38);
    border-radius: 18px;
    padding: 1.35rem 1.65rem;
    margin-bottom: 1.25rem;
    backdrop-filter: blur(14px);
    transform-style: preserve-3d;
    transition: transform 0.4s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.4s ease, border-color 0.4s ease;
    box-shadow: 0 16px 38px -12px rgba(0, 0, 0, 0.85), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    animation: fadeSlideUp 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.hero-card:hover {
    transform: perspective(1000px) translateY(-3px) rotateX(1.2deg);
    border-color: rgba(239, 68, 68, 0.65);
    box-shadow: 0 22px 46px -14px rgba(220, 38, 38, 0.28), inset 0 1px 0 rgba(255, 255, 255, 0.1);
}
.hero-content {
    flex: 1;
    min-width: 0;
}
.hero-title {
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0 0 0.3rem 0;
    background: linear-gradient(90deg, #fafafa 0%, #f87171 45%, #a1a1aa 80%, #fafafa 100%);
    background-size: 200% auto;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: shimmerSweep 8s linear infinite;
}
.hero-subtitle {
    font-size: 0.92rem;
    color: #a1a1aa;
    margin: 0 0 0.8rem 0;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.76rem;
    font-weight: 500;
    padding: 0.28rem 0.72rem;
    border-radius: 999px;
    background: rgba(24, 24, 27, 0.85);
    border: 1px solid rgba(113, 113, 122, 0.38);
    color: #d4d4d8;
    transition: transform 0.2s ease, border-color 0.2s ease;
}
.status-badge:hover {
    transform: translateY(-1px);
    border-color: rgba(161, 161, 170, 0.65);
}
.status-badge.crimson {
    border-color: rgba(239, 68, 68, 0.55);
    color: #fca5a5;
}
.live-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #ef4444;
    display: inline-block;
    animation: pulseCrimson 2.2s ease-in-out infinite;
}

/* 3D Rotating Crimson & Ash Cube */
.cube-scene {
    width: 66px;
    height: 66px;
    perspective: 420px;
    flex-shrink: 0;
    margin-right: 0.4rem;
}
.cube-3d {
    width: 100%;
    height: 100%;
    position: relative;
    transform-style: preserve-3d;
    animation: rotateCube3D 14s linear infinite;
}
.cube-scene:hover .cube-3d {
    animation-duration: 4s;
}
.cube-face {
    position: absolute;
    width: 66px;
    height: 66px;
    border: 1.5px solid rgba(239, 68, 68, 0.65);
    background: linear-gradient(135deg, rgba(220, 38, 38, 0.22), rgba(39, 39, 42, 0.42));
    box-shadow: inset 0 0 16px rgba(220, 38, 38, 0.22);
    border-radius: 8px;
    backface-visibility: visible;
}
.face-front  { transform: rotateY(0deg) translateZ(33px); }
.face-back   { transform: rotateY(180deg) translateZ(33px); }
.face-right  { transform: rotateY(90deg) translateZ(33px); }
.face-left   { transform: rotateY(-90deg) translateZ(33px); }
.face-top    { transform: rotateX(90deg) translateZ(33px); }
.face-bottom { transform: rotateX(-90deg) translateZ(33px); }

/* 3D Tilt Citation Cards */
.citation-card {
    background: rgba(24, 24, 27, 0.78);
    border: 1px solid rgba(82, 82, 91, 0.45);
    border-left: 3px solid #dc2626;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    margin-bottom: 0.6rem;
    transform-style: preserve-3d;
    transition: transform 0.3s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.3s ease, border-color 0.3s ease;
    animation: fadeSlideUp 0.4s ease both;
}
.citation-card:hover {
    transform: perspective(800px) translateY(-3px) rotateX(1.5deg) scale(1.006);
    border-color: rgba(239, 68, 68, 0.65);
    box-shadow: 0 12px 24px -10px rgba(220, 38, 38, 0.25);
}
.citation-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.4rem;
}
.citation-title {
    font-weight: 600;
    font-size: 0.85rem;
    color: #f4f4f5;
}
.citation-page {
    font-size: 0.75rem;
    color: #fca5a5;
    font-weight: 500;
}
.citation-body {
    font-size: 0.84rem;
    color: #d4d4d8;
    line-height: 1.5;
    white-space: pre-wrap;
}

/* Smooth chat message entry & button micro-interactions */
[data-testid="stChatMessage"] {
    animation: fadeSlideUp 0.38s cubic-bezier(0.22, 1, 0.36, 1) both;
}

div.stButton > button {
    transition: transform 0.2s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.2s ease !important;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px -6px rgba(220, 38, 38, 0.4);
}

@media (max-width: 768px) {
    .cube-scene { display: none; }
}

/* Hide Streamlit chrome for clean production look */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""


def render_ambient_background() -> str:
    """Return subtle 3D floating Red & Ash ambient orbs."""
    return """
    <div class="ambient-bg">
        <div class="ambient-orb orb-1"></div>
        <div class="ambient-orb orb-2"></div>
    </div>
    """


def render_hero(doc_count: int, chunk_count: int) -> str:
    """Return HTML for the production Red/Black/Ash 3D hero banner."""
    status_text = (
        f"{doc_count} document{'s' if doc_count != 1 else ''} ready · {chunk_count} indexed sections"
        if doc_count > 0
        else "Upload documents in the sidebar to begin"
    )
    return f"""
    <div class="hero-card">
        <div class="hero-content">
            <div class="hero-title">Document Intelligence Assistant</div>
            <div class="hero-subtitle">
                Upload your PDF, Word, Markdown, Text, or CSV files and get instant, cited answers powered by Gemini 3.5.
            </div>
            <div class="badge-row">
                <span class="status-badge crimson"><span class="live-dot"></span>Gemini 3.5 Flash</span>
                <span class="status-badge">Hybrid Search</span>
                <span class="status-badge">{status_text}</span>
            </div>
        </div>
        <div class="cube-scene" title="3D Neural Document Core">
            <div class="cube-3d">
                <div class="cube-face face-front"></div>
                <div class="cube-face face-back"></div>
                <div class="cube-face face-right"></div>
                <div class="cube-face face-left"></div>
                <div class="cube-face face-top"></div>
                <div class="cube-face face-bottom"></div>
            </div>
        </div>
    </div>
    """
