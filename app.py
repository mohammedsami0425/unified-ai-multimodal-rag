"""SAM SCM — Sam's dedicated Supply Chain Management AI bot.

Cozy cream/amber/deep-teal interface (deliberately unlike the dark
generic AI dashboards), clear navigation, SCM-only tools. Calculators,
Incoterms and the Polish trainer are pure local maths/data — they work
with zero API quota. AI tools stream via Groq (default if keyed) with
Gemini quota fall-through across models.
"""

import random

import streamlit as st
from PIL import Image

from modules import config, doc_processor, scm_calc, scm_data, tools, video_processor
from modules.config import get_google_api_key
from modules.providers import available_providers, default_provider, provider_status

st.set_page_config(page_title="SAM SCM — Supply Chain AI", layout="wide", page_icon="📦")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@600;800&family=Nunito+Sans:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Nunito Sans', sans-serif; }
.stApp { background:
  radial-gradient(900px 480px at 12% -8%, #FBE3B9 0%, transparent 60%),
  radial-gradient(900px 520px at 95% 0%, #CDE8DF 0%, transparent 55%),
  linear-gradient(180deg, #FFF8EC 0%, #FDF1DC 100%); color:#26332E; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1rem; max-width: 1240px; }
section[data-testid="stSidebar"] { background: #0E4F45; }
section[data-testid="stSidebar"] * { color: #FDF3E0 !important; }
section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
  background:#0A3D35 !important; border-color:#1B6B5D !important; border-radius:12px !important; }
section[data-testid="stSidebar"] .stCaption { color:#A9CFC4 !important; }
section[data-testid="stSidebar"] div[data-testid="stButton"] > button {
  background:rgba(255,248,236,.08); border:1.5px solid rgba(255,248,236,.22);
  color:#FDF3E0; min-height:46px; padding:9px 14px; box-shadow:none; border-radius:14px; }
section[data-testid="stSidebar"] div[data-testid="stButton"] > button:hover {
  background:rgba(245,181,68,.2); border-color:#F5B544; color:#FFF8EC; transform:none; }
section[data-testid="stSidebar"] div[data-testid="stButton"] > button p { color:#FDF3E0 !important; }
.hero { background: linear-gradient(125deg, #0E4F45 0%, #14685A 58%, #1B7A66 100%);
  border-radius:28px; padding:30px 36px; box-shadow:0 16px 40px rgba(14,79,69,.28);
  margin-bottom:16px; position:relative; overflow:hidden; }
.hero:after { content:"📦"; position:absolute; right:26px; top:8px; font-size:5.2rem; opacity:.16; }
.hero .eyebrow { display:inline-block; background:#F5B544; color:#4A2E05; font-weight:800;
  font-size:.72rem; letter-spacing:.14em; padding:4px 14px; border-radius:999px; text-transform:uppercase; }
.hero h1 { font-family:'Fraunces', serif; font-size:2.7rem; font-weight:800; margin:.3rem 0 .15rem; color:#FFF8EC; }
.hero h1 .hl { color:#F5B544; }
.hero p { color:#D8EDE4; margin:0; font-size:1.03rem; max-width:760px; }
.pill { display:inline-block; border:1px solid rgba(255,248,236,.4); background:rgba(255,248,236,.12);
  color:#FFF3DA; border-radius:999px; padding:3px 13px; font-size:.79rem; margin:12px 6px 0 0; font-weight:700; }
.pill b { color:#F5B544; }
.navrow div[data-testid="stButton"] > button { min-height:44px !important; border-radius:999px !important;
  text-align:center !important; font-size:.92rem; padding:8px 10px !important; }
div[data-testid="stButton"] > button { width:100%; text-align:left; background:#FFFDF7; color:#26332E;
  border:1.5px solid #EBD9B8; border-radius:20px; padding:16px 18px; font-weight:800; line-height:1.4;
  box-shadow:0 4px 14px rgba(122,84,20,.08); transition:all .15s ease; min-height:92px; }
div[data-testid="stButton"] > button p { white-space:pre-line; overflow:visible; text-overflow:clip; }
div[data-testid="stButton"] > button:hover { border-color:#F5B544; transform:translateY(-2px);
  box-shadow:0 12px 26px rgba(122,84,20,.16); color:#0E4F45; }
div[data-testid="stButton"] > button[kind="primary"] { background:linear-gradient(120deg,#F5B544,#F8C96B);
  color:#4A2E05; border-color:#E8A62E; }
.card { background:#FFFDF7; border:1.5px solid #F0E0C0; border-radius:22px; padding:22px 24px;
  box-shadow:0 8px 24px rgba(122,84,20,.09); margin-bottom:14px; }
.card h3 { margin-top:0; color:#0E4F45; font-family:'Fraunces', serif; }
div[data-testid="stChatMessage"] { background:#FFFDF7; border:1.5px solid #F0E0C0;
  border-radius:20px; box-shadow:0 4px 14px rgba(122,84,20,.07); }
.stTextInput input, .stTextArea textarea, .stNumberInput input,
div[data-baseweb="select"] > div { background:#FFFDF7 !important; color:#26332E !important;
  border-color:#E3CFA3 !important; border-radius:14px !important; }
div[data-testid="stFileUploader"] { background:#FFFDF7; border:2px dashed #E8C98A;
  border-radius:20px; padding:10px; }
div[data-testid="stDownloadButton"] > button { background:#0E4F45; color:#FFF8EC; font-weight:800;
  border:none; border-radius:14px; }
div[data-testid="stMetric"] { background:#FFFDF7; border:1.5px solid #F0E0C0; border-radius:18px;
  padding:14px 16px; box-shadow:0 4px 14px rgba(122,84,20,.07); }
div[data-testid="stMetric"] label { color:#7A6A4A !important; font-weight:800; }
.mode-title { font-family:'Fraunces', serif; font-size:1.85rem; font-weight:800; color:#0E4F45; margin:.3rem 0 0; }
.mode-sub { color:#7A6A4A; margin-bottom:14px; font-size:1rem; }
.section-label { font-weight:800; letter-spacing:.1em; text-transform:uppercase; font-size:.74rem;
  color:#B07D2B; margin:18px 0 8px; }
div[data-testid="stExpander"] { background:#FFFDF7; border:1.5px solid #F0E0C0; border-radius:18px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# Navigation: (section, mode, card description)
NAV = [
    ("Ask & Learn", "💬 SCM Chat", "Supply chain expert\ninventory → S&OP → SAP"),
    ("Ask & Learn", "📝 Notes Forge", "SCM notes, flashcards\ncheat sheets"),
    ("Ask & Learn", "🇵🇱 Polish SCM Trainer", "Vocabulary + quiz\nfor Poland move"),
    ("Calculate", "🧮 Inventory Calculators", "EOQ · safety stock · ROP\nABC — zero quota"),
    ("Calculate", "🚢 Incoterms Explorer", "2020 rules compared\nwho pays, who risks"),
    ("Work", "📄 Document Brain", "POs, SOPs, contracts\nQ&A with citations"),
    ("Work", "✉️ Email & Resume", "SCM-polished emails\n& resume bullets"),
    ("Work", "▶️ YouTube Brain", "SCM videos → summary\n+ Q&A"),
    ("Career", "🎯 SCM Interview Prep", "Mock Q&A · cases\nJD decode"),
    ("Career", "🖼️ Image Lab", "Labels, invoices\nOCR · translate"),
]
MODE_NAMES = [n[1] for n in NAV]
SECTIONS = list(dict.fromkeys(n[0] for n in NAV))

if "mode" not in st.session_state:
    st.session_state.mode = MODE_NAMES[0]
if "chat" not in st.session_state:
    st.session_state.chat = []
if "outputs" not in st.session_state:
    st.session_state.outputs = []

status = provider_status()
providers = available_providers()

for _mode in ("fast", "quality"):
    config.set_resolved_model(_mode, st.session_state.get(f"resolved_model_{_mode}"))
if not st.session_state.get("warmup_started"):
    st.session_state.warmup_started = True
    config.warm_up_discovery(get_google_api_key())


def go(mode_name):
    st.session_state.mode = mode_name
    st.session_state.home = False
    st.rerun()


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 📦 SAM SCM")
    st.caption("The supply chain bot — built for Sam's SCM mission.")
    for section in SECTIONS:
        st.markdown(f"**{section}**")
        for sec, name, _desc in NAV:
            if sec == section and st.button(
                    ("● " if st.session_state.mode == name else "○ ") + name,
                    key=f"side_{name}"):
                go(name)
    st.divider()
    provider = st.selectbox(
        "AI engine", providers,
        index=providers.index(default_provider()) if default_provider() in providers else 0,
    )
    for name, ok in status.items():
        st.caption(f"{'🟢' if ok else '⚪'} {name}" + ("" if ok else " — add key in Secrets"))
    st.caption("🧮 Calculators, Incoterms & Polish trainer need no key at all.")
    st.divider()
    if st.session_state.outputs:
        md = "\n\n---\n\n".join(f"## {o['title']}\n\n{o['body']}" for o in st.session_state.outputs)
        st.download_button("⬇️ Download session (.md)", md, file_name="sam-scm-session.md")
    if st.button("🧹 Clear session"):
        st.session_state.chat, st.session_state.outputs = [], []
        st.rerun()

# ---------- Hero + top navigation ----------
engine_pills = "".join(
    f'<span class="pill">{name}: <b>{"live" if ok else "off"}</b></span>'
    for name, ok in status.items()
)
st.markdown(
    f"""<div class="hero"><span class="eyebrow">Dedicated Supply Chain AI</span>
    <h1>SAM <span class="hl">SCM</span></h1>
    <p>Not another generic chatbot — one cozy home for inventory, procurement,
    logistics, warehousing, S&amp;OP, Incoterms, SAP and your Poland move.
    Calculators always work, even when AI quota doesn't.</p>
    {engine_pills}<span class="pill">🧮 Calculators: <b>always on</b></span></div>""",
    unsafe_allow_html=True,
)
if not any(status.values()):
    st.warning("No AI key yet — add GROQ_API_KEY (fastest, free) or GOOGLE_API_KEY in Streamlit Secrets. Calculators, Incoterms and Polish trainer below work right now without any key.")

st.markdown('<div class="navrow">', unsafe_allow_html=True)
nav_cols = st.columns(len(SECTIONS) + 1)
if nav_cols[0].button("🏠 Home", key="nav_home",
                      type="primary" if st.session_state.get("home") else "secondary"):
    st.session_state.home = True
    st.rerun()
for i, section in enumerate(SECTIONS):
    first_mode = next(n[1] for n in NAV if n[0] == section)
    active = (not st.session_state.get("home")
              and next(n[0] for n in NAV if n[1] == st.session_state.mode) == section)
    if nav_cols[i + 1].button(section, key=f"nav_{section}",
                              type="primary" if active else "secondary"):
        st.session_state.home = False
        go(first_mode)
st.markdown("</div>", unsafe_allow_html=True)

mode = st.session_state.mode
home = st.session_state.get("home", True)


def remember(title, body):
    st.session_state.outputs.append({"title": title, "body": body})


def show_result(title, body):
    st.markdown(body)
    remember(title, body)
    st.download_button("⬇️ Download as markdown", f"# {title}\n\n{body}",
                       file_name="sam-scm-output.md",
                       key=f"dl_{len(st.session_state.outputs)}")


def ai_explain(calc_name, inputs, results):
    if any(status.values()) and st.button(f"🤖 Explain this {calc_name} result",
                                           key=f"explain_{calc_name}"):
        with st.spinner("Explaining…"):
            st.markdown(tools.explain_calculation(calc_name, inputs, results, provider))

# ---------- Home ----------
if home:
    for section in SECTIONS:
        st.markdown(f'<div class="section-label">{section}</div>', unsafe_allow_html=True)
        cards = [n for n in NAV if n[0] == section]
        cols = st.columns(3)
        for i, (_sec, name, desc) in enumerate(cards):
            with cols[i % 3]:
                if st.button(f"{name}\n{desc}", key=f"card_{name}"):
                    st.session_state.home = False
                    go(name)
    st.markdown('<div class="section-label">Try asking</div>', unsafe_allow_html=True)
    qcols = st.columns(2)
    for i, q in enumerate(scm_data.SUGGESTED_QUESTIONS):
        with qcols[i % 2]:
            if st.button(f"💡 {q}", key=f"suggest_{i}"):
                st.session_state.home = False
                st.session_state.pending_question = q
                go("💬 SCM Chat")
    st.stop()

st.markdown(f'<div class="mode-title">{mode}</div>', unsafe_allow_html=True)

# ---------- SCM Chat ----------
if mode == "💬 SCM Chat":
    st.markdown('<div class="mode-sub">Your supply chain expert — inventory, procurement, logistics, warehousing, S&OP, Incoterms, HS codes, SAP MM/SD, Poland/EU.</div>', unsafe_allow_html=True)
    topic = st.selectbox("Focus topic (optional)", [""] + scm_data.SCM_TOPICS)
    for msg in st.session_state.chat:
        with st.chat_message("user" if msg["role"] == "user" else "assistant",
                             avatar="🧑" if msg["role"] == "user" else "📦"):
            st.markdown(msg["content"])
    question = st.chat_input("Ask about supply chain…") or st.session_state.pop("pending_question", None)
    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="📦"):
            reply = st.write_stream(
                tools.scm_chat_stream(st.session_state.chat[:-1], question, provider, topic))
        for _m in ("fast", "quality"):
            _r = config.get_resolved_model(_m)
            if _r:
                st.session_state[f"resolved_model_{_m}"] = _r
        st.session_state.chat.append({"role": "assistant", "content": reply})
        remember(f"SCM Chat: {question[:60]}", reply)

# ---------- Inventory Calculators ----------
elif mode == "🧮 Inventory Calculators":
    st.markdown('<div class="mode-sub">Real formulas, instant answers — no AI, no quota, ever. Pick a calculator:</div>', unsafe_allow_html=True)
    calc = st.selectbox("Calculator", [
        "EOQ — Economic Order Quantity", "Safety Stock", "Reorder Point",
        "Days of Supply & Turns", "ABC Classification", "Landed Cost",
        "Fill Rate & OTIF"])
    try:
        if calc.startswith("EOQ"):
            c1, c2, c3 = st.columns(3)
            demand = c1.number_input("Annual demand (units)", 1.0, value=12000.0)
            order_cost = c2.number_input("Cost per order (₹)", 0.01, value=1500.0)
            holding = c3.number_input("Holding cost /unit/year (₹)", 0.01, value=40.0)
            r = scm_calc.eoq(demand, order_cost, holding)
            m = st.columns(4)
            m[0].metric("EOQ", f"{r['eoq']:,.0f} units")
            m[1].metric("Orders / year", f"{r['orders_per_year']:.1f}")
            m[2].metric("Order every", f"{r['cycle_days']:.0f} days")
            m[3].metric("Total cost / year", f"₹{r['total_annual_cost']:,.0f}")
            st.caption(f"Ordering ₹{r['annual_order_cost']:,.0f} + holding ₹{r['annual_holding_cost']:,.0f} — at EOQ both are equal. Average stock {r['avg_inventory_units']:,.0f} units.")
            st.line_chart(scm_calc.eoq_cost_curve(demand, order_cost, holding),
                          x="order_qty", y=["ordering", "holding", "total"])
            ai_explain("EOQ", {"demand": demand, "order_cost": order_cost, "holding": holding}, r)

        elif calc == "Safety Stock":
            c1, c2 = st.columns(2)
            d = c1.number_input("Avg daily demand (units)", 0.01, value=120.0)
            sd = c2.number_input("Daily demand std dev", 0.0, value=35.0)
            c3, c4 = st.columns(2)
            lead = c3.number_input("Avg lead time (days)", 0.01, value=7.0)
            sl = c4.number_input("Lead time std dev (days)", 0.0, value=1.5)
            service = st.slider("Service level %", 80.0, 99.9, 95.0, 0.1)
            r = scm_calc.safety_stock(d, sd, lead, sl, service)
            rop = scm_calc.reorder_point(d, lead, r["safety_stock"])
            m = st.columns(3)
            m[0].metric("Safety stock", f"{r['safety_stock']:,.0f} units")
            m[1].metric("Z factor", f"{r['z']:.2f}")
            m[2].metric("Reorder point", f"{rop['reorder_point']:,.0f} units")
            st.caption("SS = Z × √(L·σd² + d²·σL²). Higher service level = more buffer = more cash locked.")
            ai_explain("Safety Stock", {"daily": d, "sd": sd, "lead": lead, "sl": sl, "service": service}, r)

        elif calc == "Reorder Point":
            c1, c2, c3 = st.columns(3)
            d = c1.number_input("Avg daily demand (units)", 0.01, value=120.0)
            lead = c2.number_input("Lead time (days)", 0.01, value=7.0)
            ss = c3.number_input("Safety stock (units)", 0.0, value=250.0)
            r = scm_calc.reorder_point(d, lead, ss)
            m = st.columns(3)
            m[0].metric("Demand in lead time", f"{r['demand_during_lead']:,.0f}")
            m[1].metric("+ Safety stock", f"{r['safety_stock']:,.0f}")
            m[2].metric("Reorder at", f"{r['reorder_point']:,.0f} units")
            st.caption("When stock hits the reorder point, place the PO — new stock lands just as buffer starts being used.")
            ai_explain("Reorder Point", {"daily": d, "lead": lead, "ss": ss}, r)

        elif calc == "Days of Supply & Turns":
            c1, c2 = st.columns(2)
            stock = c1.number_input("On-hand units", 0.0, value=5400.0)
            d = c2.number_input("Avg daily demand", 0.01, value=120.0)
            r = scm_calc.days_of_supply(stock, d)
            m = st.columns(2)
            m[0].metric("Days of supply", f"{r['days_of_supply']:.1f} days")
            m[1].metric("Weeks of supply", f"{r['weeks_of_supply']:.1f} weeks")
            st.divider()
            c3, c4 = st.columns(2)
            cogs = c3.number_input("Annual COGS (₹)", 1.0, value=4800000.0)
            avg_inv = c4.number_input("Avg inventory value (₹)", 1.0, value=800000.0)
            t = scm_calc.inventory_turnover(cogs, avg_inv)
            m2 = st.columns(2)
            m2[0].metric("Inventory turns / year", f"{t['turns']:.1f}×")
            m2[1].metric("Days in inventory", f"{t['days_in_inventory']:.0f} days")
            ai_explain("Days of Supply", {"stock": stock, "daily": d}, {**r, **t})

        elif calc == "ABC Classification":
            st.caption("One SKU per line: `SKU, annual units, unit cost ₹`")
            raw = st.text_area("SKUs", height=190, value=(
                "SKU-001, 24000, 85\nSKU-002, 18000, 60\nSKU-003, 9000, 140\n"
                "SKU-004, 30000, 12\nSKU-005, 4500, 210\nSKU-006, 60000, 4\n"
                "SKU-007, 2200, 95\nSKU-008, 15000, 18\nSKU-009, 800, 320\n"
                "SKU-010, 40000, 6"))
            items = []
            for line in raw.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 3:
                    items.append({"sku": parts[0], "annual_units": float(parts[1]),
                                  "unit_cost": float(parts[2])})
            r = scm_calc.abc_classification(items)
            m = st.columns(3)
            for i, cls in enumerate("ABC"):
                s = r["summary"][cls]
                m[i].metric(f"Class {cls}", f"{s['skus']} SKUs",
                            f"{s['value_pct']:.0f}% of value")
            st.dataframe([{**row, "annual_value": round(row["annual_value"]),
                           "value_pct": round(row["value_pct"], 1),
                           "cumulative_pct": round(row["cumulative_pct"], 1)}
                          for row in r["rows"]], use_container_width=True)
            st.caption("A = tight control, frequent review. C = simple rules, bulk orders. Total annual value ₹{:,.0f}.".format(r["total_value"]))
            ai_explain("ABC", {"skus": len(items)}, r["summary"])

        elif calc == "Landed Cost":
            c1, c2, c3 = st.columns(3)
            price = c1.number_input("Unit price (₹)", 0.01, value=450.0)
            qty = c2.number_input("Quantity", 1.0, value=2000.0)
            freight = c3.number_input("Total freight (₹)", 0.0, value=85000.0)
            c4, c5, c6 = st.columns(3)
            insurance = c4.number_input("Insurance (₹)", 0.0, value=9000.0)
            duty = c5.number_input("Customs duty %", 0.0, value=10.0)
            fees = c6.number_input("Other fees (₹)", 0.0, value=15000.0)
            r = scm_calc.landed_cost(price, qty, freight, insurance, duty, fees)
            m = st.columns(3)
            m[0].metric("Landed / unit", f"₹{r['per_unit']:,.2f}")
            m[1].metric("Total landed", f"₹{r['total_landed']:,.0f}")
            m[2].metric("Uplift over price", f"{r['uplift_pct']:.1f}%")
            st.caption(f"Goods ₹{r['goods_value']:,.0f} + duty ₹{r['duty']:,.0f} + freight/insurance/fees. Compare suppliers on landed cost, never ex-works price.")
            ai_explain("Landed Cost", {"price": price, "qty": qty}, r)

        else:  # Fill Rate & OTIF
            c1, c2 = st.columns(2)
            fulfilled = c1.number_input("Units fulfilled", 0.0, value=9650.0)
            demanded = c2.number_input("Units demanded", 1.0, value=10000.0)
            fr = scm_calc.fill_rate(fulfilled, demanded)
            st.metric("Unit fill rate", f"{fr['fill_rate_pct']:.1f}%",
                      f"{fr['short_units']:,.0f} units short")
            st.divider()
            c3, c4, c5 = st.columns(3)
            ot = c3.number_input("On-time orders", 0.0, value=920.0)
            inf = c4.number_input("In-full orders", 0.0, value=945.0)
            total = c5.number_input("Total orders", 1.0, value=1000.0)
            o = scm_calc.otif(ot, inf, total)
            m = st.columns(3)
            m[0].metric("On-time", f"{o['on_time_pct']:.1f}%")
            m[1].metric("In-full", f"{o['in_full_pct']:.1f}%")
            m[2].metric("OTIF (estimate)", f"{o['otif_estimate_pct']:.1f}%")
            st.caption("OTIF estimate assumes on-time and in-full are independent; exact OTIF needs order-level data.")
            ai_explain("Fill Rate & OTIF", {}, {**fr, **o})
    except ValueError as exc:
        st.error(str(exc))

# ---------- Incoterms ----------
elif mode == "🚢 Incoterms Explorer":
    st.markdown('<div class="mode-sub">Incoterms® 2020 in plain words — who pays, who carries the risk, what to watch. Zero quota.</div>', unsafe_allow_html=True)
    group = st.selectbox("Filter by group", ["All groups"] + sorted({t["group"] for t in scm_data.INCOTERMS}))
    terms = [t for t in scm_data.INCOTERMS if group == "All groups" or t["group"] == group]
    st.dataframe([{"Rule": t["code"], "Name": t["name"], "Group": t["group"],
                   "Modes": t["modes"], "Risk passes": t["risk"]} for t in terms],
                 use_container_width=True, hide_index=True)
    st.markdown('<div class="section-label">Compare two rules</div>', unsafe_allow_html=True)
    codes = [t["code"] for t in scm_data.INCOTERMS]
    c1, c2 = st.columns(2)
    left = c1.selectbox("Rule A", codes, index=codes.index("FOB"))
    right = c2.selectbox("Rule B", codes, index=codes.index("DAP"))
    cols = st.columns(2)
    for col, code in zip(cols, (left, right)):
        t = next(x for x in scm_data.INCOTERMS if x["code"] == code)
        with col:
            st.markdown(f"""<div class="card"><h3>{t['code']} — {t['name']}</h3>
            <p><b>Group:</b> {t['group']} · <b>Modes:</b> {t['modes']}</p>
            <p><b>Risk passes:</b> {t['risk']}</p>
            <p><b>Seller pays:</b> {t['seller_pays']}</p>
            <p><b>Buyer pays:</b> {t['buyer_pays']}</p>
            <p><b>⚠️ Watch:</b> {t['watch']}</p></div>""", unsafe_allow_html=True)
    st.caption("Working summaries only — the ICC Incoterms 2020 rulebook governs. Always name the place/port precisely, e.g. 'DAP Poznań warehouse, Incoterms 2020'.")

# ---------- Polish trainer ----------
elif mode == "🇵🇱 Polish SCM Trainer":
    st.markdown('<div class="mode-sub">Polish supply-chain words for the Poland move — learn, then quiz yourself. Zero quota.</div>', unsafe_allow_html=True)
    cats = ["All"] + sorted({w[3] for w in scm_data.POLISH_SCM})
    cat = st.selectbox("Category", cats)
    words = [w for w in scm_data.POLISH_SCM if cat == "All" or w[3] == cat]
    tab_learn, tab_quiz = st.tabs(["📖 Learn", "🎯 Quiz"])
    with tab_learn:
        st.dataframe([{"English": w[0], "Polski": w[1], "Say it": w[2], "Category": w[3]}
                      for w in words], use_container_width=True, hide_index=True)
    with tab_quiz:
        if "quiz" not in st.session_state or st.button("🔀 New question"):
            target = random.choice(words)
            distractors = random.sample([w for w in scm_data.POLISH_SCM if w != target], 3)
            options = [target[1]] + [d[1] for d in distractors]
            random.shuffle(options)
            st.session_state.quiz = {"target": target, "options": options, "answered": None}
        quiz = st.session_state.quiz
        st.markdown(f"### How do you say **“{quiz['target'][0]}”** in Polish?")
        choice = st.radio("Pick one", quiz["options"], key="quiz_choice")
        if st.button("Check", type="primary"):
            quiz["answered"] = choice
            st.session_state.quiz_score = st.session_state.get("quiz_score", 0) + (
                1 if choice == quiz["target"][1] else 0)
            st.session_state.quiz_total = st.session_state.get("quiz_total", 0) + 1
        if quiz["answered"]:
            if quiz["answered"] == quiz["target"][1]:
                st.success(f"✅ Correct! {quiz['target'][1]} — say it: {quiz['target'][2]}")
            else:
                st.error(f"❌ It's **{quiz['target'][1]}** — say it: {quiz['target'][2]}")
        if st.session_state.get("quiz_total"):
            st.caption(f"Score: {st.session_state.quiz_score}/{st.session_state.quiz_total}")

# ---------- Document Brain ----------
elif mode == "📄 Document Brain":
    st.markdown('<div class="mode-sub">Upload POs, SOPs, contracts, JD PDFs — answers cite the exact chunk.</div>', unsafe_allow_html=True)
    uploads = st.file_uploader("Upload documents", type=["pdf", "docx", "txt", "csv", "md"],
                               accept_multiple_files=True)
    if uploads:
        chunks = doc_processor.process_documents(uploads)
        st.success(f"Indexed {len(chunks)} chunks from {len(uploads)} file(s).")
        with st.expander("Preview chunks"):
            for label, text in chunks[:8]:
                st.markdown(f"**[{label}]** {text[:300]}…")
        question = st.text_input("Ask about the document:")
        if question and st.button("Answer with citations", type="primary"):
            with st.spinner("Reading chunks…"):
                show_result(f"Document Q&A: {question[:60]}",
                            doc_processor.answer_query(chunks, question, provider))

# ---------- Notes Forge ----------
elif mode == "📝 Notes Forge":
    st.markdown('<div class="mode-sub">Any SCM topic → notes, flashcards or cheat sheet for revision.</div>', unsafe_allow_html=True)
    style = st.selectbox("Style", ["Structured notes", "Flashcards", "Explain like I'm 15",
                                   "Exam cheat sheet", "Mind map (text)"])
    topic = st.selectbox("Quick topic", [""] + scm_data.SCM_TOPICS)
    content = st.text_area("Topic or paste content", value=topic, height=160)
    if content and st.button("Forge notes", type="primary"):
        with st.spinner("Forging…"):
            show_result(f"SCM Notes: {content[:50]}", tools.scm_notes(content, style, provider))

# ---------- Interview Prep ----------
elif mode == "🎯 SCM Interview Prep":
    st.markdown('<div class="mode-sub">Mock questions, cases and JD decoding for SCM/operations roles.</div>', unsafe_allow_html=True)
    role = st.text_input("Target role", value="Supply Chain / Operations Specialist")
    prep_mode = st.selectbox("Mode", ["Mock Q&A", "Case round", "Answer polish",
                                      "Rapid fire", "JD decode"])
    content = st.text_area("Topic, your answer, or paste the JD", height=160)
    if st.button("Start prep", type="primary"):
        with st.spinner("Preparing…"):
            show_result(f"SCM Interview: {role}",
                        tools.scm_interview(role, content or role, prep_mode, provider))

# ---------- Email & Resume ----------
elif mode == "✉️ Email & Resume":
    st.markdown('<div class="mode-sub">SCM emails, vendor follow-ups, resume bullets — facts stay true, terminology gets sharp.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    kind = c1.selectbox("Type", ["Email", "Vendor follow-up", "Cover letter",
                                 "Resume bullets", "LinkedIn message"])
    tone = c2.selectbox("Tone", ["Professional", "Friendly", "Confident", "Short & crisp"])
    text = st.text_area("Paste your draft", height=180)
    if text and st.button("Polish it", type="primary"):
        with st.spinner("Polishing…"):
            show_result(f"Polished {kind}", tools.scm_polisher(text, kind, tone, provider))

# ---------- YouTube ----------
elif mode == "▶️ YouTube Brain":
    st.markdown('<div class="mode-sub">SCM lecture or webinar link → TL;DR, key points, Q&A.</div>', unsafe_allow_html=True)
    url = st.text_input("YouTube URL")
    if url and st.button("Fetch transcript", type="primary"):
        with st.spinner("Extracting transcript…"):
            st.session_state.transcript = video_processor.get_youtube_transcript(url)
    transcript = st.session_state.get("transcript", "")
    if transcript:
        if transcript.startswith("❌"):
            st.error(transcript)
        else:
            st.caption(f"Transcript ready — {len(transcript.split()):,} words.")
            if st.button("Summarise video"):
                with st.spinner("Summarising…"):
                    show_result("YouTube summary", tools.youtube_summary(transcript, provider))
            question = st.text_input("Ask about the video:")
            if question and st.button("Answer from transcript"):
                with st.spinner("Searching transcript…"):
                    show_result("YouTube Q&A", tools.youtube_qa(transcript, question, provider))

# ---------- Image Lab ----------
elif mode == "🖼️ Image Lab":
    st.markdown('<div class="mode-sub">Shipping labels, invoices, warehouse photos — OCR, translate, explain.</div>', unsafe_allow_html=True)
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
    task = st.selectbox("Task", list(tools.IMAGE_TASKS))
    extra = st.text_input("Extra instruction (optional)")
    if upload:
        image = Image.open(upload)
        st.image(image, width=420)
        if st.button("Run Image Lab", type="primary"):
            with st.spinner("Looking at the image…"):
                show_result(f"Image Lab: {task}", tools.image_task(image, task, extra, provider))
