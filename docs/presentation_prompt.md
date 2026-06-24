# Kimi prompt — CityTwin 10-slide presentation

Copy everything in the block below into Kimi (Slides / PPT generation). It is written
to produce exactly 10 slides, presentation-ready, in a dark-tech style that matches the
actual app.

---

You are an expert presentation designer and technical storyteller. Create a **polished,
exactly 10-slide** deck for a **college/academic project presentation** titled
**"CityTwin"**. The talk is **today**, audience is faculty + peers (technical but mixed),
duration ~8–10 minutes. Output a real, presentation-ready slide deck (one slide per
section below), not an essay.

## Design direction (apply to every slide)
- **Dark-tech theme.** Background `#0E1117`, cards/panels `#1C2333`, text `#E8EAF0`,
  muted text `#6B7280`. Accent **electric blue `#4B9FFF`**, success **green `#00C49A`**,
  warning **amber `#FFB347`**, danger **red `#FF4B4B`**. Use the accent sparingly for
  emphasis and data highlights.
- Clean, modern, minimal. Generous whitespace, strong type hierarchy, one idea per slide.
- Prefer **diagrams, icons, metric tiles, and simple charts** over dense text. Max ~5
  bullets per slide, short phrases (not sentences). Use monospace for code/identifiers.
- Add a subtle footer on each slide: `CityTwin · Bengaluru Digital Twin + Vehicle Intelligence`.
- Each slide must include concise **speaker notes** (2–4 sentences) I can read while presenting.

## The 10 slides (use these exact titles and content)

**Slide 1 — Title.**
"CityTwin" as the hero. Subtitle: "A real-time digital twin of Bengaluru's roads, fused
with AI vehicle intelligence." Include a thin status line styled like a live badge:
`● Live · Bengaluru · 25 corridors`. Space for presenter name, course, and date.
Visual: abstract city-grid / network-of-roads motif in the accent blue.

**Slide 2 — The Problem.**
Bengaluru has some of the world's worst traffic; decision-makers lack a single live view.
Key points: congestion is dynamic (weather, incidents, time-of-day); vehicle/compliance
data is siloed in spreadsheets; no link between *road conditions* and *the vehicles on
them*. Visual: 3 pain-point tiles (Congestion / Fragmented vehicle data / No real-time
decision support). Add 1–2 punchy stats (you may use realistic illustrative figures).

**Slide 3 — Our Solution.**
CityTwin = one dark-themed dashboard fusing **System A (Digital Twin)** + **System B
(Vehicle Intelligence)** into **6 tabs**: Overview · Live Twin · Simulator · Fleet ·
Register · Vehicle. One-line value per tab. Emphasize: live data + ML predictions +
what-if simulation + computer-vision ANPR, all in one place. Visual: a 6-tab strip or
2-column "System A | System B" split.

**Slide 4 — System Architecture.**
Show the data flow as a diagram:
`Live sources (Open-Meteo, Mappls, TomTom) → Domain Agents → TwinOrchestrator → RoadState (Pydantic) → Dashboard`.
Name the 5 agents: **Weather, Traffic (XGBoost), Risk (RandomForest), LiveTraffic
(Mappls→TomTom→model fallback), Mobility (UMI)**. Separately show **System B**: `Airtable
(Vehicles + Usage Logs) → enrichment → ML (health / maintenance) + Vision (YOLO + OCR)`.
Callout: "Everything degrades gracefully — no API key still runs."

**Slide 5 — System A: The Digital Twin.**
25 Bengaluru corridors. Live weather + live congestion (travel-time vs. free-flow ratio).
ML: XGBoost traffic-volume, RandomForest accident-risk. A single **Urban Mobility Index
(UMI, 0–100)** per corridor and network-wide. Live Twin tab: dark Folium map (roads
coloured green→amber→red by congestion, live incident markers) + a 5-axis mobility radar
(TPS/SPS/IES/EIS/RS). Visual: map + radar mock, plus a UMI metric tile.

**Slide 6 — Scenario Simulator (What-if Engine).**
Branch the live state without touching it (deep-clone → mutate → recompute). Presets:
**Heavy Rain · Rush Hour Surge · Road Closure**, or custom sliders (rainfall, +traffic %,
−capacity %). Output: Current vs Future cards (UMI, congestion, risk, volume) + a "what
drove the change" bar showing each input's UMI impact. Visual: before/after cards with
up/down deltas. Callout: "Decision support, not just a dashboard."

**Slide 7 — System B: Vehicle Intelligence.**
Airtable-backed fleet register (real base, 2 tables joined by record-id). Compliance
tracking (FC / PUC / Insurance — expired / due-soon alerts). Embedded **registration +
usage-log forms**. **Per-vehicle analytics** page: profile, compliance timeline, odometer
& trip-distance trends, ML health + maintenance-cost. Visual: a fleet table tile + a
single-vehicle analytics mock.

**Slide 8 — Live ANPR (Computer Vision).**
The headline demo. **YOLO** detects & counts vehicles; **EasyOCR** reads Indian number
plates; a detected plate → **VAHAN/fleet lookup** → opens that vehicle's full analytics.
Four inputs: **Upload image · Upload video · Webcam snapshot · Live WebRTC stream**.
Video mode aggregates peak/avg vehicles + unique plates = an *observed traffic-density*
signal that closes the loop with System A's *predicted* volume. Mention accuracy
engineering: allowlist OCR, upscaling + CLAHE, token assembly, structure-aware correction.
Visual: annotated frame with bounding boxes + a recognized plate `KA01AB1234`.

**Slide 9 — Tech Stack & Engineering Highlights.**
Stack tiles: **Streamlit · Pydantic v2 · XGBoost / scikit-learn · Folium · Plotly ·
Ultralytics YOLO · EasyOCR · streamlit-webrtc · Airtable · OSMnx**. Engineering wins:
clean layered architecture (UI never calls APIs directly), two-tier caching
(`cache_resource` / `cache_data`), graceful fallbacks everywhere, immutable simulation,
provider-agnostic secrets, automated tests. Visual: logo/keyword grid + 3 "why it's solid"
callouts.

**Slide 10 — Impact, Demo & Future Work.**
What it delivers: one live operational view of roads + vehicles + compliance + vision, with
what-if planning. Live demo pointer (run `streamlit run app.py`). Future work: real-time
alerts/notifications, multi-city scaling, edge deployment for ANPR cameras, historical
trend analytics, route optimization. End with a strong one-line closing + "Thank you /
Questions". Visual: a forward-looking roadmap strip.

## Final instructions
- Exactly **10 slides**, in this order, with the titles above.
- Keep text scannable; let visuals carry the load.
- Maintain the dark palette and accent colors consistently across all slides.
- Include speaker notes on every slide.
