# SolRight

A Streamlit app for NYC rooftop solar, building shadows, and the solar impact of
raising a building.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run python scripts/setup_data.py check   # read-only report on local inputs
uv run streamlit run src/streamlit/Home.py
```

Input data is local and Git-ignored. Place GeoParquets in
`data/buildings/`. `scripts/setup_data.py check` reports the required columns
and which page each file unlocks.

| File | Used for | Source (NYC Open Data) |
| --- | --- | --- |
| `09_NYC_Building_Footprints.parquet` | Required by both pages | [BUILDING](https://data.cityofnewyork.us/City-Government/BUILDING/5zhs-2jue/about_data) |
| `26_dob_solar_approved_permits_11142026.parquet` | Permit roofs on both pages | [DOB NOW: Build – Approved Permits](https://data.cityofnewyork.us/Housing-Development/DOB-NOW-Build-Approved-Permits/rbx6-tga4/about_data), filtered to `work_type = "solar"` |

## Pages

### Building shadows

A live 3D sunlight and shadow map of Downtown Brooklyn and Brooklyn Heights, with
a 1 km ring of surrounding buildings that cast shadows in. Pick a date (or the
summer/winter solstice buttons) and drag **Time of day**; shadows update in the
browser while dragging. Times use `America/New_York`. **Area → NYC area** loads
another rectangle, up to 20,000 buildings including the buffer.

**Roof color** shows one of two calculated metrics, which are never mixed:

- **Annual clear-sky** resource in kWh/m²/year.
- **Selected time** irradiance in W/m².

Gray means unavailable. Roof popups show geometric flat-roof area, not usable panel area.

### Height impact

Raise one building and estimate the solar output and bill savings that nearby
roofs lose. Choose any building in the impact area, or one near a DOB solar
permit site, then set **Added height** and **Run scenario**. It opens on a demo
lot beside the 25 Schermerhorn St permit roof.

The model scores every roof below the new top that falls in the raised
building's annual shadow zone (sun at or above 10°, plus a sky-light ring of
twice the new height, within 1 km). It traces skylines against footprints with
and without the raised building and integrates a clear-sky year. Permit roofs
are reported separately from other roofs. Yearly savings are
min(solar, building use) × retail rate + excess solar × export credit, with
building use estimated from roof area and floor count. The cost assumptions are
editable in the sidebar.

Scenario results cache to Streamlit's disk cache. To pre-run the demo:

```sh
uv run python scripts/warm_demo_cache.py            # default building, +300 ft
uv run python scripts/warm_demo_cache.py 200 400    # other heights
```

Re-run it after editing the model. The page also runs on its own:

```sh
uv run streamlit run src/streamlit/app_pages/height_impact.py
```

## Local roof chatbot

The Building shadows page has a chat that queries the loaded scene: counts above
a roof-area threshold, top roofs by area or solar metric, or details by building
ID. Results get cyan outlines; **Show results on map** and **Focus on map** move
the camera. A new area or dataset resets the conversation.

It uses a local OpenAI-compatible server with a tool-capable model (no hosted API key).
Chat stays off until `LOCAL_MODEL` is set to the model ID; the map works without it:

```sh
LOCAL_MODEL=qwen2.5-coder-7b-instruct-mlx uv run streamlit run src/streamlit/Home.py
curl http://localhost:1234/v1/models   # list the model IDs your server offers
```

The default endpoint is `http://localhost:1234/v1`; override it with
`LOCAL_BASE_URL`. Both settings can also go in an uncommitted
`.streamlit/secrets.toml`, which takes precedence. The endpoint must be reachable
from the Streamlit server. Example questions:

- "How many buildings have roof areas above 1500 square meters?"
- "Of these, how many have clear-sky irradiance above 494 W/m²?"
- "How many have roof areas above 1000 square meters and are in the top 10% of roof potential?"

Missing values are excluded, not counted as zero. The chatbot reads prepared solar
results only and never starts preparation.

## Preparing solar results

The calculated roof colors and chat metrics need a local cache:

```sh
uv run python -m solright.roof_solar --workers 4
uv run python -m solright.roof_solar --day-only --day 2026-09-22   # another date
uv run python -m solright.roof_solar --validate-only
```

The first command prepares 2026 annual results plus June 21 and December 21 at
15-minute steps. It takes several minutes or longer, checkpoints as it goes, and
resumes if interrupted; use `--workers 1` to reduce memory. Other dates can also
be prepared from the page. Results go to `data/buildings/roof_solar/<fingerprint>/`,
keyed by the source file and model settings.

## Model limits

Both solar models assume clear skies all year, flat roofs, opaque building
columns and an isotropic diffuse sky. They omit trees, roof equipment,
reflections, panel layout and electrical losses, and estimate incoming sunlight,
not weather-adjusted generation. Height impact also estimates building electricity
use from roof height, with uncited rate and usage assumptions.

The browser shadows are visual only; their pixels do not measure energy. They
assume level ground, so they can differ from the calculations, which include
ground elevation.

## Shadow component

`components/solright-shadows` is a Streamlit component (TypeScript + deck.gl, WebGL2)
installed as a uv workspace package. Its built assets are committed, so `uv sync`
needs no Node.js. To change the frontend (Node.js 22.16+):

```sh
cd components/solright-shadows/solright_shadows/frontend
npm ci && npm run build   # commit the regenerated build/ files with the source
npm test
```

Restart a running Streamlit server after each build.

## Checks

```sh
uv run python -m unittest discover -s tests -v
uv run ty check --extra-search-path components/solright-shadows src/streamlit src/solright/shadows.py src/solright/height_impact.py
```
