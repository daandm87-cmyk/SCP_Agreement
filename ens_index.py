"""
Build docs/ensemble/index.html from the ens_dayNN.json files next to it.

Standard library only, so the workflow's final step (which collects the PNGs
from the parallel day jobs) can run it without the conda env:

    python ens_index.py docs/ensemble
"""

import html
import json
import sys
from pathlib import Path


def build_index(out_dir):
    out_dir = Path(out_dir)
    days = sorted((json.loads(p.read_text()) for p in out_dir.glob("ens_day*.json")),
                  key=lambda d: d["day"])
    if not days:
        raise RuntimeError(f"no ens_day*.json in {out_dir}")

    def label(d):
        parts = [f"{n} {m['run']}" for n, m in d["systems"].items()]
        if d["failed"]:
            parts.append("missing: " + ", ".join(d["failed"]))
        return f"valid {d['valid']} · " + " · ".join(parts)

    data = json.dumps([{"day": d["day"], "png": d["png"], "meta": label(d)}
                       for d in days])
    first = days[0]
    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SCP Ensemble Agreement</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
           Helvetica, Arial, sans-serif; margin: 24px auto; max-width: 1400px;
           padding: 0 16px; background: #f9f9f9; color: #222; }}
    h1 {{ font-size: 1.4rem; font-weight: 600; margin-bottom: 4px; }}
    .sub {{ color: #666; font-size: 0.9rem; margin-bottom: 18px; }}
    .controls {{ background: white; border-radius: 6px; padding: 14px 18px;
                box-shadow: 0 1px 3px rgba(0,0,0,0.08); margin-bottom: 14px; }}
    .row {{ display: flex; justify-content: space-between; align-items: baseline;
           gap: 12px; flex-wrap: wrap; margin-bottom: 8px; }}
    .big {{ font-size: 1.1rem; font-weight: 600; }}
    .small {{ color: #666; font-size: 0.9rem; }}
    input[type=range] {{ width: 100%; }}
    .ticks {{ display: flex; justify-content: space-between; color: #888;
             font-size: 0.75rem; }}
    img {{ width: 100%; height: auto; border-radius: 4px; background: white;
          box-shadow: 0 2px 6px rgba(0,0,0,0.1); display: block; }}
    a {{ color: #2b6cb8; }}
  </style>
</head>
<body>
  <h1>SCP Ensemble Agreement</h1>
  <p class="sub">ECMWF ENS + GEFS + GEPS, each ensemble weighted equally
    &middot; <a href="../">Deterministic 5-model map</a></p>
  <div class="controls">
    <div class="row">
      <span class="big" id="dayLabel">Day {first['day']}</span>
      <span class="small" id="dayMeta">{html.escape(label(first))}</span>
    </div>
    <input type="range" id="slider" min="0" max="{len(days) - 1}" value="0" step="1">
    <div class="ticks"><span>Day {days[0]['day']}</span><span>Day {days[-1]['day']}</span></div>
  </div>
  <img id="img" src="{first['png']}" alt="Ensemble SCP agreement map">
  <script>
    const days = {data};
    const s = document.getElementById('slider');
    s.addEventListener('input', e => {{
      const d = days[parseInt(e.target.value)];
      document.getElementById('dayLabel').textContent = 'Day ' + d.day;
      document.getElementById('dayMeta').textContent = d.meta;
      document.getElementById('img').src = d.png;
    }});
    document.addEventListener('keydown', e => {{
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {{
        s.value = Math.min(days.length - 1, Math.max(0,
          parseInt(s.value) + (e.key === 'ArrowRight' ? 1 : -1)));
        s.dispatchEvent(new Event('input'));
      }}
    }});
  </script>
</body>
</html>
"""
    out = out_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"[index] wrote {out} ({len(days)} days)")


if __name__ == "__main__":
    build_index(sys.argv[1] if len(sys.argv) > 1 else "docs/ensemble")
