# crane-wall

Interactive layout tool for an origami-crane wall piece (100 x 80 cm target).

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python crane_wall.py
```

- AUTO view: single-colour spiral arms, small cranes in the middle, large at the edge. Per-arm controls, two preset patterns.
- MANUAL view: drag cranes from a tray onto the wall, scroll or A/D to rotate.
- `save` writes `crane_wall_settings.json` and `crane_wall_positions.csv`; `load` restores them.
