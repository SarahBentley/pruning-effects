"""Print the pilot learning rate with the lowest final validation loss (used by retrain.sbatch)."""
import glob, json, sys
best = None
for f in glob.glob('results/retrain_pilot/*/at*/retrain_report.json'):
  r = json.load(open(f))
  print(f"{r['args']['lr']:g}  val_loss {r['val_loss']:.4f}  ({f})", file=sys.stderr)
  if best is None or r['val_loss'] < best[0]:
    best = (r['val_loss'], r['args']['lr'])
if best is None:
  sys.exit('no pilot results found')
print(f'{best[1]:g}')
