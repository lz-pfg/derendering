"""merge shard outputs: python merge.py <prefix> -> <prefix>.json (from <prefix>_s*.json and reverse duplicates
<prefix>_r_s*.json); prints the count."""
import sys, json, glob
out = {}
for f in sorted(glob.glob(sys.argv[1] + '_s*.json')) + sorted(glob.glob(sys.argv[1] + '_r_s*.json')):
    out.update(json.load(open(f)))
json.dump(out, open(sys.argv[1] + '.json', 'w'), indent=1)
print(sys.argv[1], len(out))
