"""Second unseen-font pool for a font-disjoint confirmation of the wild sets: 41 Google Fonts families drawn at random (seed 8081)
from the 800 most popular families (fonts.google.com metadata, 17 Dec 2026), with the category mix of the first pool (23 sans
serif, 14 display, 2 serif, 2 handwriting), Latin subset, present in the retrieval library, and no family related to the 41 test
or 17 training fonts or to another drawn family (neither name contains the other, or same first word); no barcode / symbol fonts. One file per family: the variable file (default instance), else Regular
or Bold. Files are copied to data/fonts_unseen2 named like data/fonts_unseen (variable axes dropped from the name).
python datasets/make_font_pool2.py -> data/fonts_unseen2/*.ttf + POOL.json"""
import os, re, json, glob, shutil, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data')
norm = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())
stem = lambda p: norm(re.sub(r'\[.*\]', '', os.path.splitext(os.path.basename(p))[0]).split('-')[0])
MIX = {'Sans Serif': 23, 'Display': 14, 'Serif': 2, 'Handwriting': 2}


def main():
    t = open(os.path.join(D, 'fonts_unseen2_meta', 'gf_metadata.json')).read()
    fams = json.loads(t[t.index('{'):])['familyMetadataList']
    lib = collections.defaultdict(list)
    for p in glob.glob(os.path.join(D, 'gfonts', 'repo', '*', '*', '*.ttf')):
        lib[p.split(os.sep)[-2]].append(p)
    used = {stem(f) for f in os.listdir(os.path.join(D, 'fonts_unseen'))} | {stem(f) for f in os.listdir(os.path.join(D, 'fonts'))}
    used |= {norm(f.split('-')[0]) for f in os.listdir(os.path.join(D, 'fonts_unseen'))}
    first = lambda fam: norm(fam.split()[0])
    used_first = {first(x['family']) for x in fams if norm(x['family']) in used}
    related = lambda k, f, U, F: any(u in k or k in u for u in U if len(u) > 2) or f in F
    ok = collections.defaultdict(list)
    for x in sorted(fams, key=lambda x: x['popularity']):
        if x['popularity'] > 800 or x['category'] not in MIX or 'latin' not in x['subsets'] or x.get('isBrandFont'):
            continue
        k = norm(x['family'])
        if k not in lib or related(k, first(x['family']), used, used_first) or re.search(r'barcode|icon|symbol|emoji|flag|braille', k):
            continue
        ok[x['category']].append(x)
    rng = np.random.default_rng(8081)
    out = os.path.join(D, 'fonts_unseen2'); os.makedirs(out, exist_ok=True)
    pool = []
    chosen, chosen_first = set(), set()
    for cat, n in MIX.items():
        picks = []
        for i in rng.permutation(len(ok[cat])):
            x = ok[cat][i]
            if not related(norm(x['family']), first(x['family']), chosen, chosen_first):
                picks.append(x); chosen.add(norm(x['family'])); chosen_first.add(first(x['family']))
            if len(picks) == n:
                break
        for x in sorted(picks, key=lambda x: x['popularity']):
            files = sorted(lib[norm(x['family'])])
            var = [f for f in files if '[' in f and 'Italic' not in f]
            reg = [f for f in files if f.endswith('-Regular.ttf')]
            bold = [f for f in files if f.endswith('-Bold.ttf')]
            src = var[0] if var else (bold[0] if bold and (not reg or rng.random() < 0.3) else (reg or bold or files)[0])
            name = re.sub(r'\[.*\]', '', os.path.basename(src))
            shutil.copy(src, os.path.join(out, name))
            pool.append(dict(family=x['family'], category=cat, popularity=x['popularity'], file=name, source=os.path.relpath(src, D)))
    json.dump(dict(rule=__doc__, n_candidates={c: len(v) for c, v in ok.items()}, fonts=pool), open(os.path.join(out, 'POOL.json'), 'w'), indent=1)
    print(len(pool), {c: len(v) for c, v in ok.items()})
    for p in pool:
        print(p['popularity'], p['category'], p['family'], p['file'])


if __name__ == '__main__':
    main()
