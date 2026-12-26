"""Real kinetic-typography programs: public LottieFiles animations (After Effects / Bodymovin exports). Search the public
GraphQL API with text-related queries, download each animation JSON (= the ground-truth program) and keep those with a text
layer (ty 5) driven by text animators (per-character range selectors) - the AE kinetic-typography mechanism.
python datasets/lottiefiles_collect.py -> meta.json, json/<id>.json, text_anim.json (stats per kept file)
Search can also run through the official LottieFiles MCP server (graphql_execute); its saved results are merged with
python datasets/lottiefiles_collect.py --mcp <result.txt ...> (aliased searchPublicAnimations blocks); downloads of the returned jsonUrl use 2 workers with a 1 s pause
and rate-limited."""
import os, sys, json, time, urllib.request, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data', 'lottie_real')
API = 'https://graphql.lottiefiles.com/2022-08'
QUERIES = ['kinetic typography', 'text animation', 'typography', 'text reveal', 'title animation', 'letters animation',
           'word animation', 'typing text', 'lettering', 'text effect', 'animated text', 'motion typography', 'text intro',
           'headline', 'quote animation', 'logo text', 'sale text', 'hello text', 'welcome text', 'thank you text']


def post(q):
    r = urllib.request.Request(API, data=json.dumps(dict(query=q)).encode(), headers={'content-type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=60))


def search(term, pages=10):
    out, after = [], None
    for _ in range(pages):
        a = f', after:"{after}"' if after else ''
        d = post('query{searchPublicAnimations(query:%s, first:100%s){pageInfo{hasNextPage endCursor} edges{node{id name jsonUrl}}}}'
                 % (json.dumps(term), a))['data']['searchPublicAnimations']
        out += [e['node'] for e in d['edges']]
        if not d['pageInfo']['hasNextPage']:
            break
        after = d['pageInfo']['endCursor']; time.sleep(0.3)
    return out


def text_stats(L):
    """text layers in the main composition and its precomps; animators = t.a"""
    layers = list(L.get('layers', []))
    for a in L.get('assets', []):
        layers += a.get('layers', []) or []
    tl = [l for l in layers if l.get('ty') == 5]
    return dict(n_text=len(tl), n_anim=sum(bool(l.get('t', {}).get('a')) for l in tl),
                texts=[(l.get('t', {}).get('d', {}).get('k') or [{}])[0].get('s', {}).get('t', '') for l in tl][:6],
                chars=len(L.get('chars', []) or []), fonts=[f.get('fFamily') for f in (L.get('fonts', {}) or {}).get('list', [])],
                letter_comps=letter_comps(L), w=L.get('w'), h=L.get('h'), fr=L.get('fr'), ip=L.get('ip'), op=L.get('op'), n_layers=len(L.get('layers', [])))


def letter_comps(L):
    """max number of single-character-named layers in one composition (AE text converted to per-letter shape layers)"""
    comps = [L.get('layers', [])] + [a.get('layers', []) or [] for a in L.get('assets', [])]
    return max((sum(len((l.get('nm') or '').strip()) == 1 for l in c) for c in comps), default=0)


def fetch(n):
    p = os.path.join(D, 'json', f"{n['id']}.json")
    try:
        if not os.path.exists(p):
            r = urllib.request.Request(n['jsonUrl'], headers={'user-agent': 'Mozilla/5.0 (research; kinetic-typography test set)'})
            data = urllib.request.urlopen(r, timeout=60).read(); time.sleep(1.0)
            if len(data) > 5e6:
                return n['id'], None
            open(p, 'wb').write(data)
        return n['id'], text_stats(json.load(open(p)))
    except Exception as e:
        return n['id'], dict(err=str(e)[:100])


if __name__ == '__main__':
    meta = {}
    if '--mcp' in sys.argv:
        for f in sys.argv[sys.argv.index('--mcp') + 1:]:
            for k, v in json.load(open(f))['data'].items():
                for e in v['edges']:
                    meta.setdefault(str(e['node']['id']), dict(e['node'], query=os.path.basename(f) + ':' + k))
        print('mcp results', len(meta), flush=True)
    for t in ([] if meta else QUERIES):
        try:
            for n in search(t):
                meta.setdefault(str(n['id']), dict(n, query=t))
        except Exception as e:
            print('query failed', t, e)
        print(t, len(meta), flush=True)
    json.dump(meta, open(os.path.join(D, 'meta.json'), 'w'))
    stats = {}
    with cf.ThreadPoolExecutor(2) as ex:
        for i, (k, s) in enumerate(ex.map(fetch, meta.values())):
            stats[str(k)] = s
    json.dump(stats, open(os.path.join(D, 'text_anim.json'), 'w'))
    ok = [k for k, s in stats.items() if s and s.get('n_anim')]
    print('downloaded', sum(1 for s in stats.values() if s and 'err' not in s), 'with text layers', sum(1 for s in stats.values() if s and s.get('n_text')),
          'with text animators', len(ok))
