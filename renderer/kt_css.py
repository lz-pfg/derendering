"""The same kinetic-typography programs rendered by headless Chromium (CSS animations).

Differences from renderer/kt_render.py (PIL) are the ones a real web/motion-design engine brings: browser text layout and
anti-aliasing (one inline-block span per character), CSS cubic-bezier easings (easings.net curves; bounce / elastic as
CSS linear() curves), -webkit-text-stroke with paint-order, text-shadow blur (Skia) for shadow and glow, CSS transform
interpolation. Frames are captured deterministically by pausing every animation at t = f / fps.
"""
import os, sys, json, copy, argparse
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import ease, fit_size, FONT_DIR, glyph_starts
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)

os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', os.path.join(HERE, '..', 'third_party', 'pw_browsers'))
ANIMATE_CSS = os.path.join(HERE, '..', 'data', 'animate_css', 'animate.css')     # animate.css 4.1.1 (MIT)
PRESETS = ['fadeIn', 'fadeInDown', 'fadeInLeft', 'fadeInRight', 'fadeInUp', 'fadeInTopLeft', 'fadeInTopRight', 'fadeInBottomLeft',
           'fadeInBottomRight', 'flipInX', 'flipInY', 'lightSpeedInRight', 'lightSpeedInLeft', 'rotateIn', 'rotateInDownLeft',
           'rotateInDownRight', 'rotateInUpLeft', 'rotateInUpRight', 'jackInTheBox', 'rollIn', 'zoomIn', 'slideInDown',
           'slideInLeft', 'slideInRight', 'slideInUp', 'bounceIn']                    # entrance presets that start on screen
BEZIER = dict(linear='linear', in_quad='cubic-bezier(0.11, 0, 0.5, 0)', out_cubic='cubic-bezier(0.33, 1, 0.68, 1)',
              in_out_cubic='cubic-bezier(0.65, 0, 0.35, 1)', out_back='cubic-bezier(0.34, 1.56, 0.64, 1)')


def css_easing(name):
    if name.startswith('bz:'):
        return 'cubic-bezier(%s)' % ', '.join(name[3:].split(','))
    if name in BEZIER:
        return BEZIER[name]
    return 'linear(' + ', '.join(f'{ease(name, t):.4f} {100 * t:.2f}%' for t in np.linspace(0, 1, 41)) + ')'


def rgb(c, a=1.0):
    return f'rgba({c[0]},{c[1]},{c[2]},{a:.3f})'


def html(prog):
    a, tr = prog['anim'], prog['anim']['tracks']
    W, H = prog['canvas']
    ms = 1000.0 / prog['fps']
    st, sh, gl = prog['stroke'], prog['shadow'], prog['glow']
    shadows = []
    if sh:
        shadows.append(f"{sh['dx']}px {sh['dy']}px {2 * sh['blur']:.2f}px {rgb([0, 0, 0], sh['alpha'])}")
    if gl:
        shadows.append(f"0 0 {2 * gl['r']:.2f}px {rgb(prog['color'], gl['alpha'])}")
    tf = f"translate({tr.get('dx', 0.0):.3f}px, {tr.get('dy', 0.0):.3f}px) rotate({-tr.get('rot0', 0.0):.3f}deg) scale({tr.get('scale0', 1.0):.4f})"
    preset = a.get('preset')                     # real animate.css preset instead of the program's tracks
    spans, i = [], 0
    starts = glyph_starts(a, sum(c != ' ' for c in prog['text']))
    for ch in prog['text']:
        if ch == ' ':
            spans.append('<span class="sp"> </span>')
            continue
        d = f"{starts[i] * ms:.3f}ms"
        cls = f'animate__animated animate__{preset}' if preset else 'c'
        spans.append(f'<span class="{cls}" style="animation-delay: {d}, {d}">{ch.replace("&", "&amp;").replace("<", "&lt;")}</span>')
        i += 1
    css = f"""
@font-face {{ font-family: P; src: url('file://{os.path.abspath(os.path.join(FONT_DIR, prog['font']))}'); }}
html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: {rgb(prog['bg'])}; }}
#t {{ position: absolute; left: 0; top: 0; width: {W}px; height: {H}px; display: flex; align-items: center; justify-content: center;
      font-family: P; font-size: {prog['size']}px;{(" font-variation-settings: 'wght' %d;" % int(prog['variation'][5:])) if str(prog.get('variation', '')).startswith('wght:') else ''} color: {rgb(prog['color'])}; white-space: pre; line-height: normal;
      {'-webkit-text-stroke: %dpx %s; paint-order: stroke fill;' % (2 * st['w'], rgb(st['color'])) if st else ''}
      {'text-shadow: ' + ', '.join(shadows) + ';' if shadows else ''} }}
span {{ display: inline-block; margin-right: {prog['letter_spacing']}px; }}
span.c {{ transform-origin: 50% 50%;
          animation-name: mv, fd; animation-duration: {max(a['dur'], 1) * ms:.3f}ms, {max(a['dur'], 1) * ms:.3f}ms;
          animation-timing-function: {'linear' if preset else css_easing(a['easing'])}, linear; animation-fill-mode: both, both; }}
@keyframes mv {{ from {{ transform: {tf}; }} to {{ transform: none; }} }}
@keyframes fd {{ from {{ opacity: {tr.get('alpha0', 1.0):.4f}; }} to {{ opacity: 1; }} }}
"""
    if preset:
        css = open(ANIMATE_CSS).read() + css + f":root {{ --animate-duration: {max(a['dur'], 1) * ms:.3f}ms; }}"
    return f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style></head><body><div id="t">{"".join(spans)}</div></body></html>'


class CSSRenderer:
    def __init__(self, tmp_dir=os.path.join(KT_TMP, 'kt_css')):
        from playwright.sync_api import sync_playwright
        os.makedirs(tmp_dir, exist_ok=True)
        self.tmp = os.path.join(tmp_dir, f'page_{os.uname().nodename}_{os.getpid()}.html')
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(args=['--allow-file-access-from-files', '--disable-gpu', '--font-render-hinting=none',
                                                     '--disable-lcd-text', '--force-color-profile=srgb'])
        self.page = None

    def render(self, prog):
        prog = fit_size(copy.deepcopy(prog))
        W, H = prog['canvas']
        if self.page is None or self.page.viewport_size != dict(width=W, height=H):
            if self.page is not None:
                self.page.close()
            self.page = self.browser.new_page(viewport=dict(width=W, height=H), device_scale_factor=1)
        open(self.tmp, 'w').write(html(prog))
        self.page.goto('file://' + self.tmp)
        self.page.evaluate('document.fonts.ready.then(() => 1)')
        frames = []
        for f in range(prog['T']):
            self.page.evaluate(f'document.getAnimations().forEach(a => {{ a.pause(); a.currentTime = {f * 1000.0 / prog["fps"]:.4f}; }})')
            png = self.page.screenshot(type='png', animations='allow')
            frames.append(cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)[..., ::-1])
        return np.stack(frames)

    def close(self):
        self.browser.close(); self.pw.stop()


_R = None


def render_css(prog):
    """Module-level renderer (one browser per process)."""
    global _R
    if _R is None:
        _R = CSSRenderer()
    return _R.render(prog)


def _make(args):
    src, dst = args
    prog = json.load(open(src))
    fr = render_css(prog)
    H, W = fr.shape[1:3]
    vw = cv2.VideoWriter(dst + '.mp4', cv2.VideoWriter_fourcc(*'mp4v'), prog['fps'], (W, H))
    for f in fr:
        vw.write(f[..., ::-1])
    vw.release()
    json.dump(dict(prog, renderer='chromium-css'), open(dst + '.json', 'w'), indent=1)
    return dst


if __name__ == '__main__':
    import glob
    from multiprocessing import Pool
    ap = argparse.ArgumentParser(description='render the programs of a test set with Chromium')
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(g, os.path.join(a.out, os.path.basename(g)[:-5])) for g in sorted(glob.glob(os.path.join(a.src, 'clip_*.json')))]
    jobs = [j for j in jobs if not os.path.exists(j[1] + '.json')]
    with Pool(a.procs) as p:
        for k, _ in enumerate(p.imap_unordered(_make, jobs)):
            if k % 20 == 0:
                print(k, flush=True)
    print('done', len(jobs))
