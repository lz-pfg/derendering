"""Render a Lottie JSON with lottie-web (third_party/lottie_web/lottie.min.js, the reference Bodymovin player) in headless Chromium
(same playwright setup as renderer/kt_css.py). Needed for After Effects text layers with text animators, which rlottie ignores.
Canvas renderer, transparent background; frames come back as RGBA float32 in [0, 1] at scale s of the composition size.
LW().frames(L, idx, s) -> (len(idx), H*s, W*s, 4)"""
import os, json, base64
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault('PLAYWRIGHT_BROWSERS_PATH', os.path.join(HERE, '..', 'third_party', 'pw_browsers'))
LIB = os.path.join(HERE, '..', 'third_party', 'lottie_web', 'lottie.min.js')
PAGE = '<!doctype html><html><head><meta charset="utf-8"><style>html,body{margin:0;background:transparent}</style></head><body><div id="c"></div></body></html>'
JS_LOAD = """([data, w, h]) => new Promise(res => {
  const c = document.getElementById('c'); c.innerHTML = ''; c.style.width = w + 'px'; c.style.height = h + 'px';
  if (window.anim) window.anim.destroy();
  window.anim = lottie.loadAnimation({container: c, renderer: 'canvas', loop: false, autoplay: false, animationData: data,
                                      rendererSettings: {clearCanvas: true, preserveAspectRatio: 'xMidYMid meet'}});
  window.anim.addEventListener('DOMLoaded', () => res(window.anim.totalFrames));
  if (window.anim.isLoaded) res(window.anim.totalFrames);
  setTimeout(() => res(-1), 20000); })"""
JS_FRAME = """(f) => { window.anim.goToAndStop(f, true); const cv = document.querySelector('#c canvas');
  const d = cv.getContext('2d').getImageData(0, 0, cv.width, cv.height).data;
  let s = ''; const n = 0x8000; for (let i = 0; i < d.length; i += n) s += String.fromCharCode.apply(null, d.subarray(i, i + n));
  return [cv.width, cv.height, btoa(s)]; }"""


class LW:
    def __init__(self):
        from playwright.sync_api import sync_playwright
        self.pw = sync_playwright().start()
        self.browser = self.pw.chromium.launch(args=['--disable-gpu', '--force-color-profile=srgb'])
        self.page = self.browser.new_page(device_scale_factor=1)
        self.page.set_content(PAGE)
        self.page.add_script_tag(path=LIB)

    def load(self, L, s=1.0):
        n = self.page.evaluate(JS_LOAD, [L, int(round(L['w'] * s)), int(round(L['h'] * s))])
        if n < 0:
            raise RuntimeError('lottie-web did not load the animation in 20 s')
        return n

    def frames(self, L, idx, s=1.0):
        """idx = frame numbers relative to the animation start (ip)"""
        self.load(L, s)
        out = []
        for f in idx:
            w, h, b = self.page.evaluate(JS_FRAME, float(f))
            out.append(np.frombuffer(base64.b64decode(b), np.uint8).reshape(h, w, 4).astype(np.float32) / 255.)
        return np.stack(out)

    def close(self):
        self.browser.close(); self.pw.stop()


if __name__ == '__main__':                                  # smoke: contact strip of one file
    import sys, cv2
    L = json.load(open(sys.argv[1])); r = LW()
    n = int(r.load(L, 0.25)); A = r.frames(L, np.linspace(0, n - 1, 8).round(), 0.25)
    rgb = A[..., :3] * A[..., 3:] + (1 - A[..., 3:])
    cv2.imwrite(sys.argv[2], (np.concatenate(list(rgb), 1)[..., ::-1] * 255).astype(np.uint8)); r.close()
    print('frames', n, 'shape', A.shape, 'ink', float(A[..., 3].mean()))
