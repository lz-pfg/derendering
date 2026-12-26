"""De-rendering Stylized Texts (Shimoda et al., ICCV 2021; released code and weights font_100_unified) on our static test
images: the rest pose of each program drawn by Chromium, JPEG quality 75 (the images of experiments/absorption_static.py).
Effect presence = any detected text blob with the shadow / outline (stroke) visibility flag after the paper's post-refinement.
Run from the repo folder. python run_kt.py <img_glob> <out.json> [cpu|gpu] [shard nshard]"""
import os, sys, glob, json, time
import torch
sys.path.insert(0, os.getcwd())
from test import load_model
from src.io import transform_inputs
from src.modules.postprocess.vector import vectorize_postref


def main():
    files = sorted(glob.glob(sys.argv[1])); out = sys.argv[2]
    dev = torch.device('cpu' if len(sys.argv) > 3 and sys.argv[3] == 'cpu' else 'cuda:0')
    sh, nsh = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 1)
    res = json.load(open(out)) if os.path.exists(out) else {}
    model = load_model(dev)
    for f in files[sh::nsh]:
        k = os.path.splitext(os.path.basename(f))[0]
        if k in res:
            continue
        t0 = time.time()
        img_norm, img_orig, pil_img = transform_inputs(f, 640)
        img_norm, img_orig = img_norm.to(dev), img_orig.to(dev)
        img_size = torch.tensor([pil_img.size[1], pil_img.size[0]]).unsqueeze(0)
        with torch.no_grad():
            outs = model(img_norm, img_orig)
        n = len(outs[0].bbox_information.get_text_rectangle()[0])
        r = dict(blobs=n)
        if n:
            vd, _ = vectorize_postref(pil_img, (img_norm, None, img_size), outs, model.reconstractor, 200, dev=dev)
            vis = [v.get_data() for v in vd.effect_visibility]
            r.update(shadow=any(bool(v[0]) for v in vis), stroke=any(bool(v[3]) for v in vis), vis=[[bool(x) for x in v] for v in vis],
                     texts=[tb.text for tb in vd.tb_param])
        r['sec'] = time.time() - t0
        res[k] = r
        json.dump(res, open(out, 'w'), indent=1)
        print(k, r, flush=True)


if __name__ == '__main__':
    main()
