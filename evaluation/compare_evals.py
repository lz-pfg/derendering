"""print summary + medians of eval_premise outputs side by side: python compare_evals.py name=path ..."""
import sys, json, numpy as np
for arg in sys.argv[1:]:
    n, p = arg.split('=')
    d = json.load(open(p)); s = d['summary']['vlm']; R = d['rows']['vlm']
    med = lambda k: np.median([r[k] for r in R if r.get(k) is not None])
    print(f"{n:10s} font {s['font']:.3f} easing {s['easing']:.3f} stagger {s['stagger_exact']:.3f} dur {s['dur_err']:.2f} tracks {s['tracks_f1']:.3f} "
          f"size {s['size_exact']:.3f} ls {s['ls_exact']:.3f} col {s['color_err']:.1f} fx {s['fx_acc']:.3f} | "
          f"psnr med {med('psnr'):.2f} ret {med('psnr_retarget'):.2f} mo {med('psnr_motion_only'):.2f}")
