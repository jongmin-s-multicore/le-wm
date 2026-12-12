"""LeWM Stack Cube: the probes of stack_static.py and the nearest neighbours of stack_dup.py with repeated scenes kept apart.
The test split shows one scene (room background, green cube) in several episodes, and these episodes have almost the same embedding.
Random folds and the nearest neighbour over all episodes can therefore find the scene itself.
Scene: episodes whose first-frame room background (top third of the frame, 64 px) differs by less than 1 grey level per pixel.
usage: python -I stack_scenes.py, cwd = the folder that holds results/lewm_acwm and data/acwm_phys (as for the other scripts here)"""
import subprocess, numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
d = np.load('results/lewm_acwm/eval_stack_cube.npz', allow_pickle=True)
root = 'data/acwm_phys/rigid_dynamics/stack_cube'
def video(path, size, only_first):
    vf = ('select=eq(n\\,0),' if only_first else '') + f'scale={size}:{size}:flags=area'
    raw = subprocess.run(['ffmpeg', '-loglevel', 'error', '-i', path, '-vf', vf] + (['-vframes', '1'] if only_first else [])
                         + ['-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size, size, 3)
def centres(f):  # green x, y, yellow x, y; colour masks of stack_static.py
    f = f.astype(int); r, g, b = f[..., 0], f[..., 1], f[..., 2]
    ys, xs = np.mgrid[0:256, 0:256]
    return [(m * a).sum() / max(m.sum(), 1) for m in ((g > 70) & (r < 90) & (b < 90) & (g > r + 30), (r > 150) & (g > 150) & (b < 90)) for a in (xs, ys)]
B, P0, P1, corner = [], [], [], []
for name, split in zip(d['names'], d['split']):
    v = video(f'{root}/{split}/{name}', 256, False)
    P0.append(centres(v[0])); P1.append(centres(v[-1])); corner.append(v[0][:40, :40, 0].mean())
    B.append(video(f'{root}/{split}/{name}', 64, True)[0][:22].astype(np.float32).ravel())
B, P0, P1, corner = map(np.array, (B, P0, P1, corner))
Z = np.stack([np.asarray(e, dtype=np.float64).mean(0) for e in d['emb']]); n = len(Z); iu = np.triu_indices(n, 1)
Db, Dz = cdist(B, B, 'cityblock') / B.shape[1], cdist(Z, Z)
same = Db < 1; scene = np.unique(same.argmax(1), return_inverse=True)[1]; k = scene.max() + 1
assert (same == (scene[:, None] == scene[None])).all()  # the rule gives groups without chains
print(f'{n} episodes, {k} scenes; {(np.bincount(scene)[scene] > 1).sum()} episodes share their scene with another one. '
      f'Background difference within a scene at most {Db[same].max():.2f}, between scenes at least {Db[~same].min():.2f} grey levels')
Dg, Dy = cdist(P0[:, :2], P0[:, :2]), cdist(P0[:, 2:], P0[:, 2:]); s, y = same[iu], Dy[iu] < 1
print(f'green cube start within a scene: at most {Dg[same].max():.2f} px apart (256 px frame)')
for lab, m in (('same scene, same yellow start', s & y), ('same scene, other yellow start', s & ~y), ('other scene', ~s)):
    print(f'  embedding distance, {lab:31s} {m.sum():6d} pairs, median {np.median(Dz[iu][m]):.2f}')
nn = np.where(same, np.inf, Dz).argmin(1)
print(f'room-background difference to the nearest embedding of another scene: median {np.median(Db[np.arange(n), nn]):.1f} | all pairs of different scenes: median {np.median(Db[iu][~s]):.1f}')
yellow = np.hypot(*(P1 - P0)[:, 2:].T) > np.hypot(*(P1 - P0)[:, :2].T)  # which cube moved
still, start, end = (np.where(yellow[:, None], a, b) for a, b in ((P0[:, :2], P0[:, 2:]), (P0[:, 2:], P0[:, :2]), (P1[:, 2:], P1[:, :2])))
one = np.unique(scene, return_index=True)[1]
def r2(t, idx, cv, groups=None):
    p = cross_val_predict(RidgeCV(alphas=np.logspace(-2, 4, 25)), Z[idx], t[idx], cv=cv, groups=groups)
    return 1 - ((p - t[idx]) ** 2).sum() / ((t[idx] - t[idx].mean()) ** 2).sum()
print('R2 of a ridge probe on the episode-mean embedding, mean over 5 fold seeds')
print(f'  {"":22s} random folds | one scene in one fold | one episode per scene (n = {k})')
for lab, t in (('stationary cube x', still[:, 0]), ('stationary cube y', still[:, 1]), ('moved cube start x', start[:, 0]), ('moved cube start y', start[:, 1]),
               ('moved cube end x', end[:, 0]), ('moved cube end y', end[:, 1]), ('room corner mean R', corner)):
    a, b, c = (np.mean([r2(t, i, cv(5, shuffle=True, random_state=q), g) for q in range(5)]) for i, cv, g in
               ((np.arange(n), KFold, None), (np.arange(n), GroupKFold, scene), (one, KFold, None)))
    print(f'  {lab:22s} {a:12.2f} | {b:21.2f} | {c:21.2f}')
