"""Command-line entry points for the modern workflow."""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import read_maps, pad_maps, write_maps, synthetic_maps


def prepare(args):
    import MDAnalysis as mda
    from MDAnalysis.lib.distances import distance_array
    if args.stride < 1:
        raise ValueError('Stride must be positive')
    maps, index = [], []
    for source, trajectory in enumerate(args.trajectories):
        u = mda.Universe(args.topology, trajectory)
        atoms = u.select_atoms(args.selection)
        if not len(atoms):
            raise ValueError('Empty atom selection')
        for ts in u.trajectory[::args.stride]:
            box = ts.dimensions if ts.dimensions is not None and np.all(ts.dimensions[:3] > 0) else None
            maps.append(distance_array(atoms.positions, atoms.positions, box=box))
            index.append((source, ts.frame))
    write_maps(args.output, np.asarray(maps, dtype=np.float32))
    np.savetxt(str(args.output) + '.frames.csv', index, fmt='%d', delimiter=',', header='trajectory_index,frame_index', comments='')


def train(args):
    import tensorflow as tf
    from sklearn.model_selection import train_test_split
    from .model import build_model
    tf.keras.utils.set_random_seed(args.seed)
    x = read_maps(args.input, args.rows, args.dataset)
    if args.epochs < 1 or args.batch_size < 1 or args.latent_dim < 1:
        raise ValueError('Epochs, batch size and latent dimension must be positive')
    train_idx, val_idx = train_test_split(np.arange(len(x)), test_size=args.validation, random_state=args.seed)
    scale = float(x[train_idx].max())
    if scale <= 0:
        raise ValueError('Training distance maximum must be positive')
    padded = pad_maps(x)
    normalized = np.clip(padded / scale, 0, 1)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    model = build_model(normalized.shape[1:], args.latent_dim)
    model.compile(optimizer=tf.keras.optimizers.RMSprop(learning_rate=.001, rho=.9, epsilon=1e-8))
    model(normalized[:1])
    h = model.fit(normalized[train_idx], validation_data=(normalized[val_idx], normalized[val_idx]), epochs=args.epochs, batch_size=args.batch_size)
    model.save_weights(str(out / 'model.weights.h5'))
    mean, logvar = model.encoder.predict(normalized, verbose=0)
    recon = model.decoder.predict(mean, verbose=0)[:, :x.shape[1], :x.shape[2], 0] * scale
    np.savez_compressed(out / 'predictions.npz', mean=mean, logvar=logvar, reconstructed=recon, original=x, train_idx=train_idx, val_idx=val_idx)
    (out / 'history.json').write_text(json.dumps(h.history, indent=2))
    metadata = vars(args).copy(); metadata.pop('func'); metadata.update(scale=scale, shape=list(x.shape), validation_clipped_fraction=float(np.mean(padded[val_idx] > scale)))
    (out / 'config.json').write_text(json.dumps(metadata, indent=2))


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    run = Path(args.run)
    with np.load(run / 'predictions.npz') as d:
        z, x, y, idx = (d[k] for k in ('mean','original','reconstructed','val_idx'))
    fig, ax = plt.subplots(1, 2, figsize=(8, 4), constrained_layout=True)
    vmax = x[idx[0]].max()
    for a, image, title in zip(ax, (x[idx[0]], y[idx[0]]), ('Original', 'Reconstructed')):
        im = a.imshow(image, vmin=0, vmax=vmax); a.set_title(title)
    fig.colorbar(im, ax=ax); fig.savefig(run / 'reconstruction.png', dpi=180); plt.close(fig)
    fig, ax = plt.subplots(); ax.scatter(z[:, 0], z[:, 1] if z.shape[1]>1 else np.zeros(len(z)), s=8); ax.set(xlabel='Latent 1', ylabel='Latent 2' if z.shape[1]>1 else 'Constant'); fig.savefig(run / 'latent.png', dpi=180); plt.close(fig)
    h = json.loads((run / 'history.json').read_text()); fig, ax = plt.subplots()
    for k in ('loss','val_loss'): ax.plot(np.arange(1,len(h[k])+1),h[k],label=k)
    ax.legend(); ax.set(xlabel='Epoch',ylabel='Loss'); fig.savefig(run / 'loss.png',dpi=180); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(required=True)
    s = sub.add_parser('synthetic'); s.add_argument('--output', required=True); s.add_argument('--frames',type=int,default=120); s.add_argument('--atoms',type=int,default=21); s.add_argument('--seed',type=int,default=42); s.set_defaults(func=lambda a:write_maps(a.output,synthetic_maps(a.frames,a.atoms,a.seed)))
    s = sub.add_parser('prepare'); s.add_argument('--topology',required=True); s.add_argument('--trajectories',nargs='+',required=True); s.add_argument('--selection',default='name CA'); s.add_argument('--stride',type=int,default=10); s.add_argument('--output',required=True); s.set_defaults(func=prepare)
    s = sub.add_parser('train'); s.add_argument('--input',required=True); s.add_argument('--output',required=True); s.add_argument('--rows',type=int); s.add_argument('--dataset'); s.add_argument('--epochs',type=int,default=4); s.add_argument('--batch-size',type=int,default=32); s.add_argument('--latent-dim',type=int,default=3); s.add_argument('--validation',type=float,default=.2); s.add_argument('--seed',type=int,default=42); s.set_defaults(func=train)
    s = sub.add_parser('plot'); s.add_argument('--run',required=True); s.set_defaults(func=plot)
    a=p.parse_args(); a.func(a)

if __name__ == '__main__':
    main()
