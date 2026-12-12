"""Opt-in optimizer and batch-membership audit for KV-only adaptation."""

import numpy as np

from .model_b_kv import head_schedule, host


def capture_raw(optimizer, parameters):
    active = optimizer.kv_adamw if optimizer.kv_adamw is not None else optimizer.muon
    indices = {p.name: i for i, p in enumerate(active.parameters)}
    return [(p.name, indices[p.name], host(p.grad).copy(),
             host(active.master_weights[indices[p.name]]).copy()) for p in parameters]


def summarize_updates(model, optimizer, captured, grad_norm):
    d = model.config.d_head
    schedules = list(head_schedule(model.config))
    rows = []
    adamw = optimizer.kv_adamw
    active = adamw if adamw is not None else optimizer.muon
    for name, i, grad, before in captured:
        after = host(active.master_weights[i])
        delta = before - after
        momentum = host(active.m[i])
        second_moment = host(adamw.v[i]) if adamw is not None else None
        layer = int(name.split('.')[1])
        if not (np.isfinite(after).all() and np.isfinite(momentum).all()
                and (second_moment is None or np.isfinite(second_moment).all())):
            raise FloatingPointError(f"Nonfinite KV optimizer state in {name}; no checkpoint published")
        for h, label in enumerate(schedules[layer][1]):
            cols = slice(h*d, (h+1)*d)
            g, u = grad[:, cols], delta[:, cols]
            ng, nu = float(np.linalg.norm(g)), float(np.linalg.norm(u))
            nw = float(np.linalg.norm(before[:, cols]))
            rows.append(dict(parameter=name, layer=layer, head=h, pattern=label,
                             raw_gradient_norm=ng, momentum_norm=float(np.linalg.norm(momentum[:, cols])),
                             update_norm=nu, relative_update=nu/nw if nw else None,
                             alignment=float(np.sum(g*u, dtype=np.float64)/(ng*nu)) if ng and nu else None,
                             share_of_squared_gradient_norm=(ng/grad_norm)**2 if grad_norm else None))
    return rows
