import { useEffect, useRef } from 'react';
import './MagneticSurface.css';

export default function MagneticSurface({
  children,
  className = '',
  style = {},
  magnet = 4.5,
  tilt = 3.2,
  clickable = false,
  onClick,
  as: Tag = 'div',
  ...rest
}) {
  const ref = useRef(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;

    const reduceMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduceMotion) return undefined;

    const cur = { tx: 0, ty: 0, rx: 0, ry: 0, scale: 1, alpha: 0, mx: 50, my: 50 };
    const vel = { tx: 0, ty: 0, rx: 0, ry: 0, scale: 0, alpha: 0 };
    const tgt = { tx: 0, ty: 0, rx: 0, ry: 0, scale: 1, alpha: 0, mx: 50, my: 50 };
    let raf = 0;

    const stepSpring = (k, stiffness, damping) => {
      const f = (tgt[k] - cur[k]) * stiffness;
      vel[k] = (vel[k] + f) * damping;
      cur[k] += vel[k];
      return Math.abs(tgt[k] - cur[k]) > 0.002 || Math.abs(vel[k]) > 0.002;
    };

    const tick = () => {
      raf = 0;
      let active = false;
      active = stepSpring('tx', 0.22, 0.72) || active;
      active = stepSpring('ty', 0.22, 0.72) || active;
      active = stepSpring('rx', 0.2, 0.72) || active;
      active = stepSpring('ry', 0.2, 0.72) || active;
      active = stepSpring('scale', 0.28, 0.64) || active;
      active = stepSpring('alpha', 0.2, 0.75) || active;
      cur.mx += (tgt.mx - cur.mx) * 0.28;
      cur.my += (tgt.my - cur.my) * 0.28;

      el.style.setProperty('--ms-tx', `${cur.tx.toFixed(2)}px`);
      el.style.setProperty('--ms-ty', `${cur.ty.toFixed(2)}px`);
      el.style.setProperty('--ms-rx', `${cur.rx.toFixed(2)}deg`);
      el.style.setProperty('--ms-ry', `${cur.ry.toFixed(2)}deg`);
      el.style.setProperty('--ms-scale', cur.scale.toFixed(4));
      el.style.setProperty('--ms-alpha', cur.alpha.toFixed(3));
      el.style.setProperty('--ms-x', `${cur.mx.toFixed(1)}%`);
      el.style.setProperty('--ms-y', `${cur.my.toFixed(1)}%`);

      if (active) raf = requestAnimationFrame(tick);
    };

    const wake = () => {
      if (!raf) raf = requestAnimationFrame(tick);
    };

    const onPointerMove = e => {
      const rect = el.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const nx = Math.max(-1, Math.min(1, ((e.clientX - rect.left) / rect.width) * 2 - 1));
      const ny = Math.max(-1, Math.min(1, ((e.clientY - rect.top) / rect.height) * 2 - 1));
      tgt.tx = nx * magnet;
      tgt.ty = ny * magnet;
      tgt.rx = -ny * tilt;
      tgt.ry = nx * tilt;
      tgt.mx = ((e.clientX - rect.left) / rect.width) * 100;
      tgt.my = ((e.clientY - rect.top) / rect.height) * 100;
      tgt.alpha = 1;
      if (tgt.scale === 1) tgt.scale = 1.008;
      wake();
    };

    const onPointerDown = () => {
      tgt.scale = 0.975;
      wake();
    };

    const onPointerUp = () => {
      tgt.scale = tgt.alpha > 0.5 ? 1.008 : 1;
      wake();
    };

    const onPointerLeave = () => {
      tgt.tx = 0;
      tgt.ty = 0;
      tgt.rx = 0;
      tgt.ry = 0;
      tgt.scale = 1;
      tgt.alpha = 0;
      wake();
    };

    el.addEventListener('pointermove', onPointerMove, { passive: true });
    el.addEventListener('pointerdown', onPointerDown, { passive: true });
    el.addEventListener('pointerup', onPointerUp, { passive: true });
    el.addEventListener('pointerleave', onPointerLeave, { passive: true });
    el.addEventListener('pointercancel', onPointerLeave, { passive: true });

    return () => {
      cancelAnimationFrame(raf);
      el.removeEventListener('pointermove', onPointerMove);
      el.removeEventListener('pointerdown', onPointerDown);
      el.removeEventListener('pointerup', onPointerUp);
      el.removeEventListener('pointerleave', onPointerLeave);
      el.removeEventListener('pointercancel', onPointerLeave);
    };
  }, [magnet, tilt]);

  return (
    <Tag
      ref={ref}
      className={`magnetic-surface ${clickable ? 'magnetic-surface--clickable' : ''} ${className}`.trim()}
      style={style}
      onClick={onClick}
      {...rest}
    >
      <span className="magnetic-surface__fx magnetic-surface__spot" aria-hidden="true" />
      <span className="magnetic-surface__fx magnetic-surface__border" aria-hidden="true" />
      {children}
    </Tag>
  );
}
