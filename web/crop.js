// Kärpimine ja pööramine. Raam (box) on pööratud pildi raamistikus, suhtarvudena 0..1.
class Cropper {
  constructor(canvas) {
    this.c = canvas;
    this.img = null;
    canvas.addEventListener("pointerdown", e => this.down(e));
    canvas.addEventListener("pointermove", e => this.move(e));
    canvas.addEventListener("pointerup", () => { this.drag = null; });
    canvas.addEventListener("pointercancel", () => { this.drag = null; });
  }

  load(bitmap) {
    this.img = bitmap;
    this.quarter = 0;
    this.fine = 0;
    this.box = { x0: 0, y0: 0, x1: 1, y1: 1 };
    this.draw();
  }

  setAngle(quarter, fine) {
    this.quarter = (quarter + 4) % 4;
    this.fine = fine;
    // pööratud pildi suurim täisnurkne osa, et mustad nurgad raami ei jääks
    const { W, H, a } = this.frame(), w = this.img.width, h = this.img.height;
    const s = Math.abs(Math.sin(a)), c = Math.abs(Math.cos(a)), wide = w >= h;
    const long = wide ? w : h, short = wide ? h : w;
    let iw, ih;
    if (short <= 2 * s * c * long || Math.abs(s - c) < 1e-9) {
      const x = short / 2;
      [iw, ih] = wide ? [x / s, x / c] : [x / c, x / s];
    } else {
      const d = c * c - s * s;
      iw = (w * c - h * s) / d;
      ih = (h * c - w * s) / d;
    }
    const fx = Math.min(1, iw / W) / 2, fy = Math.min(1, ih / H) / 2;
    this.box = { x0: .5 - fx, y0: .5 - fy, x1: .5 + fx, y1: .5 + fy };
    this.draw();
  }

  frame() {
    const a = (this.quarter * 90 + this.fine) * Math.PI / 180;
    const s = Math.abs(Math.sin(a)), c = Math.abs(Math.cos(a));
    return { a, W: this.img.width * c + this.img.height * s, H: this.img.width * s + this.img.height * c };
  }

  paint(ctx, k) {  // kogu pööratud pilt mõõtkavas k
    const { a, W, H } = this.frame();
    ctx.save();
    ctx.scale(k, k);
    ctx.translate(W / 2, H / 2);
    ctx.rotate(a);
    ctx.drawImage(this.img, -this.img.width / 2, -this.img.height / 2);
    ctx.restore();
  }

  draw() {
    if (!this.img) return;
    const { W, H } = this.frame(), dpr = devicePixelRatio || 1;
    const room = this.c.parentElement.clientWidth || 340;
    const k = Math.min(room / W, 380 / H);
    this.w = W * k;
    this.h = H * k;
    this.c.width = Math.round(this.w * dpr);
    this.c.height = Math.round(this.h * dpr);
    this.c.style.width = this.w + "px";
    this.c.style.height = this.h + "px";
    const g = this.c.getContext("2d");
    g.scale(dpr, dpr);
    this.paint(g, k);
    const { x0, y0, x1, y1 } = this.box, X = x0 * this.w, Y = y0 * this.h, w = (x1 - x0) * this.w, h = (y1 - y0) * this.h;
    g.fillStyle = "rgb(12 26 19 / .62)";
    g.beginPath();
    g.rect(0, 0, this.w, this.h);
    g.rect(X, Y, w, h);
    g.fill("evenodd");
    g.strokeStyle = "#ff4fa3";
    g.lineWidth = 2;
    g.strokeRect(X + 1, Y + 1, w - 2, h - 2);
    g.lineWidth = 5;
    for (const [cx, cy, sx, sy] of [[X, Y, 1, 1], [X + w, Y, -1, 1], [X + w, Y + h, -1, -1], [X, Y + h, 1, -1]]) {
      g.beginPath();
      g.moveTo(cx + sx * 16, cy + sy * 2.5);
      g.lineTo(cx + sx * 2.5, cy + sy * 2.5);
      g.lineTo(cx + sx * 2.5, cy + sy * 16);
      g.stroke();
    }
  }

  pos(e) {
    const r = this.c.getBoundingClientRect();
    return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
  }

  hit(e) {  // mis servi osuti haarab
    const [x, y] = this.pos(e), b = this.box, rx = 14 / this.w, ry = 14 / this.h;
    if (x < b.x0 - rx || x > b.x1 + rx || y < b.y0 - ry || y > b.y1 + ry) return null;
    const m = {};
    if (Math.abs(x - b.x0) < rx) m.x = "x0"; else if (Math.abs(x - b.x1) < rx) m.x = "x1";
    if (Math.abs(y - b.y0) < ry) m.y = "y0"; else if (Math.abs(y - b.y1) < ry) m.y = "y1";
    if (!m.x && !m.y) m.all = true;
    return m;
  }

  down(e) {
    if (!this.img) return;
    this.c.setPointerCapture(e.pointerId);
    const [x, y] = this.pos(e), b = this.box;
    let m = this.hit(e);
    // terve pildi raami sees (või väljaspool raami) lohistamine tõmbab uue raami
    const full = b.x1 - b.x0 > .98 && b.y1 - b.y0 > .98;
    if (!m || (m.all && full)) m = { fresh: true };
    this.drag = { m, x, y, box: { ...b } };
  }

  move(e) {
    if (!this.img) return;
    if (!this.drag) {
      const m = this.hit(e);
      this.c.style.cursor = !m ? "crosshair" : m.all ? "move" : m.x && m.y
        ? ((m.x === "x0") === (m.y === "y0") ? "nwse-resize" : "nesw-resize") : m.x ? "ew-resize" : "ns-resize";
      return;
    }
    const clamp = v => Math.min(1, Math.max(0, v));
    const [px, py] = this.pos(e), { m, x, y, box: o } = this.drag, b = this.box;
    const mx = 24 / this.w, my = 24 / this.h;
    if (m.fresh) {
      if (Math.abs(px - x) < mx || Math.abs(py - y) < my) return;
      const cx = clamp(px), cy = clamp(py), sx = clamp(x), sy = clamp(y);
      this.box = { x0: Math.min(sx, cx), x1: Math.max(sx, cx), y0: Math.min(sy, cy), y1: Math.max(sy, cy) };
    } else if (m.all) {
      const dx = Math.min(1 - o.x1, Math.max(-o.x0, px - x)), dy = Math.min(1 - o.y1, Math.max(-o.y0, py - y));
      this.box = { x0: o.x0 + dx, x1: o.x1 + dx, y0: o.y0 + dy, y1: o.y1 + dy };
    } else {
      if (m.x === "x0") b.x0 = Math.min(clamp(px), b.x1 - mx);
      if (m.x === "x1") b.x1 = Math.max(clamp(px), b.x0 + mx);
      if (m.y === "y0") b.y0 = Math.min(clamp(py), b.y1 - my);
      if (m.y === "y1") b.y1 = Math.max(clamp(py), b.y0 + my);
    }
    this.draw();
  }

  async blob(maxSide = 2400) {
    const { W, H } = this.frame(), b = this.box;
    const w = (b.x1 - b.x0) * W, h = (b.y1 - b.y0) * H, k = Math.min(1, maxSide / Math.max(w, h));
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(w * k));
    c.height = Math.max(1, Math.round(h * k));
    const g = c.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.translate(-b.x0 * W * k, -b.y0 * H * k);
    this.paint(g, k);
    return new Promise(r => c.toBlob(r, "image/jpeg", .95));
  }
}
