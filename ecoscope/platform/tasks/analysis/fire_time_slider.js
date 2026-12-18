// Time slider for the fire maps (added by add_fire_time_slider in _burned_area.py), on the workflow's own deck.gl page.
// Needs: D (the data the task embeds; D.metric is years_burned or years_since_fire) and deckInstance (the page).
(() => {
  const T = D.months.length, MON = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const yOf = i => +D.months[i].slice(0, 4), mOf = i => +D.months[i].slice(5);
  const years = [...new Set(D.months.map(m => +m.slice(0, 4)))];
  const fmt = i => `${MON[mOf(i) - 1]} ${yOf(i)}`;
  const span = y => [D.months.findIndex(m => +m.slice(0, 4) === y), D.months.findLastIndex(m => +m.slice(0, 4) === y)];

  let frames, FW, FH, aoi;
  const TSF = D.metric === 'years_since_fire', MONTH = D.metric === 'burned_by_month';  // else fire frequency (years burned)
  // The yearly pictures are 8-bit grayscale PNGs, some with alpha. Unpacked by hand: Safari colour-converts grayscale images drawn to a canvas,
  // which turns every empty pixel into a 1 (a fake burn) and shifts the months.
  let buf = new Uint8Array(0);
  async function readGray(src) {
    const b = new Uint8Array(await (await fetch(src)).arrayBuffer()), dv = new DataView(b.buffer), idat = [];
    let w, h, n;  // n: bytes per pixel
    for (let p = 8; p < b.length;) {
      const len = dv.getUint32(p), type = String.fromCharCode(...b.subarray(p + 4, p + 8));
      if (type === 'IHDR') { w = dv.getUint32(p + 8); h = dv.getUint32(p + 12); n = {0: 1, 4: 2}[b[p + 17]]; if (b[p + 16] !== 8 || !n || b[p + 20]) throw new Error('pictures must be 8-bit grayscale, not interlaced'); }
      else if (type === 'IDAT') idat.push(b.subarray(p + 8, p + 8 + len));
      p += 12 + len;
    }
    const raw = new Uint8Array(await new Response(new Blob(idat).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
    const W = w * n, un = buf.length >= W * h ? buf : (buf = new Uint8Array(W * h));  // one buffer reused for every frame
    for (let y = 0; y < h; y++) {  // undo each row's PNG filter (one check per row, not per pixel: this runs ~200M times)
      const f = raw[y * (W + 1)], r = y * (W + 1) + 1 - y * W, o = y * W, e = o + W;
      if (f === 0) un.set(raw.subarray(r + o, r + e), o);
      else if (f === 1) for (let x = o; x < e; x++) un[x] = raw[r + x] + (x - o >= n ? un[x - n] : 0);
      else if (f === 2) for (let x = o; x < e; x++) un[x] = raw[r + x] + (y ? un[x - W] : 0);
      else if (f === 3) for (let x = o; x < e; x++) un[x] = raw[r + x] + (((x - o >= n ? un[x - n] : 0) + (y ? un[x - W] : 0)) >> 1);
      else for (let x = o; x < e; x++) {
        const a = x - o >= n ? un[x - n] : 0, up = y ? un[x - W] : 0, c = x - o >= n && y ? un[x - W - n] : 0;
        const q = a + up - c, pa = Math.abs(q - a), pb = Math.abs(q - up), pc = Math.abs(q - c);
        un[x] = raw[r + x] + (pa <= pb && pa <= pc ? a : pb <= pc ? up : c);
      }
    }
    const at = [], month = [];  // only burned pixels are kept: their index and the month of the year's first burn
    for (let i = 0; i < w * h; i++) { const v = un[i * n]; if (v && (n === 1 || un[i * 2 + 1])) { at.push(i); month.push(v); } }
    return {w, h, at: Uint32Array.from(at), month: Uint8Array.from(month)};
  }
  // D.bands (fire frequency): one picture per year, value = month of that year's first burn (0 = none).
  // D.days (time since fire): one picture per month, value = burn day counted from the 1st of the month, + D.off (0 = none).
  const decode = async () => {
    const f = [];
    for (const src of TSF || MONTH ? D.days : D.bands) { const {w, h, at, month} = await readGray(src); FW = w; FH = h; f.push({at, month}); }
    if (D.aoi) { const {at, month: a} = await readGray(D.aoi); aoi = new Uint8Array(FW * FH); for (let n = 0; n < at.length; n++) aoi[at[n]] = a[n]; }  // 255 inside the AOI, less where its outline cuts a pixel
    return frames = f;
  };
  // The workflow's own "years burned" map, counted only up to the chosen month, in the workflow's colours.
  // Two burns in one year count once, as in the workflow.
  // The class of a value: how many of the workflow's lower class edges after the first it reaches (D.edges, from Python).
  const EDGES = D.edges, classOf = v => { let c = 0; for (let e = 1; e < EDGES.length; e++) if (v >= EDGES[e]) c++; return c; };
  let cnt;
  function composeFreq(i) {  // years burned up to month i: every earlier year it burned, plus this year if it burned by this month
    if (!TCOL) readColours();
    cnt ??= new Uint8Array(FW * FH); cnt.fill(0);
    const Y = yOf(i), M = mOf(i);
    D.years.forEach((y, k) => {
      if (y > Y) return;
      const {at, month} = frames[k];
      for (let n = 0; n < at.length; n++) if (y < Y || month[n] <= M) cnt[at[n]]++;
    });
    const out = new ImageData(FW, FH), o = out.data;
    seenReset();
    for (let q = 0; q < cnt.length; q++) if (cnt[q]) {
      const n = classOf(cnt[q]), c = TCOL[n], a = aoi ? aoi[q] : 255, k = q * 4;  // faded where the outline cuts the pixel, as in the workflow
      o[k] = c[0]; o[k + 1] = c[1]; o[k + 2] = c[2]; o[k + 3] = a; if (a) SEEN[n] = 1;
    }
    return out;
  }
  // Time since fire, as the workflow counts it: years from each pixel's last burn to the end of the chosen month,
  // in its classes (< 1, 1–2, 2–5, 5–10, 10–15, 15–20, 20+). Inside the AOI, never burned so far gets the "No fire since" grey.
  const DAY = 864e5;
  // The period's end at month i: the last instant of that month, or for the last month the workflow's own end (which
  // may fall mid-month), so the last month is exactly the workflow's map.
  // Months end on the user's clock (D.tz_ms: their offset from UTC), as the workflow's period does.
  const untilOf = i => i === T - 1 ? D.until_ms : Date.UTC(yOf(i), mOf(i), 1) - D.tz_ms - 1;
  let last, TCOL, GREY;
  // The fire legend: the title Python wrote for the full period, and the rows under it (other legends on the map are left alone).
  let LT;
  const legendTitle = () => LT?.isConnected ? LT : (LT = [...container.querySelectorAll('.ecoscope-legend-widget .legend-title')].find(e => e.textContent === D.titles[T - 1]));
  const legendRows = () => [...(legendTitle()?.nextElementSibling?.querySelectorAll('li') ?? [])];
  function readColours() {  // every class's colour (whatever palette was chosen): from D.classes, as the legend lists only those drawn
    const rgba = s => { const v = s.match(/[\d.]+/g).map(Number); return [v[0], v[1], v[2], Math.round((v[3] ?? 1) * 255)]; };
    if (MONTH) return void (TCOL = [rgba(legendRows()[0].querySelector('span').style.background)]);  // its legend's one colour
    TCOL = D.classes.colors.map(rgba); GREY = D.classes.unburned ? rgba(D.classes.unburned.color) : null;
  }
  // The classes drawn in the last picture made (the grey last), so the legend lists only what is on the map, as the workflow's does.
  let SEEN;
  const seenReset = () => (SEEN ??= new Uint8Array(TCOL.length + 1)).fill(0);
  function composeTsf(i) {
    if (!TCOL) readColours();
    last ??= new Int32Array(FW * FH); last.fill(0);  // day number (days since 1970) of each pixel's latest burn so far; 0 = none
    for (let j = 0; j <= i; j++) {
      const {at, month: code} = frames[j], base = Date.UTC(yOf(j), mOf(j) - 1, 1) / DAY - D.off;
      for (let n = 0; n < at.length; n++) { const d = base + code[n]; if (d > last[at[n]]) last[at[n]] = d; }
    }
    const until = untilOf(i), out = new ImageData(FW, FH), o = out.data, put = (q, c, a) => { const k = q * 4; o[k] = c[0]; o[k + 1] = c[1]; o[k + 2] = c[2]; o[k + 3] = a; };
    seenReset();
    for (let q = 0; q < last.length; q++) {
      const a = aoi[q]; if (!a) continue;  // outside the AOI
      if (last[q]) {
        const n = classOf((until - last[q] * DAY) / (365.25 * DAY));
        put(q, TCOL[n], a); SEEN[n] = 1;
      } else if (GREY) {
        const g = Math.min(GREY[3], a);  // Earth Engine keeps the smaller of the grey's opacity and the pixel's share inside the outline
        put(q, GREY, g); if (g) SEEN[TCOL.length] = 1;
      }
    }
    return out;
  }
  // Burned area by month: only the pixels with a burn date in month i, in the colour of the legend's one row.
  function composeMonth(i) {
    if (!TCOL) readColours();
    const c = TCOL[0], out = new ImageData(FW, FH), o = out.data, {at} = frames[i];
    for (let n = 0; n < at.length; n++) { const q = at[n], k = q * 4; o[k] = c[0]; o[k + 1] = c[1]; o[k + 2] = c[2]; o[k + 3] = aoi[q]; }  // faded where the outline cuts the pixel
    return out;
  }
  let original = null, hidden = false;  // the workflow's own picture and opacity, put back when the slider is hidden
  function showOriginal() {
    hidden = true; pending = null; if (!original?.image) return;
    deckInstance.setProps({layers: deckInstance.props.layers.map(l => isFire(l) ? l.clone(original) : l)});
  }
  const isFire = l => l && l.props.bounds && l.props.image !== undefined && !String(l.id).startsWith('PolygonLayer');
  let pending = null, busy = false;
  // The map draws pictures with plain (not premultiplied) alpha; a premultiplied one darkens semi-transparent pixels, like the TSF grey.
  // shortcut: Safari ignores premultiplyAlpha for ImageData, so there the TSF grey is darker while the slider is shown;
  // going through a PNG fixes it but costs ~10-20 ms a month, so Chrome's speed wins.
  const RAW = {premultiplyAlpha: 'none', colorSpaceConversion: 'none'};
  async function paint(i) {  // only the latest month asked for is drawn, so dragging never lags
    pending = i; hidden = false; if (busy || !frames) return; busy = true;
    try { while (pending !== null) {
      await new Promise(r => requestAnimationFrame(r));  // let the ruler follow the pointer before the next redraw
      const j = pending; pending = null;
      if (!original) {  // the picture as the page first set it, decoded once (the layer's own copy is freed once replaced)
        const f = deckInstance.props.layers.find(isFire), html = [...document.scripts].map(x => x.textContent).join('');
        const m = html.match(/"@@type":\s*"BitmapLayer"[\s\S]*?"image":\s*"(data:image\/[a-z]+;base64,[^"]+)"/);
        original = {image: m ? await createImageBitmap(await (await fetch(m[1])).blob(), RAW) : null, opacity: f.props.opacity ?? 1};
      }
      const image = await createImageBitmap(MONTH ? composeMonth(j) : TSF ? composeTsf(j) : composeFreq(j), RAW);
      if (hidden) break;  // the slider was hidden while this month was drawing: leave the original in place
      deckInstance.setProps({layers: deckInstance.props.layers.map(l => isFire(l) ? l.clone({image, opacity: original.opacity}) : l)});
      if (!MONTH) showRows(SEEN);
    } } finally { busy = false; }
  }

  // --- the control: a slim glass pill at the top centre; a clock button under the camera icon shows and hides it ---
  const I = {  // 16px line icons
    play: '<svg viewBox="0 0 16 16" width="10" height="10"><path d="M4 2.5v11l9-5.5z" fill="currentColor"/></svg>',
    pause: '<svg viewBox="0 0 16 16" width="10" height="10"><path d="M4 2.5h3v11H4zM9 2.5h3v11H9z" fill="currentColor"/></svg>',
    prev: '<svg viewBox="0 0 16 16" width="12" height="12"><path d="M10 3 5 8l5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    next: '<svg viewBox="0 0 16 16" width="12" height="12"><path d="m6 3 5 5-5 5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    clockPlay: '<svg viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 7v5l2 2"/><path d="M17 22l5 -3l-5 -3l0 6"/><path d="M13.017 20.943a9 9 0 1 1 7.831 -7.292"/></svg>',  // Tabler icons, MIT
  };
  const css = `
  .pill{--ink:#15171a;--mute:rgba(21,23,26,.6);--rail:rgba(21,23,26,.14);--tick:rgba(21,23,26,.32);--glass:rgba(255,255,255,.5);--edge:rgba(255,255,255,.7);
        --btn:#15171a;--btnInk:#fff;--accent:#ff5a1f;--fill:rgba(255,90,31,.32);--hover:rgba(21,23,26,.07);
        position:absolute;z-index:2;box-sizing:border-box;height:38px;padding:0 8px 0 5px;border-radius:19px;display:flex;align-items:center;gap:2px;
        background:var(--glass);backdrop-filter:blur(14px) saturate(1.5);-webkit-backdrop-filter:blur(14px) saturate(1.5);
        border:1px solid var(--edge);box-shadow:0 4px 16px rgba(0,0,0,.16);
        font:12px/1.2 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);user-select:none;-webkit-user-select:none;touch-action:none;cursor:grab}
  .pill.moving{cursor:grabbing;box-shadow:0 10px 28px rgba(0,0,0,.28)}
  .pill.moving *{cursor:grabbing!important}
  .pill button{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;display:grid;place-items:center}
  .pill button:focus-visible,.pill .knob:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
  .pill .ib{width:22px;height:22px;border-radius:11px;color:var(--mute)}
  .pill .ib:hover{background:var(--hover);color:var(--ink)}
  .pill .play{width:26px;height:26px;border-radius:13px;background:var(--btn);color:var(--btnInk);margin-right:2px}
  .pill .speed{min-width:28px;height:20px;padding:0 5px;margin-left:0;border-radius:10px;border:1px solid var(--rail)!important;font-size:10.5px;font-weight:600;color:var(--mute);font-variant-numeric:tabular-nums}
  .pill .speed:hover{background:var(--hover);color:var(--ink)}
  .pill .when{display:flex;flex-direction:column;align-items:center;min-width:64px;padding:0 2px}
  .pill .when b{font-size:12px;font-weight:600;letter-spacing:.01em;font-variant-numeric:tabular-nums;white-space:nowrap}
  .pill .when small{font-size:10px;color:var(--mute);font-variant-numeric:tabular-nums;white-space:nowrap;margin-top:1px}
  .pill .open{width:var(--tw);display:flex;align-items:center;gap:6px;flex:none;align-self:stretch}
  .pill .back{height:20px;padding:0 7px 0 4px;border-radius:10px;border:1px solid var(--rail);font-size:10.5px;font-weight:600;white-space:nowrap;display:flex;gap:1px;margin-left:8px}
  .pill .back:hover{background:var(--hover)}
  .pill .track .knob{cursor:zoom-in}
  .pill.zoomed .track .knob{cursor:zoom-out}
  .pill.zoomed .tape{-webkit-mask-image:none;mask-image:none} .pill.zoomed .tw{margin-left:4px}
  .pill .tw{position:relative;flex:1;min-width:120px;margin:0 8px 0 8px;align-self:stretch}
  .pill .tape{position:absolute;inset:0;overflow:hidden;
        -webkit-mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent);mask-image:linear-gradient(90deg,transparent,#000 12%,#000 88%,transparent)}
  .pill .track{position:absolute;left:0;right:0;top:1.5px;height:20px;cursor:grab;touch-action:none}
  .pill .rail{position:absolute;left:0;right:0;top:11.5px;height:1px;background:var(--rail)}
  .pill .mt{position:absolute;top:12.5px;width:1px;height:3px;background:var(--tick)}
  .pill .mt.q{height:4px}
  .pill .mt.y{top:6.5px;height:9px;background:var(--mute)}
  .pill .knob{position:absolute;top:3.5px;width:13px;height:13px;margin-left:-6.5px;border-radius:50%;background:#fff;border:2.5px solid var(--accent);box-sizing:border-box;
        box-shadow:0 1px 3px rgba(0,0,0,.3);cursor:grab}
  .pill .track.dragging,.pill .track.dragging .knob{cursor:grabbing}
  .pill .track.dragging .knob{box-shadow:0 0 0 5px rgba(255,90,31,.2),0 1px 3px rgba(0,0,0,.3)}
  .pill .bubble{position:absolute;bottom:23px;transform:translateX(-50%);background:rgba(16,18,22,.86);color:#fff;padding:2px 6px;border-radius:5px;white-space:nowrap;
        font-size:10.5px;font-weight:600;pointer-events:none;font-variant-numeric:tabular-nums;opacity:0}
  .pill .track.dragging .bubble{opacity:1}
  .pill .ticks{position:absolute;left:0;right:0;top:20px;height:11px;font-size:9.5px;color:var(--mute);font-variant-numeric:tabular-nums}
  .pill .ticks span{position:absolute;transform:translateX(-50%);white-space:nowrap;cursor:pointer}
  .pill .ticks span:hover{color:var(--ink);opacity:1!important}
  .pill .ticks span.now{color:var(--ink);font-weight:700}
  .pill.off{display:none} .pill:not(.placed),.ts-btn:not(.placed){visibility:hidden}  /* hidden until place() has put them by the widgets */
  .ts-btn{position:absolute;z-index:2;width:26px;height:26px;padding:0;border:0;border-radius:7px;background:#fff;color:#000;display:grid;place-items:center;cursor:pointer}  /* matches the camera button */
  .ts-btn svg{width:21px;height:21px;stroke-width:2.6}
  .ts-btn:focus-visible{outline:2px solid #ff5a1f;outline-offset:1px}
  .pill [hidden]{display:none!important}
  .pill.moving{transition:none}
  @media (prefers-reduced-motion:no-preference){.pill .knob{transition:box-shadow .15s}}
  @media print{.pill,.ts-btn{display:none!important}}`;
  document.head.insertAdjacentHTML('beforeend', `<style>${css}</style>`);
  const container = document.getElementById('deck-container');
  // deck-widget-save-image: the save-image button leaves elements with that class out of its picture, as it does itself
  const el = Object.assign(document.createElement('div'), {className: 'pill deck-widget-save-image'});
  el.innerHTML = `    <button class="play" aria-label="Play">${I.play}</button>
    <button class="ib prev" aria-label="Previous month">${I.prev}</button><span class="when"><b></b><small></small></span><button class="ib next" aria-label="Next month">${I.next}</button>
    <div class="open"><button class="back" hidden title="Back to all years"></button><div class="tw">
      <div class="tape"><div class="rail"></div><div class="tks"></div><div class="ticks"></div></div>
      <div class="track"><div class="bubble"></div><div class="knob" tabindex="0" role="slider" aria-label="Month" aria-valuemin="0" aria-valuemax="${T - 1}"></div></div></div></div>
    <button class="speed" title="Playback speed" aria-label="Playback speed 1 times">1×</button>`;
  const btn = Object.assign(document.createElement('button'), {className: 'ts-btn deck-widget-save-image', type: 'button', title: 'Hide the time slider', innerHTML: I.clockPlay});
  btn.setAttribute('aria-pressed', 'true');
  container.append(el, btn);
  for (const x of [el, btn]) for (const t of ['pointerdown', 'pointermove', 'pointerup', 'mousedown', 'mousemove', 'mouseup', 'touchstart', 'touchmove', 'touchend', 'click', 'dblclick', 'wheel', 'contextmenu'])
    x.addEventListener(t, e => e.stopPropagation());  // the slider sits inside the map: keep its clicks and drags from panning or zooming the map
  btn.onclick = e => {  // show or hide the slider, instantly
    const show = el.classList.contains('off');
    if (!show) { stop(); showOriginal(); setLegend(T - 1); if (!MONTH) showRows(); unlockLegend(); } else { setLegend(cur); paint(cur); }
    el.classList.toggle('off', !show); btn.setAttribute('aria-pressed', show); btn.title = show ? 'Hide the time slider' : 'Show the time slider';
    if (show) place();
  };
  const $ = q => el.querySelector(q), track = $('.track'), ticks = $('.ticks');

  // Where it sits: top centre, on the line of the clock button under the camera icon, clear of the north arrow
  // and the camera. Dragging it elsewhere overrides the centre spot.
  let moved = null;
  function place() {
    const box = container.getBoundingClientRect();
    const cam = container.querySelector('.top-right button')?.getBoundingClientRect();
    const na = container.querySelector('.ecoscope-north-arrow-widget')?.getBoundingClientRect();
    if (!cam || !na) return setTimeout(place, 200);  // widgets mount after the map loads
    if (!el.classList.contains('placed')) { el.classList.add('placed'); btn.classList.add('placed'); }  // once: the class watcher below calls place(), so re-adding would loop forever
    Object.assign(btn.style, {left: (cam.left - box.left) + 'px', top: (cam.bottom - box.top + 8) + 'px'});  // same size and column as the camera button, just below it
    const small = $('.open').offsetLeft + $('.speed').offsetWidth + 16;  // width without the track
    if (moved) {
      const tw = Math.max(200, Math.min(520, box.width - 24 - small));
      el.style.setProperty('--tw', tw + 'px');
      return Object.assign(el.style, {left: Math.max(4, Math.min(moved.x, box.width - small - tw - 8)) + 'px', top: moved.y + 'px'});
    }
    const mid = box.width / 2, half = Math.min(mid - (na.right - box.left) - 12, cam.left - box.left - 12 - mid);
    const tw = Math.max(160, Math.min(520, 2 * half - small));
    el.style.setProperty('--tw', tw + 'px');
    const w = small + tw, line = cam.bottom - box.top + 8 + 13;  // the button's middle
    Object.assign(el.style, {left: (mid - w / 2) + 'px', top: (line - 19) + 'px'});
  }
  new MutationObserver(() => { place(); setTimeout(render, 320); }).observe(el, {attributes: true, attributeFilter: ['class']});  // re-centre on open/close
  new ResizeObserver(() => place()).observe(container);

  // Drag the pill by any part that isn't a button or the track; double-click it to put it back.
  el.addEventListener('pointerdown', e => {
    if (e.target.closest('button, .track, .ticks span')) return;
    e.preventDefault();
    const box = container.getBoundingClientRect(), r = el.getBoundingClientRect(), dx = e.clientX - r.left, dy = e.clientY - r.top;
    el.setPointerCapture(e.pointerId); el.classList.add('moving');
    const mv = ev => { moved = {x: ev.clientX - box.left - dx, y: Math.max(4, Math.min(box.height - 42, ev.clientY - box.top - dy))}; place(); };
    el.addEventListener('pointermove', mv);
    el.addEventListener('pointerup', () => { el.removeEventListener('pointermove', mv); el.classList.remove('moving'); }, {once: true});
  });
  el.addEventListener('dblclick', e => { if (!e.target.closest('button, .track, .ticks span')) { moved = null; place(); } });

  // A ruler of months slides under a fixed marker. At either end the ruler stops and the marker walks to the edge.
  let cur = 0, pos = 0, dragging = false, anim = 0, zy = null, lo = 0, hi = T - 1;  // zy: the year zoomed into, or null  // pos: where the marker is, in months (fractional while dragging or gliding)
  const view = () => track.clientWidth || 400;
  // The marker travels the whole bar (left edge = first month, right edge = last); the ruler scrolls under it so the
  // marker always points at its month, and the months stream past as you drag.
  // Zoomed into a year, its months spread evenly across the whole bar and the ruler holds still.
  const EDGE = 10, inner = () => view() - 2 * EDGE, n = () => Math.max(1, hi - lo);
  let PX = 6;  // width of one month on the ruler
  const markerX = () => EDGE + inner() * (pos - lo) / n();
  const offset = () => (pos + 0.5) * PX - markerX();
  const posAt = clientX => lo + (clientX - track.getBoundingClientRect().left - EDGE) / inner() * n();
  function zoom(y) {
    zy = y; [lo, hi] = y ? span(y) : [0, T - 1];
    el.classList.toggle('zoomed', !!y);
    const b = $('.back'); b.hidden = !y; b.innerHTML = y ? I.prev.replace(/12/g, '9') + y : '';
    $('.knob').title = y ? 'Back to all years' : 'Zoom into this year';
    requestAnimationFrame(() => { pos = cur; render(); });  // after the chip has taken its space
  }
  function render() {
    PX = zy ? inner() / n() : 6;
    const W = view(), s = offset(), x = j => j * PX - s, mx = (pos + 0.5) * PX - s;
    let t = '';
    for (let j = Math.max(0, Math.floor(s / PX) - 1); j <= Math.min(T, Math.ceil((s + W) / PX)); j++) {
      const m = j < T ? mOf(j) : 1;
      t += `<i class="mt${m === 1 ? ' y' : m % 3 === 1 ? ' q' : ''}" style="left:${x(j)}px"></i>`;
    }
    $('.tks').innerHTML = t;
    Object.assign($('.rail').style, {left: x(0) + 'px', width: T * PX + 'px', right: 'auto'});  // the rail ends where the data ends
    let l = '';  // year names centred under their months, fading with distance from the marker
    if (zy) { for (let j = lo; j <= hi; j++) {  // zoomed: month names under their months
      if (j === cur || (PX >= 24 || mOf(j) % 3 === 1) && Math.abs(j - cur) > (PX >= 30 ? 0 : 1))  // every name if there's room, else quarters, never crowding the current one
        l += `<span data-j="${j}" class="${j === cur ? 'now' : ''}" style="left:${x(j) + PX / 2}px">${MON[mOf(j) - 1]}</span>`;
    } } else for (const y of years) {
      const [p, q] = span(y), c = (x(p) + x(q + 1)) / 2;
      if (c < -30 || c > W + 30) continue;
      const o = y === yOf(cur) ? 1 : Math.max(0.3, 1 - Math.abs(c - mx) / (W * 0.55));
      l += `<span data-y="${y}" class="${y === yOf(cur) ? 'now' : ''}" style="left:${c}px;opacity:${o.toFixed(2)}" title="Go to ${y}">${y}</span>`;
    }
    ticks.innerHTML = l;
    $('.knob').style.left = $('.bubble').style.left = mx + 'px';
  }
  const still = matchMedia('(prefers-reduced-motion: reduce)');
  function glide(to) {  // ease the ruler to month `to`
    cancelAnimationFrame(anim);
    if (still.matches) { pos = to; return render(); }
    const from = pos, t0 = performance.now(), ms = 240;
    const step = t => { const k = Math.min(1, (t - t0) / ms); pos = from + (to - from) * (1 - Math.pow(1 - k, 3)); render(); if (k < 1) anim = requestAnimationFrame(step); };
    anim = requestAnimationFrame(step);
  }
  // The legend follows the slider: "Number of years with fire, Nov 2000 – Jul 2016", "Years since fire, to Jul 2016"
  // or "Burned area, Jul 2016" (whose one row then gives that month's km², written like the workflow's legend).
  const title = i => D.titles[i], burnedLabel = i => D.labels[i];  // worded in Python, as the workflow's legend
  const labelOf = li => [...li.childNodes].reverse().find(n => n.textContent.trim());  // the row's text, after its colour swatch
  function unlockLegend() {  // hidden: give the legend back its own width and digits, exactly as the workflow drew it
    const box = container.querySelector('.ecoscope-legend-widget'); if (!box) return;
    box.style.minWidth = box.style.boxSizing = '';
    box.querySelectorAll('*').forEach(e => { e.style.fontVariantNumeric = ''; });
  }
  function setLegend(i) {
    const t = legendTitle();
    if (!t) return;
    const box = t.closest('.ecoscope-legend-widget'), rows = legendRows();
    if (!box.style.minWidth) {  // lock the box at its widest month so it doesn't jump while playing
      t.style.fontVariantNumeric = 'tabular-nums';  // every year the same width, so the widest month name is enough
      let w = 0;
      for (let j = MONTH ? 0 : Math.max(0, T - 12); j < T; j++) {  // by month the row's text changes too, so every month is measured
        t.textContent = title(j); if (MONTH) labelOf(rows[0]).textContent = burnedLabel(j);
        w = Math.max(w, box.getBoundingClientRect().width);
      }
      box.style.minWidth = Math.ceil(w) + 'px'; box.style.boxSizing = 'border-box';
    }
    t.textContent = title(i);
    if (MONTH) labelOf(rows[0]).textContent = burnedLabel(i);
  }
  // One row per class and the grey, in that order: the workflow's own rows, and for classes its map doesn't draw,
  // copies of one of them (an earlier month can draw a class the last one doesn't). Shows those drawn, or the workflow's own.
  let ROWS, OWN;
  function showRows(seen) {
    if (!ROWS) {
      const have = legendRows(); if (!have.length) return;  // nothing drawn on the map, nor in any earlier month
      const {labels, colors, unburned} = D.classes, all = labels.map((label, k) => [label, colors[k]]);
      if (unburned) all.push([unburned.label, unburned.color]);
      ROWS = all.map(([label]) => have.find(li => li.textContent.trim() === label) ?? have[0].cloneNode(true));
      ROWS.forEach((li, k) => { if (!have.includes(li)) { li.querySelector('span').style.background = all[k][1]; labelOf(li).textContent = all[k][0]; } });
      OWN = ROWS.map(li => have.includes(li));
      have[0].parentNode.append(...ROWS);  // class order
    }
    ROWS.forEach((li, k) => { li.style.display = (seen ?? OWN)[k] ? '' : 'none'; });
  }
  function update() {
    setLegend(cur);
    $('.when b').textContent = $('.bubble').textContent = fmt(cur);
    $('.when small').textContent = `${D.km2[cur].toLocaleString()} km²`;
    $('.knob').setAttribute('aria-valuenow', cur);
    $('.knob').setAttribute('aria-valuetext', `${fmt(cur)}, ${D.km2[cur]} km² burned`);
    if (dragging) render(); else glide(cur);
  }
  const go = i => { cur = Math.max(0, Math.min(T - 1, i)); if (zy && yOf(cur) !== zy) zoom(yOf(cur)); update(); paint(cur); };

  const setPos = v => { pos = Math.max(lo, Math.min(hi, v)); if (Math.round(pos) !== cur) go(Math.round(pos)); else render(); };
  // Drag the marker (or press anywhere on the bar): it sits under the cursor, right is later.
  track.addEventListener('pointerdown', e => {
    stop(); cancelAnimationFrame(anim); try { track.setPointerCapture(e.pointerId); } catch {}
    const onKnob = e.target.classList.contains('knob'), x0 = e.clientX; let slid = false;
    dragging = true; track.classList.add('dragging'); if (!onKnob) setPos(posAt(e.clientX));
    const mv = ev => { if (ev.pointerId !== e.pointerId || (!slid && Math.abs(ev.clientX - x0) < 3)) return; slid = true; setPos(posAt(ev.clientX)); };
    track.addEventListener('pointermove', mv);
    track.addEventListener('lostpointercapture', () => {
      track.removeEventListener('pointermove', mv); track.classList.remove('dragging'); dragging = false;
      if (onKnob && !slid) zoom(zy ? null : yOf(cur)); else glide(cur);  // a click on the marker zooms in or back out
    }, {once: true});
  });
  $('.back').onclick = () => zoom(null);
  ticks.addEventListener('click', e => {  // a year name: open that year's months; zoomed, a month name: that month
    if (e.target.dataset?.j) { stop(); return go(+e.target.dataset.j); }
    const y = e.target.dataset?.y; if (!y) return;
    stop(); const j = D.months.indexOf(`${y}-${String(mOf(cur)).padStart(2, '0')}`); go(j > -1 ? j : span(+y)[0]); zoom(+y);
  });
  $('.prev').onclick = () => { stop(); go(cur - 1); };
  $('.next').onclick = () => { stop(); go(cur + 1); };
  addEventListener('keydown', e => {
    if (el.classList.contains('off') || e.target.tagName === 'CANVAS') return;  // the map has focus: its arrow keys pan it
    if (e.key === 'ArrowRight') { stop(); go(cur + 1); }
    if (e.key === 'ArrowLeft') { stop(); go(cur - 1); }
    if (e.key === 'Escape' && zy) zoom(null);
  });
  let timer = null;
  function stop() { clearInterval(timer); timer = null; $('.play').innerHTML = I.play; $('.play').setAttribute('aria-label', 'Play'); }
  $('.play').onclick = () => { if (timer) return stop(); $('.play').innerHTML = I.pause; $('.play').setAttribute('aria-label', 'Pause');
    run(); };
  let speed = 1;
  function run() { clearInterval(timer); timer = setInterval(() => go(cur + 1 < T ? cur + 1 : 0), 650 / speed); }
  $('.speed').onclick = () => {  // 1× → 2× → 4× → 1×; a running play keeps going at the new speed
    speed = speed === 4 ? 1 : speed * 2; $('.speed').textContent = speed + '×'; $('.speed').setAttribute('aria-label', `Playback speed ${speed} times`);
    if (timer) run();
  };

  new ResizeObserver(() => render()).observe(track);  // redraw whenever the ruler's width changes
  cur = pos = T - 1;  // opens on the full period, matching the workflow's map
  update();
  // Paint once the map has built its layers; an earlier paint gets overwritten by the page's own setup.
  const ready = () => deckInstance.isInitialized && deckInstance.props.layers.some(isFire);
  // Starts shown, on the last month, which is the workflow's own map. Once the map and its legend are up, draw and
  // relabel; an earlier paint gets overwritten by the page's own setup.
  const legendUp = () => legendTitle();
  decode().then(function first() {
    if (!ready() || !legendUp()) return setTimeout(first, 200);
    setLegend(cur); if (!el.classList.contains('off')) setTimeout(() => paint(cur), 300);
  });
})();
