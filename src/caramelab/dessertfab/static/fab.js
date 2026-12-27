/* dessertfab renderer: draws any factory as a pixel-art dessert factory and replays its events.
 * Self-contained: the page embeds the factory as JSON in #factory-data; nothing is fetched. */
(() => {
  "use strict";
  const D = JSON.parse(document.getElementById("factory-data").textContent);
  const OPT = D.view || {};

  // ---------- themes ----------
  const BASE = {
    K: "#3b2a35", floorA: "#f3e6d8", floorB: "#ead8c6", room: "#efdfcf", wall: "#d9b8a3",
    car: "#d98c3f", carL: "#f0b56a", cream: "#fff4e0", str: "#e8798f", strL: "#f6b3c0",
    mint: "#7fc8a9", mintL: "#bde6d2", blu: "#6f7fc8", bluL: "#aeb8ea", cho: "#7a4a3a", choL: "#a8705a",
    st: "#9aa3ad", stL: "#cfd6dc", stD: "#6b737c", belt: "#5a5560", beltL: "#8a8590", lem: "#f2d36b",
    glow: "#ff9b4a", white: "#ffffff"
  };
  const THEMES = {
    pastel: { name: "Pastel", floor: "checker", pal: BASE, css: {} },
    night: { name: "Night shift", floor: "planks", pal: Object.assign({}, BASE, {
        K: "#0f0b14", floorA: "#2c2536", floorB: "#262030", room: "#352d40", wall: "#4b3d55", cream: "#f3e3c6", white: "#e9e3f2",
        st: "#5f6876", stL: "#8d97a5", stD: "#3c434e", belt: "#1b1820", beltL: "#4c4656",
        car: "#e0913f", carL: "#f5b968", str: "#e2668a", strL: "#f19bb6", mint: "#4fb58f", mintL: "#8fd6b9",
        blu: "#6d78d6", bluL: "#a2abef", cho: "#5e372c", choL: "#8a5a49", lem: "#f0cf55", glow: "#ffb057" }),
      css: { "--ink": "#efe6f5", "--ink-soft": "#b9aec4", "--paper": "#1b1622", "--card": "#262030", "--line": "#3c3347",
             "--accent": "#f5b968", "--accent-soft": "#3a2f45", "--plate": "#0f0b14", "--plate-sub": "#f5c98a",
             "--code-bg": "#0f0b14", "--pill": "#f3e3c6", "--pill-ink": "#0f0b14", "--off": "#5c5266" } },
    bold: { name: "High contrast", floor: "plain", pal: Object.assign({}, BASE, {
        K: "#000000", floorA: "#ffffff", floorB: "#f1f1f1", room: "#f4f4f4", wall: "#d8d8d8", cream: "#ffffff",
        car: "#e86a00", carL: "#ffa733", str: "#d6114a", strL: "#ff7a9c", mint: "#00995c", mintL: "#5fd6a3",
        blu: "#1d4fe0", bluL: "#7d9cff", cho: "#5a2e14", choL: "#8f5a36", lem: "#ffd000", st: "#7c8691", stL: "#c3cad1", stD: "#454c55",
        belt: "#222222", beltL: "#9a9a9a" }),
      css: { "--ink": "#000000", "--ink-soft": "#333333", "--paper": "#ffffff", "--card": "#ffffff", "--line": "#bbbbbb",
             "--accent": "#b34700", "--accent-soft": "#ffe3c7", "--plate": "#000000", "--plate-sub": "#ffd000", "--off": "#7a7a7a" } },
  };
  const CSSVARS = ["--ink", "--ink-soft", "--paper", "--card", "--line", "--accent", "--accent-soft", "--plate", "--plate-ink",
    "--plate-sub", "--off", "--code-bg", "--code-ink", "--pill", "--pill-ink"];

  // ---------- what each role is called in the factory ----------
  const DESSERT = {
    input: "Loading dock", split: "Cake cutter", impute: "Filling station", scale: "Rolling pin", encode: "Cookie mould",
    feature: "Mixer", select: "Sorting sieve", reduce: "Press", route: "Belt junction", pipeline: "Production line",
    layer: "Layering station", activation: "Spice shaker", regularize: "Crumb sifter",
    union: "Merging table", model: "Oven", combine: "Layer-cake stacker", calibrate: "Thermometer", search: "Test kitchen",
    loss: "Weighing scale", optimizer: "Tuning dial", metric: "Tasting counter", postprocess: "Icing station",
    output: "Packing", unknown: "Mystery crate", block: "Prep line", stage: "Kitchen floor"
  };
  const DOES = {
    input: "Data arriving in the run.", split: "Cuts the data into parts (train / test, folds).",
    impute: "Fills in missing values.", scale: "Rescales numbers to a common size.", encode: "Turns categories or text into numbers.",
    feature: "Makes or transforms features.", select: "Keeps the most useful features.", reduce: "Compresses many features into fewer.",
    route: "Sends different columns to different steps.", pipeline: "Runs its steps one after another.",
    layer: "A learned layer of a network: its weights change during training.",
    activation: "Bends values non-linearly between layers.", regularize: "Randomly drops values while training, to avoid overfitting.",
    union: "Runs steps side by side and joins their outputs.", model: "Learns from data and makes predictions.",
    combine: "Combines several models' predictions.", calibrate: "Adjusts predicted probabilities or values.",
    search: "Tries settings and keeps the best.", loss: "Measures error during training.", optimizer: "Updates model weights.",
    metric: "Scores predictions.", postprocess: "Tidies predictions after the model.", output: "Results leaving the run.",
    unknown: "Not recognised: label it with dessertfab.station(role=...).",
    block: "An algorithm block: an entry point and the helpers only it uses, helpers shared by several entry points, or a block you declared.",
    stage: "The blocks of one stage (training, inference...), as read from method names or declared."
  };
  const TRAIN = new Set(["fit", "partial_fit", "fit_transform", "fit_predict", "train", "step", "forward"]);

  // ---------- drawing primitives (logical pixels) ----------
  const cv = document.getElementById("c"), ctx = cv.getContext("2d"), stage = document.getElementById("stage");
  let P = BASE;
  const r = (x, y, w, h, c) => { ctx.fillStyle = c; ctx.fillRect(Math.round(x), Math.round(y), w, h); };
  const box = (x, y, w, h, body, light, dark) => {
    r(x, y, w, h, P.K); r(x + 1, y + 1, w - 2, h - 2, body); r(x + 1, y + 1, w - 2, 2, light); r(x + 1, y + h - 3, w - 2, 2, dark);
  };
  const sprite = (rows, x, y, map) => rows.forEach((row, j) => [...row].forEach((ch, i) => { if (map[ch]) r(x + i, y + j, 1, 1, map[ch]); }));
  const CRATE = ["KKKKKKKKKK", "KLLLLLLLLK", "KBKBBBBKBK", "KBBKBBKBBK", "KBBBKKBBBK", "KBBBKKBBBK", "KBBKBBKBBK", "KBKBBBBKBK", "KLLLLLLLLK", "KKKKKKKKKK"];
  const QMARK = [".KKKK.", "KK..KK", "....KK", "...KK.", "..KK..", "..KK..", "......", "..KK.."];

  // Every machine is drawn in a 44 x 34 cell; `hot` is true while it is working.
  const MACHINE = {
    input(x, y) { box(x, y + 8, 44, 26, P.wall, P.cream, P.choL); const m = { K: P.K, L: P.carL, B: P.car };
      sprite(CRATE, x + 4, y + 22, m); sprite(CRATE, x + 16, y + 22, m); sprite(CRATE, x + 10, y + 12, m);
      r(x + 30, y + 14, 10, 18, P.K); r(x + 31, y + 15, 8, 16, P.stD); for (let i = 0; i < 4; i++) r(x + 31, y + 17 + i * 4, 8, 1, P.st); },
    output(x, y) { box(x, y + 4, 44, 30, P.strL, P.white, P.str);
      for (let i = 0; i < 2; i++) { const bx = x + 6 + i * 17, by = y + 12; r(bx, by, 14, 14, P.K); r(bx + 1, by + 1, 12, 12, P.cream);
        r(bx + 6, by + 1, 2, 12, P.str); r(bx + 1, by + 6, 12, 2, P.str); } },
    split(x, y, hot) { box(x, y + 6, 44, 28, P.stL, P.white, P.st); r(x + 6, y + 18, 32, 10, P.K); r(x + 7, y + 19, 14, 8, P.carL);
      r(x + 23, y + 19, 14, 8, P.carL); r(x + 7, y + 19, 14, 2, P.cream); r(x + 23, y + 19, 14, 2, P.cream);
      const b = hot ? 2 : 0; r(x + 21, y + 4 + b, 2, 16, P.K); r(x + 19, y + 2 + b, 6, 4, P.cho); },
    impute(x, y, hot) { box(x, y + 10, 44, 24, P.mintL, P.white, P.mint); r(x + 14, y + 1, 16, 14, P.K); r(x + 15, y + 2, 14, 12, P.cream);
      r(x + 15, y + 8, 14, 6, P.str); r(x + 20, y + 15, 4, 3, P.K); if (hot) r(x + 21, y + 18, 2, 4, P.str);
      r(x + 6, y + 24, 32, 6, P.K); for (let i = 0; i < 4; i++) r(x + 7 + i * 8, y + 25, 6, 4, i === 2 ? P.str : P.carL); },
    scale(x, y, hot) { box(x, y + 12, 44, 22, P.choL, P.carL, P.cho); r(x + 6, y + 20, 32, 6, P.K); r(x + 7, y + 21, 30, 4, P.cream);
      const o = hot ? 4 : 0; r(x + 4 + o, y + 6, 30, 7, P.K); r(x + 5 + o, y + 7, 28, 5, P.carL); r(x + 5 + o, y + 7, 28, 1, P.cream);
      r(x + o, y + 8, 5, 3, P.cho); r(x + 33 + o, y + 8, 5, 3, P.cho); },
    encode(x, y) { box(x, y + 4, 44, 30, P.bluL, P.white, P.blu);
      for (let j = 0; j < 2; j++) for (let i = 0; i < 4; i++) { const bx = x + 5 + i * 9, by = y + 10 + j * 10;
        r(bx, by, 8, 8, P.K); r(bx + 1, by + 1, 6, 6, [P.carL, P.strL, P.mintL, P.lem][(i + j) % 4]); r(bx + 3, by + 3, 2, 2, P.K); } },
    feature(x, y, hot) { box(x, y + 16, 44, 18, P.stL, P.white, P.st); r(x + 8, y + 8, 28, 16, P.K); r(x + 9, y + 9, 26, 14, P.cream);
      r(x + 10, y + 14, 24, 8, P.carL); const a = hot ? 3 : 0; r(x + 20 + a, y, 2, 16, P.K); r(x + 17 + a, y + 13, 8, 2, P.stD); r(x + 16 + a, y, 10, 3, P.stD); },
    select(x, y, hot) { box(x, y + 16, 44, 18, P.stL, P.white, P.st); r(x + 4, y + 4, 36, 14, P.K); r(x + 5, y + 5, 34, 12, P.cream);
      for (let i = 0; i < 8; i++) r(x + 6 + i * 4, y + 6, 1, 10, P.st); for (let j = 0; j < 3; j++) r(x + 5, y + 8 + j * 3, 34, 1, P.st);
      r(x + 12, y + 20, 3, 3, P.car); r(x + 28, y + 24 + (hot ? 2 : 0), 3, 3, P.car); },
    reduce(x, y, hot) { box(x, y + 14, 44, 20, P.st, P.stL, P.stD); const d = hot ? 4 : 0; r(x + 8, y + d, 28, 10, P.K); r(x + 9, y + 1 + d, 26, 8, P.stD);
      r(x + 20, y, 4, 2 + d, P.K); r(x + 10, y + 22, 24, 5 - (hot ? 2 : 0), P.carL); },
    route(x, y) { box(x, y + 6, 44, 28, P.wall, P.cream, P.choL); r(x + 4, y + 18, 14, 4, P.belt); r(x + 18, y + 10, 4, 20, P.belt);
      r(x + 22, y + 10, 18, 4, P.belt); r(x + 22, y + 18, 18, 4, P.belt); r(x + 22, y + 26, 18, 4, P.belt); r(x + 15, y + 14, 10, 12, P.lem); r(x + 16, y + 15, 8, 10, P.car); },
    pipeline(x, y) { box(x, y + 10, 44, 24, P.wall, P.cream, P.choL); r(x + 2, y + 16, 40, 5, P.K); r(x + 2, y + 17, 40, 3, P.belt);
      for (let i = 0; i < 3; i++) { r(x + 5 + i * 13, y + 4, 10, 10, P.K); r(x + 6 + i * 13, y + 5, 8, 8, [P.carL, P.strL, P.mintL][i]); } },
    union(x, y) { box(x, y + 6, 44, 28, P.cream, P.white, P.carL); r(x + 4, y + 12, 16, 4, P.belt); r(x + 4, y + 24, 16, 4, P.belt);
      r(x + 18, y + 12, 4, 16, P.belt); r(x + 22, y + 18, 18, 4, P.belt); r(x + 8, y + 9, 5, 3, P.str); r(x + 8, y + 21, 5, 3, P.mint); r(x + 30, y + 15, 5, 3, P.car); },
    model(x, y, hot) { box(x, y, 44, 34, P.st, P.stL, P.stD); r(x + 6, y + 6, 32, 18, P.K); r(x + 7, y + 7, 30, 16, hot ? P.glow : P.cho);
      r(x + 9, y + 9, 26, 1, hot ? P.lem : P.choL); r(x + 12, y + 15, 20, 6, P.K); r(x + 13, y + 16, 18, 4, hot ? P.carL : P.car);
      r(x + 8, y + 27, 4, 4, P.K); r(x + 32, y + 27, 4, 4, P.K); r(x + 9, y + 28, 2, 2, P.str); r(x + 33, y + 28, 2, 2, P.mint); },
    combine(x, y, hot) { box(x, y + 26, 44, 8, P.stL, P.white, P.st); const b = hot ? 1 : 0;
      [[P.choL, 32], [P.strL, 26], [P.cream, 20]].forEach(([c, w], i) => { const yy = y + 19 - i * 7 - b; r(x + 22 - w / 2, yy, w, 7, P.K); r(x + 23 - w / 2, yy + 1, w - 2, 5, c); });
      r(x + 20, y + 1 - b, 4, 4, P.str); },
    calibrate(x, y, hot) { box(x, y + 6, 44, 28, P.cream, P.white, P.carL); r(x + 18, y + 2, 8, 26, P.K); r(x + 19, y + 3, 6, 22, P.white);
      r(x + 20, y + (hot ? 8 : 14), 4, hot ? 18 : 12, P.str); r(x + 16, y + 24, 12, 8, P.K); r(x + 17, y + 25, 10, 6, P.str);
      for (let i = 0; i < 4; i++) r(x + 27, y + 6 + i * 5, 4, 1, P.K); },
    search(x, y, hot) { box(x, y + 4, 44, 30, P.lem, P.cream, P.car); r(x + 5, y + 9, 16, 20, P.K); r(x + 6, y + 10, 14, 18, P.white);
      for (let i = 0; i < 4; i++) r(x + 8, y + 13 + i * 4, 10, 1, P.st); for (let i = 0; i < 3; i++) { r(x + 25 + i * 6, y + 12, 4, 4, i === 1 && hot ? P.glow : P.str); }
      r(x + 24, y + 20, 16, 8, P.K); r(x + 25, y + 21, 14, 6, P.carL); },
    loss(x, y) { box(x, y + 18, 44, 16, P.stL, P.white, P.st); r(x + 21, y + 6, 2, 14, P.K); r(x + 6, y + 6, 32, 2, P.K);
      r(x + 4, y + 8, 10, 6, P.K); r(x + 5, y + 9, 8, 4, P.carL); r(x + 30, y + 10, 10, 6, P.K); r(x + 31, y + 11, 8, 4, P.strL); },
    optimizer(x, y, hot) { box(x, y + 4, 44, 30, P.st, P.stL, P.stD); r(x + 12, y + 9, 20, 20, P.K); r(x + 13, y + 10, 18, 18, P.stL);
      const a = hot ? 1 : 0; r(x + 21, y + 11 + a, 2, 8, P.K); r(x + 21 + a * 4, y + 17, 6, 2, P.K); r(x + 34, y + 10, 5, 5, hot ? P.glow : P.mint); },
    metric(x, y, hot) { box(x, y + 14, 44, 20, P.cream, P.white, P.carL); r(x + 8, y + 10, 28, 6, P.K); r(x + 9, y + 11, 26, 4, P.white);
      r(x + 16, y + 6, 12, 5, P.K); r(x + 17, y + 7, 10, 3, P.strL); r(x + 32, y + 2, 3, 10, P.st);
      const s = hot ? P.glow : P.lem; r(x + 6, y + 22, 3, 3, s); r(x + 12, y + 22, 3, 3, s); r(x + 18, y + 22, 3, 3, s); },
    postprocess(x, y, hot) { box(x, y + 18, 44, 16, P.stL, P.white, P.st); r(x + 10, y + 12, 24, 8, P.K); r(x + 11, y + 13, 22, 6, P.carL);
      r(x + 11, y + 13, 22, 2, P.white); r(x + 24, y + 1, 10, 8, P.K); r(x + 25, y + 2, 8, 6, P.strL); r(x + 26, y + 9, 3, hot ? 4 : 2, P.str); },
    bench(x, y, hot) { box(x, y + 14, 44, 20, P.wall, P.cream, P.choL); r(x + 4, y + 10, 36, 5, P.K); r(x + 5, y + 11, 34, 3, P.carL);
      r(x + 8, y + 4, 8, 7, P.K); r(x + 9, y + 5, 6, 5, hot ? P.glow : P.strL); r(x + 26, y + 6, 10, 5, P.K); r(x + 27, y + 7, 8, 3, P.white);
      r(x + 8, y + 22, 28, 2, P.K); r(x + 8, y + 27, 18, 2, P.K); },
    unknown(x, y) { box(x, y + 4, 44, 30, P.carL, P.cream, P.car); sprite(QMARK, x + 19, y + 13, { K: P.K }); },
    layer(x, y, hot) { box(x, y + 4, 44, 30, P.stL, P.white, P.st); const c = [P.choL, P.strL, P.cream, P.carL];
      for (let i = 0; i < 4; i++) { const yy = y + 9 + i * 5; r(x + 6, yy, 32, 5, P.K); r(x + 7, yy + 1, 30, 3, c[(i + (hot ? 1 : 0)) % 4]); }
      for (let i = 0; i < 3; i++) r(x + 12 + i * 10, y + 29, 2, 3, P.K); },
    activation(x, y, hot) { box(x, y + 18, 44, 16, P.stL, P.white, P.st); const t = hot ? 2 : 0;
      r(x + 16 + t, y + 2, 12, 16, P.K); r(x + 17 + t, y + 3, 10, 14, P.white); r(x + 17 + t, y + 9, 10, 8, P.str); r(x + 18 + t, y, 8, 3, P.stD);
      if (hot) { r(x + 12, y + 22, 2, 2, P.str); r(x + 30, y + 24, 2, 2, P.str); } r(x + 8, y + 24, 28, 4, P.K); r(x + 9, y + 25, 26, 2, P.carL); },
    regularize(x, y, hot) { box(x, y + 18, 44, 16, P.stL, P.white, P.st); r(x + 8, y + 4, 28, 12, P.K); r(x + 9, y + 5, 26, 10, P.cream);
      for (let i = 0; i < 6; i++) r(x + 11 + i * 4, y + 7, 2, 6, P.st); r(x + 14, y + 20 + (hot ? 2 : 0), 3, 3, P.car); r(x + 27, y + 24, 3, 3, P.car); },
  };

  MACHINE.block = MACHINE.pipeline;          // a folded algorithm block: a small production line
  MACHINE.stage = MACHINE.bench;

  // ---------- the factory as a tree of rooms ----------
  const S = Object.fromEntries(D.stations.map(s => [s.id, s]));
  const rawParent = {}, rawKids = {}, loopOf = {};
  // The overview: rooms that are not components. One per stage (a lane) holding one per algorithm block, made from
  // meta.architecture; they only group the methods and helpers read from the source. In a comparison, removed parts
  // are drawn as faded outlines where they were.
  const VIRTUAL = new Set(), ARCH = (D.meta && D.meta.architecture) || null;
  const LANE_TXT = { training: "Training", transform: "Transform", inference: "Inference", evaluation: "Evaluation" };
  const mkV = (id, name, kind, role, extra) => { S[id] = { id, name, qualname: kind, kind, role, family: null, confidence: 1,
    recognized_by: "overview", params: {}, changed: [], defaults_unknown: [], calls: {}, minor: false, ran: null, raised: 0,
    unresolved: [], extra }; VIRTUAL.add(id); return S[id]; };
  const attach = (kid, room) => { if (kid in rawParent) return; rawParent[kid] = room; (rawKids[room] = rawKids[room] || []).push(kid); };
  if (!(D.meta && (D.meta.mode === "trace" || D.meta.mode === "hybrid")) && ARCH && (ARCH.blocks || []).length) {
    const lanes = {};
    ARCH.blocks.forEach(b => {
      const members = (b.members || []).filter(m => S[m] && !VIRTUAL.has(m)); if (!members.length) return;
      const owner = b.owner && S[b.owner] ? b.owner : null, stages = b.stages || [];
      const lane = stages.length ? stages.map(x => LANE_TXT[x] || x).join(" + ") : "No stage", lk = `${owner || ""}|${lane}`;
      if (!lanes[lk]) { lanes[lk] = `lane:${Object.keys(lanes).length}`; mkV(lanes[lk], lane, "stage", "stage", { stages });
        if (owner) attach(lanes[lk], owner); }
      const bid = `block:${b.id}`; mkV(bid, b.name, "block", "block", { block: b, stages });
      attach(bid, lanes[lk]); members.forEach(m => attach(m, bid));
    });
  }
  ((D.meta && D.meta.diff_removed) || []).forEach((r, i) => {
    const id = `removed:${i}`, pk = r.parent || (String(r.key).includes("#") ? String(r.key).split("#")[0] : null);
    const owner = D.stations.find(s => s.extra && pk && (s.extra.identity === pk || s.extra.key === pk));
    mkV(id, r.name || r.key, r.kind || "object", "unknown", { key: r.key, ghost: true });
    if (owner) attach(id, owner.id);
  });
  D.groups.forEach(g => { (rawKids[g.station] = rawKids[g.station] || []); if (g.loop) loopOf[g.station] = g.loop;
    g.members.forEach(m => { if (!(m in rawParent) && m !== g.station) { rawParent[m] = g.station; rawKids[g.station].push(m); } }); });
  const ROOT = "__root__";
  rawKids[ROOT] = D.stations.map(s => s.id).concat([...VIRTUAL]).filter(id => !(id in rawParent));
  // The drawn tree depends on the detail level: below 3, helpers fold into their caller and a code step that only
  // hands its work to one other step is drawn as that step (its name kept as a path on the label).
  let parentOf = {}, kids = {}, alias = {}, via = {}, DATA = new Set(), ekids = {}, copies = {};
  // Read from the source: detail 1 shows the model and its public methods, 2 adds public helper functions, 3 everything.
  const topHelper = s => READ && s.kind === "function" && !(s.id in rawParent);
  const shown = id => (copies[id] || [id]).some(c => !(S[c] && ((S[c].minor && detail < 3) || (topHelper(S[c]) && detail < 2))));
  const rawShown = id => (ekids[id] || []).filter(shown);
  // Below detail 3, copies fold together: objects of the same class with the same name and the same settings in the
  // same room (one per refit, one per series) are drawn once with a ×N badge, and their methods merge. Copies whose
  // settings differ stay apart. Each copy stays in the recorded data.
  // Functions fold by definition alone: inside folded copies they are the same code called once per copy.
  const copyKey = id => { const s = S[id]; if (!(REVIEW && detail < 3)) return null;
    if (s.kind === "object" || s.kind === "method") return `${s.kind}|${s.name}|${s.qualname}|${JSON.stringify(s.params || {})}`;
    return s.kind === "function" ? `function|${s.name}|${s.qualname}` : null; };
  function mergeCopies(id, list) {
    const first = new Map(), out = [], pool = {};
    list.forEach(k => { const key = copyKey(k);
      if (key && first.has(key)) { const t = first.get(key); alias[k] = t; copies[t].push(k); pool[t].push(...(rawKids[k] || [])); }
      else { if (key) first.set(key, k); out.push(k); copies[k] = [k]; pool[k] = [...(rawKids[k] || [])]; } });
    ekids[id] = out;
    out.forEach(k => mergeCopies(k, pool[k]));
  }
  const nCopies = id => (copies[id] || [id]).length;
  const raisedOf = id => (copies[id] || [id]).reduce((t, c) => t + (S[c].raised || 0), 0);
  const callsOf = id => { const out = {};
    (copies[id] || [id]).forEach(c => Object.entries(S[c].calls || {}).forEach(([m, v]) => {
      const o = out[m] = out[m] || { count: 0, seconds: 0 }; o.count += v.count; o.seconds += v.seconds; }));
    return out; };
  function buildTree() {
    parentOf = {}; kids = { [ROOT]: [] }; alias = {}; via = {}; ekids = {}; copies = {};
    mergeCopies(ROOT, rawKids[ROOT]);
    // A step of your code whose only visible part is one other step is drawn as that step (its name kept on the label
    // as a path). Decided from the structure alone, so the drawing is the same however long each call took.
    const pass = id => { if (!(REVIEW && detail < 3 && id in rawParent && codeStep(S[id]))) return false;
      return rawShown(id).length === 1 && !D.belts.some(b => b.found_by !== "return" && b.found_by !== "control" && (b.src === id || b.dst === id)); };
    const hide = (k, target) => { (copies[k] || [k]).forEach(c => { alias[c] = target; });
      (ekids[k] || []).forEach(x => hide(x, target)); };
    const place = (id, room, path) => {
      if (pass(id)) { const k = rawShown(id)[0]; (copies[id] || [id]).forEach(c => { alias[c] = k; });
        (ekids[id] || []).forEach(x => { if (x !== k) hide(x, k); }); place(k, room, path.concat(S[id].name)); return; }
      if (path.length) via[id] = path;
      if (room !== ROOT) parentOf[id] = room;
      (kids[room] = kids[room] || []).push(id);
      (ekids[id] || []).forEach(k => shown(k) ? place(k, id, []) : hide(k, id));
    };
    ekids[ROOT].forEach(id => { if (shown(id) || !READ) place(id, ROOT, []); });   // hidden helpers: listed in the panel
    DATA = new Set();                                     // stations data passes through (not only control links)
    D.belts.forEach(b => { if (isCtrl(b) || isCall(b) || isState(b) || b.found_by === "return") return;
      [real(b.src), real(b.dst)].forEach(x => { DATA.add(x); while (x in parentOf) { x = parentOf[x]; DATA.add(x); } }); });
  }
  const real = id => { while (id in alias) id = alias[id]; return id; };
  // links that carry no data: control (an optimizer updating weights) and order (must run first)
  const isCtrl = b => b.found_by === "control" || b.kind === "control" || b.kind === "depends";
  // a call read from the source: one method or function calls another (no data implied)
  const isCall = b => b.kind === "call";
  // state: a method stores an attribute another method of the same object reads (order unknown: never certain)
  const isState = b => b.kind === "state";
  const linkOf = b => isCall(b) ? "call" : isState(b) ? "state" : b.kind === "depends" ? "depends" : isCtrl(b) ? "control" : "data";
  function solid(ev) { return ev === "observed" || ev === "declared"; }   // said or seen every time: drawn solid
  const depth = id => { let d = 0; while (id in parentOf) { id = parentOf[id]; d++; } return d; };
  const K = id => kids[id] || [];
  const helpers = id => (ekids[id] || []).filter(k => !shown(k));
  const notRun = s => (copies[s.id] || [s.id]).every(c => S[c].ran === false);
  const isRoom = id => id !== ROOT && K(id).length > 0;
  const folded = new Set(), unfolded = new Set();
  const isFolded = id => isRoom(id) && (folded.has(id) || (!unfolded.has(id) && detail === 1 &&
    (depth(id) >= 2 || (S[id] && S[id].kind === "block"))));
  const vis = id => { let v = real(id), x = v; while (x in parentOf) { x = parentOf[x]; if (isFolded(x)) v = x; } return v; };
  const isAncestor = (a, b) => { while (b in parentOf) { b = parentOf[b]; if (b === a) return true; } return false; };
  const par = x => (x in parentOf ? parentOf[x] : ROOT);
  const childUnder = (room, id) => { let x = id; while (x !== undefined && x !== ROOT && par(x) !== room) x = parentOf[x]; return x === ROOT ? undefined : x; };
  const REVIEW = !!(D.meta && D.meta.review);
  const READ = !(D.meta && (D.meta.mode === "trace" || D.meta.mode === "hybrid"));   // drawn without running anything
  const codeStep = s => (REVIEW && s.confidence < 0.5 &&
    (s.kind === "function" || s.kind === "method" || (s.kind === "object" && s.role === "unknown"))) ||   // plain code
    (READ && (s.kind === "function" || s.kind === "method"));       // a method or helper read from the source
  const X = s => s.extra || {};                                     // blueprint fields (key, doc, code, stages...)
  const keyOf = s => X(s).key || s.id;
  const DIFF = (D.meta && D.meta.diff) || null;
  const diffOf = id => DIFF ? (copies[id] || [id]).map(c => DIFF[keyOf(S[c])]).find(Boolean) || null : null;
  const DIFFCOL = () => ({ added: P.mint, removed: P.str, moved: P.blu, type: P.car, role: P.car, implementation: P.car,
    constants: P.car, settings: P.blu, docs: P.lem, stage: P.cho, rewired: P.str, evidence: P.stL, unknown: P.stD });
  const diffCol = st => DIFFCOL()[st] || P.stD;
  const STAGE_TXT = { training: "training", inference: "inference", transform: "transform", evaluation: "evaluation", custom: "custom" };
  const stagesTxt = s => Array.isArray(X(s).stages) ? (X(s).stages.length ? X(s).stages.map(x => STAGE_TXT[x] || x).join(", ") : "not known") : "";
  const where = s => { const c = X(s).code; return c && c.path ? `${c.path}:${c.start}-${c.end}` : ""; };
  const tip = s => { const d = X(s).doc, w = where(s), st = stagesTxt(s);
    return [d && d.summary, w && "source " + w, st && "stage: " + st, X(s).opaque ? "source not available" : ""].filter(Boolean).join("\n"); };
  const unsure = s => s.confidence <= 0.5 && s.role !== "input" && s.role !== "output" && !codeStep(s);
  const shortCls = s => s.qualname.split(".").pop();
  const codeLine = s => VIRTUAL.has(s.id) || s.name === shortCls(s) || s.kind === "input" || s.kind === "function" ? s.name : `${s.name} · ${shortCls(s)}`;
  const kitchen = s => s.kind === "function" && isRoom(s.id) && s.confidence < 0.5;   // your own function holding steps
  const dessertName = s => s.kind === "stage" ? `${s.name} floor` : s.kind === "block" ? DESSERT.block : (s.dessert && s.dessert.name) || (codeStep(s) ? (s.kind === "object" ? "Workshop" : isRoom(s.id) ? "Prep room" : "Work bench")
    : kitchen(s) ? "Your kitchen" : DESSERT[s.role] || DESSERT.unknown);
  const tidy = v => v.replace(/<(?:[\w.]+\.)?(\w+) object at 0x[0-9a-fA-F]+>/g, "<$1>");
  const fmt = v => { const t = typeof v === "string" ? tidy(v) : JSON.stringify(v); return t.length > 44 ? t.slice(0, 42) + "…" : t; };
  const chip = s => (s.changed || []).map(k => `${k}=${fmt(s.params[k])}`).join(", ");
  const callsTxt = s => Object.entries(callsOf(s.id)).map(([m, c]) => `${m}×${c.count}`).join(" ");

  // ---------- layout ----------
  let theme = "pastel", labels = "both", detail = 2, sel = null, scale = 3, FOUND = new Set();
  const CW = 44, CH = 34, GX = 30, GY = 8, PAD = 12, HEAD = 12;
  const L = {};            // id -> {x, y, w, h} of the machine or the room
  let SIZE = [0, 0], ROUTES = [], ROOTZ = null;

  function labelLines() { return (labels === "both" ? 2 : 1) + (detail >= 2 ? 1 : 0) + (detail >= 3 ? 1 : 0); }
  function edgesAmong(room, members, ctrl) {
    const set = new Set(members), out = [];
    D.belts.forEach(b => { if (isCtrl(b) !== ctrl) return; const a = vis(b.src), c = vis(b.dst); if (a === c) return;
      const u = childUnder(room, a), v = childUnder(room, c);
      if (u !== undefined && v !== undefined && u !== v && set.has(u) && set.has(v)) out.push([u, v]); });
    return out;
  }
  function columns(room, members) {
    const E = edgesAmong(room, members, false), CE = edgesAmong(room, members, true);
    const touched = new Set(E.flat()), ctrlOnly = new Set(CE.map(([u]) => u).filter(u => !touched.has(u)));
    const dataMembers = members.filter(m => !ctrlOnly.has(m));
    const layer = Object.fromEntries(members.map(m => [m, 0]));
    for (let i = 0; i < members.length; i++) { let moved = false;
      E.forEach(([u, v]) => { if (layer[v] < layer[u] + 1 && layer[u] + 1 < members.length) { layer[v] = layer[u] + 1; moved = true; } });
      if (!moved) break; }
    const maxL = Math.max(0, ...dataMembers.map(m => layer[m]));
    members.forEach(m => { if (S[m].role === "output" && maxL > 0) layer[m] = Math.max(layer[m], maxL); });
    const rank = {};                                     // optimizers and schedulers stand next to what they control,
    for (let pass = 0; pass < 3; pass++)                 // the direct controller nearest
      CE.forEach(([u, v]) => { if (ctrlOnly.has(u)) { layer[u] = layer[v]; rank[u] = ctrlOnly.has(v) ? (rank[v] || 0) + 1 : 0; } });
    const cols = []; dataMembers.concat([...ctrlOnly]).forEach(m => (cols[layer[m]] = cols[layer[m]] || []).push(m));
    const pos = {}; cols.forEach(c => c && c.forEach((m, i) => pos[m] = i));
    return cols.filter(Boolean).map((c, ci) => (ci === 0 ? c : c.slice().sort((a, b) => bary(a, E, pos) - bary(b, E, pos)))
      .sort((a, b) => (ctrlOnly.has(a) ? 1 + (rank[a] || 0) : 0) - (ctrlOnly.has(b) ? 1 + (rank[b] || 0) : 0)));
  }
  const bary = (m, E, pos) => { const p = E.filter(([, v]) => v === m).map(([u]) => pos[u]); return p.length ? p.reduce((a, b) => a + b) / p.length : 1e3; };
  function measure(id, lab) {
    if (id !== ROOT && (!isRoom(id) || isFolded(id))) return L[id] = { w: Math.max(CW, plateWidth(S[id])), h: CH + lab, leaf: true };
    const cols = columns(id, K(id)); let w = 0, h = 0;
    const cs = cols.map(c => { let cw = 0, ch = 0; c.forEach(m => { const z = measure(m, lab); cw = Math.max(cw, z.w); ch += z.h + GY; }); return [cw, ch - GY]; });
    cs.forEach(([cw, ch]) => { w += cw + GX; h = Math.max(h, ch); });
    return L[id] = { w: Math.max(w - GX + 2 * PAD, 90), h: h + 2 * PAD + HEAD + 10, cols, cs, leaf: false };
  }
  function plateLines(s) {
    const out = []; if (labels !== "code") out.push(dessertName(s)); if (labels !== "dessert") out.push(codeLine(s));
    if (isRoom(s.id)) out.push(`+${K(s.id).length} inside`);
    if (detail >= 2 && chip(s)) out.push(chip(s).slice(0, 34)); if (detail >= 3 && callsTxt(s)) out.push(callsTxt(s).slice(0, 34));
    return out;
  }
  const plateWidth = s => Math.ceil((Math.max(...plateLines(s).map(t => t.length)) * fsPx() * 0.62 + 14) / scale) + 4;
  function place(id, x, y) {
    const z = L[id]; z.x = x; z.y = y; if (z.leaf) { z.mx = Math.round(x + (z.w - CW) / 2); return; }
    let cx = x + PAD; z.cols.forEach((c, i) => { const [cw, ch] = z.cs[i]; let cy = y + HEAD + PAD + (z.h - 10 - HEAD - 2 * PAD - ch) / 2;
      c.forEach(m => { const mz = L[m]; place(m, cx + (cw - mz.w) / 2, cy); cy += mz.h + GY; }); cx += cw + GX; });
  }
  function layoutAll() {
    const lab = Math.ceil((labelLines() * fsPx() * 1.25 + 8) / scale);
    Object.keys(L).forEach(k => delete L[k]);
    const z = measure(ROOT, lab); place(ROOT, 0, -HEAD); ROOTZ = L[ROOT]; delete L[ROOT];
    SIZE = [z.w, z.h - HEAD];
    ROUTES = routes();
  }
  const fsPx = () => Math.max(10, Math.round(scale * 3.6));
  // Belts run between siblings in a room; a room takes data in through a spine along its inside left wall and lets it
  // out through a spine along its inside right wall, so no belt crosses a wall at random.
  const ancestors = x => { const out = []; while (x in parentOf) { x = parentOf[x]; out.push(x); } out.push(ROOT); return out; };
  const mid = Z => Math.round(Z.leaf ? Z.y + CH / 2 : Z.y + HEAD + (Z.h - HEAD) / 2);
  const left = Z => Z.leaf ? Z.mx : Z.x, right = Z => Z.leaf ? Z.mx + CW : Z.x + Z.w;
  // Every drawn belt stands for recorded belts (their indexes are kept in .belts); belts of a different kind or a
  // different certainty are drawn separately.
  // A belt seen on some occasions and only inferred (or possible) on others is 'mixed': drawn striped, not solid.
  const evidence = b => { const ev = b.evidence || "observed", n = Object.keys(b.evidence_counts || {}).filter(k => b.evidence_counts[k] > 0);
    return solid(ev) && n.some(k => !solid(k)) ? "mixed" : ev; };
  function routes() {
    const seen = new Map();
    const inner = new Map();
    D.belts.forEach((b, i) => { const a = vis(b.src), c = vis(b.dst);
      if (a === c || !L[a] || !L[c]) return;
      if (isAncestor(a, c) || isAncestor(c, a)) {       // to or from a helper folded into a room around the other end
        if (b.found_by === "return" || isCtrl(b) || isCall(b) || isState(b)) return;
        const dir = isAncestor(a, c) ? "in" : "out", ev = evidence(b), k = `${a}>${c}>${dir}>${ev}`, cur = inner.get(k);
        const who = dir === "in" ? S[b.src].name : S[b.dst].name;
        if (cur) { cur.count += b.count; cur.belts.push(i); if (cur.names.indexOf(who) < 0) cur.names.push(who); return; }
        inner.set(k, { a, c, dir, ev, belts: [i], count: b.count, names: [who], label: b.label, ctrl: false, inner: true });
        return; }
      const link = linkOf(b), ctrl = link !== "data", ev = link === "control" || link === "depends" ? "observed" : evidence(b);
      const k = `${a}>${c}>${link}>${ev}`, cur = seen.get(k);
      if (cur) { cur.count += b.count; cur.belts.push(i); if (cur.labels.indexOf(b.label) < 0) cur.labels.push(b.label);
        cur.label = cur.labels.length > 1 ? `${cur.labels.length} kinds of data` : cur.label; return; }
      const up = new Set(ancestors(a)), lca = ancestors(c).find(x => up.has(x));
      seen.set(k, { a, c, lca, label: isCall(b) ? "" : b.label, labels: [b.label], count: b.count, ctrl, link, ev, belts: [i], A: childUnder(lca, a), C: childUnder(lca, c) }); });
    const all = [...seen.values()], gaps = {};
    all.forEach(R => { const g = Math.round(L[R.A].x + L[R.A].w) + ":" + Math.round(L[R.C].x); (gaps[g] = gaps[g] || []).push(R); });
    Object.values(gaps).forEach(list => {             // one vertical run per source in each gap: belts branch, not bundle
      const srcs = [...new Set(list.map(R => R.A))].sort((p, q) => mid(L[p]) - mid(L[q]));
      list.forEach(R => R.pts = path(R, (srcs.indexOf(R.A) + 1) / (srcs.length + 1))); });
    const stubs = [...inner.values()];
    stubs.forEach(R => { R.label = `${R.dir === "in" ? "from" : "to"} ${R.names.join(", ")} (folded) · ${R.label}`; R.pts = stubPath(R); });
    return all.concat(stubs);                         // nothing is drawn from position alone
  }
  // A belt from a helper folded into a room to a step inside that room starts at the room's inside left wall; a belt to
  // a helper folded into an enclosing room ends at that room's inside right wall.
  function stubPath(R) {
    const pts = [], push = (x, y) => { const l = pts[pts.length - 1]; if (!l || l[0] !== x || l[1] !== y) pts.push([x, y]); };
    if (R.dir === "in") {
      let room = R.a; const Z0 = L[room]; push(Z0.x + PAD / 2, Z0.y + HEAD + 3);
      while (room !== R.c) { const kid = childUnder(room, R.c), Z = L[room], K = L[kid], sx = Z.x + PAD / 2;
        push(sx, pts[pts.length - 1][1]); push(sx, mid(K)); push(left(K), mid(K)); room = kid; }
    } else {
      let x = R.a; push(right(L[x]), mid(L[x]));
      while (x !== R.c) { const room = parentOf[x], Z = L[room], sx = Z.x + Z.w - PAD / 2; push(sx, pts[pts.length - 1][1]);
        if (room === R.c) push(sx, Z.y + HEAD + 3); else { push(sx, mid(Z)); push(Z.x + Z.w, mid(Z)); } x = room; }
    }
    return pts;
  }
  function path(R, frac) {
    if (R.ctrl) { const A = L[R.A], C = L[R.C];             // same column: a short vertical pipe
      if (Math.abs((A.x + A.w / 2) - (C.x + C.w / 2)) < 2) { const x = Math.round(A.leaf ? A.mx + CW / 2 : A.x + A.w / 2);
        return A.y > C.y ? [[x, A.y], [x, C.y + (C.leaf ? CH : C.h)]] : [[x, A.y + (A.leaf ? CH : A.h)], [x, C.y]]; } }
    const pts = [], push = (x, y) => { const l = pts[pts.length - 1]; if (!l || l[0] !== x || l[1] !== y) pts.push([x, y]); };
    let x = R.a, z = L[x]; push(right(z), mid(z));
    const laneOf = (Z, out) => Z.y + Z.h - (out ? 9 : 4) - Math.round(frac * 3);
    while (x !== R.A) { const room = parentOf[x], Z = L[room], sx = Z.x + Z.w - PAD / 2, [lx, y] = pts[pts.length - 1];
      if (!Z.cols[Z.cols.length - 1].includes(childUnder(room, R.a))) { const ln = laneOf(Z, true); push(lx + 3, y); push(lx + 3, ln); push(sx, ln); }
      else push(sx, y);
      push(sx, mid(Z)); push(Z.x + Z.w, mid(Z)); x = room; }
    const [px, py] = pts[pts.length - 1], C = L[R.C], qx = left(C), qy = mid(C);
    const room = R.lca === ROOT ? ROOTZ : L[R.lca], col = x => room.cols.findIndex(c => c.includes(x));
    if (col(R.C) - col(R.A) > 1) {                       // skips columns: along the lane at the bottom of the room
      const lane = room.y + room.h - 4 - Math.round(frac * 3), o = Math.round(frac * 4);
      push(px + 3 + o, py); push(px + 3 + o, lane); push(qx - 3 - o, lane); push(qx - 3 - o, qy); push(qx, qy);
    } else if (qx - px >= 8) { const mx = Math.round(px + 3 + (qx - px - 6) * frac); push(mx, py); push(mx, qy); push(qx, qy); }
    else { const low = Math.max(L[R.A].y + L[R.A].h, C.y + C.h) + 4 + Math.round(frac * 6);
      push(px + 4, py); push(px + 4, low); push(qx - 4, low); push(qx - 4, qy); push(qx, qy); }
    let inner = R.C;
    while (inner !== R.c) { const kid = childUnder(inner, R.c), Z = L[inner], K = L[kid], sx = Z.x + PAD / 2;
      if (!Z.cols[0].includes(kid)) { const ln = laneOf(Z, false), ex = left(K) - 3; push(sx, pts[pts.length - 1][1]); push(sx, ln); push(ex, ln); push(ex, mid(K)); }
      else { push(sx, pts[pts.length - 1][1]); push(sx, mid(K)); }
      push(left(K), mid(K)); inner = kid; }
    return pts;
  }
  const routeLen = rt => rt.slice(1).reduce((a, p, i) => a + Math.abs(p[0] - rt[i][0]) + Math.abs(p[1] - rt[i][1]), 0);
  function along(rt, d) {
    for (let i = 0; i < rt.length - 1; i++) { const [x1, y1] = rt[i], [x2, y2] = rt[i + 1], seg = Math.abs(x2 - x1) + Math.abs(y2 - y1);
      if (d <= seg) { const f = seg ? d / seg : 0; return [x1 + (x2 - x1) * f, y1 + (y2 - y1) * f]; } d -= seg; }
    return rt[rt.length - 1];
  }

  // ---------- drawing ----------
  function floor() {
    const f = THEMES[theme].floor, [W, H] = SIZE;
    r(0, 0, W, H, P.floorA);
    if (f === "checker") { for (let y = 0; y < H; y += 8) for (let x = 0; x < W; x += 8) if (((x + y) / 8) % 2) r(x, y, 8, 8, P.floorB); }
    else if (f === "planks") { for (let y = 0; y < H; y += 6) { r(0, y + 5, W, 1, P.floorB); for (let x = (y / 6 % 2) * 20; x < W; x += 40) r(x, y, 1, 5, P.floorB); } }
  }
  function room(id) {
    const z = L[id]; r(z.x, z.y, z.w, z.h, P.K); r(z.x + 1, z.y + 1, z.w - 2, z.h - 2, P.room);
    r(z.x + 1, z.y + 1, z.w - 2, HEAD - 2, P.wall); r(z.x + 1, z.y + HEAD - 1, z.w - 2, 1, P.K);
  }
  function seg(x1, y1, x2, y2, t, ev) {           // ev: how sure the belt is (solid, mixed: striped, else grey)
    const hz = Math.abs(y1 - y2) < 0.5, len = hz ? Math.abs(x2 - x1) : Math.abs(y2 - y1); if (len < 1) return;
    const x = Math.min(x1, x2) - (hz ? 0 : 2), y = Math.min(y1, y2) - (hz ? 2 : 0), w = hz ? len + 1 : 5, h = hz ? 5 : len + 1;
    const dim = !solid(ev) && ev !== "mixed";
    if (ev === "potential") {                     // only some paths pass it: a dashed grey belt
      for (let k = 0; k < len; k += 9) { const n = Math.min(5, len - k);
        if (hz) { r(x + k, y, n, h, P.K); r(x + k, y + 1, n, h - 2, P.stL); } else { r(x, y + k, w, n, P.K); r(x + 1, y + k, w - 2, n, P.stL); } }
      return; }
    r(x, y, w, h, P.K); r(x + (hz ? 0 : 1), y + (hz ? 1 : 0), w - (hz ? 0 : 2), h - (hz ? 2 : 0), dim ? P.stL : P.belt);
    if (dim) return;
    if (ev === "mixed") { ctx.fillStyle = P.stL;     // grey bands across the belt: not seen every time
      for (let k = 0; k < len - 3; k += 8) { if (hz) ctx.fillRect(Math.round(x + k), Math.round(y + 1), 4, 3); else ctx.fillRect(Math.round(x + 1), Math.round(y + k), 3, 4); } }
    ctx.fillStyle = P.beltL;
    for (let k = (t % 6); k < len - 1; k += 6) { if (hz) ctx.fillRect(Math.round(x + k), Math.round(y + 2), 2, 1); else ctx.fillRect(Math.round(x + 2), Math.round(y + k), 1, 2); }
  }
  // Links that carry no data, each with its own look: control (mint pipe, lights up while it acts), must run first
  // (dotted mint), a call read from the source (blue; dashed when only some paths make the call).
  function pipe(x1, y1, x2, y2, on, link, ev) {
    const hz = Math.abs(y1 - y2) < 0.5, x = Math.min(x1, x2) - (hz ? 0 : 1), y = Math.min(y1, y2) - (hz ? 1 : 0);
    const w = hz ? Math.abs(x2 - x1) + 1 : 3, h = hz ? 3 : Math.abs(y2 - y1) + 1, len = hz ? w : h;
    const col = on ? P.glow : link === "call" ? P.blu : link === "state" ? P.cho : P.mint;
    const gap = link === "depends" ? [2, 2] : link === "state" ? [2, 3] : link === "call" && ev === "potential" ? [4, 3] : null;
    if (!gap) { r(x, y, w, h, P.K); r(x + (hz ? 0 : 1), y + (hz ? 1 : 0), hz ? w : 1, hz ? 1 : h, col); return; }
    for (let k = 0; k < len; k += gap[0] + gap[1]) { const n = Math.min(gap[0], len - k);
      if (hz) { r(x + k, y, n, 3, P.K); r(x + k, y + 1, n, 1, col); } else { r(x, y + k, 3, n, P.K); r(x + 1, y + k, 1, n, col); } }
  }
  function token(x, y, train) {
    x = Math.round(x) - 3; y = Math.round(y) - 3; r(x, y, 7, 6, P.K);
    if (train) { r(x + 1, y + 1, 5, 4, P.cream); r(x + 2, y + 2, 1, 1, P.carL); r(x + 4, y + 3, 1, 1, P.carL); }
    else { r(x + 1, y + 1, 5, 2, P.str); r(x + 1, y + 3, 5, 2, P.carL); }
  }

  // ---------- events ----------
  const EV = D.events || [], N = EV.length, hasEvents = N > 0, TRACE = !!(D.meta && D.meta.mode === "trace");
  const COV = (D.meta && D.meta.coverage) || {}, DROPPED = Number(COV.events_dropped || (D.meta.sampling || {}).dropped_events || 0);
  let idx = 0, playing = hasEvents && !matchMedia("(prefers-reduced-motion: reduce)").matches, speed = 1, last = 0, acc = 0, tick = 0;
  const rate = Math.max(6, N / 40);            // events per second at 1x: a run replays in about 40 seconds or less
  let tokens = [], glow = {}, now = "";
  function step(e, clock) {
    if (e.type === "flow" && e.info && e.info.src) { const a = vis(e.info.src), c = vis(e.station);
      const train = e.info.mode ? e.info.mode === "train" : TRAIN.has(e.method);
      const rt = ROUTES.find(x => x.a === a && x.c === c); if (rt) tokens.push({ rt: rt.pts, t0: clock, train }); }
    if (e.type === "enter") { glow[vis(e.station)] = clock + 0.45; now = `${e.method} · ${S[e.station].name}`; }
    if (e.type === "backward") { glow[vis(e.station)] = clock + 0.6; now = `backward · ${S[e.station].name} (learning from the error)`; }
  }
  function frame() {
    const clock = performance.now() / 1000, dt = Math.min(0.1, clock - (last || clock)); last = clock; tick++;
    if (playing && hasEvents) { acc += dt * rate * speed; while (acc >= 1 && idx < N) { step(EV[idx++], clock); acc -= 1; }
      if (idx >= N) { playing = false; syncPlay(); } scrub.value = String(Math.round(1000 * idx / Math.max(1, N))); }
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    floor();
    Object.keys(L).filter(id => !L[id].leaf).sort((a, b) => depth(a) - depth(b)).forEach(room);
    const moving = playing || (!hasEvents && !TRACE);
    const fo = sel && S[sel] ? vis(sel) : null;          // focus: links of the selected part stay bright
    const near = x => fo && (x === fo || isAncestor(fo, x) || isAncestor(x, fo));
    ROUTES.forEach(R => { ctx.globalAlpha = fo && !near(R.a) && !near(R.c) ? 0.22 : 1;
      for (let i = 0; i < R.pts.length - 1; i++) R.ctrl ? pipe(...R.pts[i], ...R.pts[i + 1], (glow[R.a] || 0) > clock, R.link, R.ev)
      : seg(...R.pts[i], ...R.pts[i + 1], moving ? Math.floor(tick / 3) : 0, R.ev); });
    ctx.globalAlpha = 1;
    Object.keys(L).filter(id => L[id].leaf).forEach(id => { const z = L[id], s = S[id], hot = (glow[id] || 0) > clock;
      if (isRoom(id)) { r(z.mx + 3, z.y - 3, CW, CH, P.K); r(z.mx + 4, z.y - 2, CW - 2, CH - 2, P.wall); }
      if (notRun(s) || X(s).ghost) ctx.globalAlpha = 0.35;   // built, never used, or removed: shown faded
      ((s.dessert && Object.hasOwn(MACHINE, s.dessert.sprite || "") && MACHINE[s.dessert.sprite]) ||   // a chosen picture
        (codeStep(s) ? MACHINE.bench : MACHINE[s.role] || MACHINE.unknown))(z.mx, z.y, hot);
      ctx.globalAlpha = 1;
      if (hot) { ctx.strokeStyle = P.glow; ctx.lineWidth = 1; ctx.strokeRect(z.mx - 1.5, z.y - 1.5, CW + 3, CH + 3); }
      const st = diffOf(id);
      if (st) { ctx.strokeStyle = diffCol(st); ctx.lineWidth = 2; ctx.strokeRect(z.mx - 3, z.y - 3, CW + 6, CH + 6); }
      if (FOUND.has(id)) { ctx.strokeStyle = P.glow; ctx.lineWidth = 1; ctx.strokeRect(z.mx - 5.5, z.y - 5.5, CW + 11, CH + 11); } });
    Object.keys(L).filter(id => !L[id].leaf && diffOf(id)).forEach(id => { const z = L[id];
      ctx.strokeStyle = diffCol(diffOf(id)); ctx.lineWidth = 2; ctx.strokeRect(z.x - 1, z.y - 1, z.w + 2, z.h + 2); });
    if (!hasEvents && !TRACE && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
      ROUTES.filter(R => !R.ctrl && (solid(R.ev) || R.ev === "mixed")).forEach((R, i) => { const len = routeLen(R.pts); const p = along(R.pts, ((tick * 0.35) + i * 17) % len); token(p[0], p[1], false); });
    }
    tokens = tokens.filter(k => { const len = routeLen(k.rt), d = (clock - k.t0) * 70 * Math.min(speed, 3); if (d > len) return false;
      const p = along(k.rt, d); token(p[0], p[1], k.train); return true; });
    clockEl.textContent = hasEvents ? `${idx} / ${N} events${DROPPED ? " kept (partial)" : ""}${now ? " · " + now : ""}`
      : TRACE ? "recorded run: no events kept" : D.meta && D.meta.mode === "declared" ? "described by hand (not run)" : "blueprint (not run)";
    requestAnimationFrame(frame);
  }

  // ---------- page ----------
  const esc = x => String(x == null ? "" : x).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
  const playBtn = document.getElementById("play"), scrub = document.getElementById("scrub"), clockEl = document.getElementById("clock");
  const syncPlay = () => { playBtn.textContent = playing ? "Pause" : (idx >= N && hasEvents ? "Replay" : "Play"); playBtn.disabled = !hasEvents; };

  function fit() {
    const avail = Math.max(320, document.documentElement.clientWidth - (document.documentElement.clientWidth > 1100 ? 520 : 60));
    for (scale = 3; scale >= 2; scale--) { layoutAll(); if (SIZE[0] * scale <= avail || scale === 2) break; }   // wider: scroll
  }
  function layout() {
    buildTree();
    fit();
    const [W, H] = SIZE; cv.width = W * scale; cv.height = H * scale; cv.style.width = W * scale + "px"; cv.style.height = H * scale + "px";
    stage.querySelectorAll(".hit,.plate,.pill,.room").forEach(e => e.remove());
    stage.style.setProperty("--fs", fsPx() + "px"); stage.className = "labels-" + labels;
    Object.entries(L).forEach(([id, z]) => {
      const s = S[id], b = document.createElement("button");
      b.className = "hit" + (id === sel ? " sel" : ""); b.type = "button";
      b.setAttribute("aria-label", `${dessertName(s)}: ${codeLine(s)} (${s.role})${diffOf(id) ? " · changed: " + diffOf(id) : ""}`);
      if (tip(s)) b.title = tip(s);
      const hh = z.leaf ? CH : HEAD, bx = z.leaf ? z.mx : z.x, bw = z.leaf ? CW : z.w;
      Object.assign(b.style, { left: (bx - 2) * scale + "px", top: (z.y - 2) * scale + "px", width: (bw + 4) * scale + "px", height: (hh + 4) * scale + "px" });
      b.onclick = () => { sel = id; render(); }; stage.append(b);
      if (z.leaf) {
        const pl = document.createElement("div"), u = unsure(s);
        pl.className = "plate" + (u ? " unsure" : "") + (notRun(s) ? " notrun" : ""); pl.style.left = (z.mx + CW / 2) * scale + "px"; pl.style.top = (z.y + CH + 2) * scale + "px";
        let h = labels !== "code" ? esc(dessertName(s).toUpperCase()) : "";
        if (labels !== "dessert") h += `<span class="code">${via[id] ? esc(via[id].join(" › ")) + " › " : ""}${esc(codeLine(s))}</span>`;
        if (u) h = h.replace(/^/, "") + `<span class="q" title="low confidence">?</span>`;
        if (nCopies(id) > 1) h += `<span class="loop">×${nCopies(id)} copies</span>`;
        if (isRoom(id)) h += `<span class="chip">+${K(id).length} inside</span>`;
        if (notRun(s)) h += `<span class="chip">built, no method called</span>`;
        if (diffOf(id)) h += `<span class="chip diff">${esc(diffOf(id))}</span>`;
        if (raisedOf(id)) h += `<span class="chip warn">raised an error ×${raisedOf(id)}</span>`;
        if (detail >= 2 && chip(s)) h += `<span class="chip">${esc(chip(s).slice(0, 34))}</span>`;
        if (detail >= 3 && callsTxt(s)) h += `<span class="chip">${esc(callsTxt(s).slice(0, 34))}</span>`;
        pl.innerHTML = h; stage.append(pl);
      } else {
        const rl = document.createElement("div"); rl.className = "room";
        rl.style.left = (z.x + 3) * scale + "px"; rl.style.top = (z.y + 1.5) * scale + "px"; rl.style.maxWidth = Math.max(20, z.w - 6) * scale + "px";
        let h = labels !== "code" ? esc(dessertName(s).toUpperCase()) : "";
        if (labels !== "dessert") h += `<span class="code">${via[id] ? esc(via[id].join(" › ")) + " › " : ""}${esc(codeLine(s))}</span>`;
        if (loopOf[id]) h += `<span class="loop">×${esc(loopOf[id].count)} ${esc(loopOf[id].kind.replace("_", " "))}</span>`;
        if (nCopies(id) > 1) h += `<span class="loop">×${nCopies(id)} copies</span>`;
        if (diffOf(id)) h += `<span class="loop diff">${esc(diffOf(id))}</span>`;
        rl.innerHTML = h; stage.append(rl);
      }
    });
    if (detail >= 3) ROUTES.forEach(R => { if (!R.label) return; let best = 0, at = [0, 0];
      for (let i = 0; i < R.pts.length - 1; i++) { const [x1, y1] = R.pts[i], [x2, y2] = R.pts[i + 1];
        if (y1 === y2 && Math.abs(x2 - x1) > best) { best = Math.abs(x2 - x1); at = [(x1 + x2) / 2, y1]; } }
      const d = document.createElement("div");
      d.className = "pill"; d.style.left = at[0] * scale + "px"; d.style.top = (at[1] - 6) * scale + "px";
      d.textContent = R.label.replace(/^(ndarray|Tensor) /, "").replace(/^torch\./, "") + (R.count > 1 ? ` ×${R.count}` : ""); stage.append(d); });
  }
  // What the source says about one component: docstring, where it is, stage, fingerprint, what it uses, what changed.
  function blockPanel(s) {
    const b = X(s).block || {}, how = { entry: `the entry point ${esc((b.entries || [])[0] || "")} and the helpers only it calls`,
      shared: `helpers called from several entry points (${esc((b.entries || []).join(", "))})`,
      unreached: "methods and helpers no public method calls (they may be called from outside, or not at all)",
      declared: "a block declared in the code or in labels" }[b.by] || "";
    let h = `<p class="role">algorithm block · ${how}</p>`;
    if (b.doc) h += `<p>${esc(b.doc)}</p>`;
    const rows = [["stage", (b.stages || []).join(", ") || "not known"], ["entry points", (b.entries || []).join(", ") || "none"]];
    h += `<table>${rows.map(([k, v]) => `<tr><td class="k">${esc(k)}</td><td class="v">${esc(v)}</td></tr>`).join("")}</table>`;
    h += `<h3>Inside (${(b.members || []).length})</h3><table>${(b.members || []).filter(m => S[m]).map(m => { const t = S[m], d = X(t).doc;
      return `<tr><td class="k">${esc(t.name)}</td><td>${esc(d ? d.summary : "no docstring")}</td><td class="dflt">${esc(where(t) || (X(t).opaque ? "no source" : ""))}</td></tr>`; }).join("")}</table>`;
    if (isRoom(s.id)) h += `<p><button class="btn" id="fold" type="button">${isFolded(s.id) ? "Open this block" : "Fold this block"}</button></p>`;
    return h;
  }
  function codePanel(s) {
    const x = X(s); let h = "";
    if (x.ghost) return `<p class="note"><b>Removed</b> since the earlier blueprint (drawn as a faded outline where it was).</p>`;
    if (DIFF && diffOf(s.id)) h += `<p class="note"><b>Changed: ${esc(diffOf(s.id))}</b>${ROWS.filter(r => r.key === keyOf(s)).map(r => ` · ${esc(r.change)}: ${esc(r.detail)}`).join("")}</p>`;
    if (x.doc) h += `<h3>Docstring${x.doc.inherited ? " (inherited)" : ""}</h3><p>${esc(x.doc.summary)}</p>`;
    else if (x.doc === null && (s.kind === "method" || s.kind === "function" || x.code)) h += `<p class="note">No docstring.</p>`;
    const rows = [];
    if (where(s)) rows.push(["source", where(s)]);
    if (x.opaque) rows.push(["source", "not available (made without a source file): nothing inside it is drawn"]);
    if (stagesTxt(s)) rows.push(["stage", stagesTxt(s)]);
    if (x.fitted === true || x.fitted === false || x.fitted === "partial") rows.push(["fitted", x.fitted === "partial" ? "partly (some steps not fitted)" : x.fitted ? "yes" : "no"]);
    if (x.inventory && x.inventory !== "library" && x.inventory !== "complete") rows.push(["read", { limited: "partly: some parts or methods left out", "not read": "source not read (source=False)", opaque: "not readable without running its code, or no source", adapter: "described by an authoritative adapter" }[x.inventory] || x.inventory]);
    if (x.identity) rows.push(["identity", x.identity]);
    if (x.code && x.code.defined_in) rows.push(["defined in", x.code.defined_in]);
    if (x.code && x.code.decorated) rows.push(["decorated", "yes (the wrapped function is shown)"]);
    if (x.code && x.code.constants) rows.push(["constants", Object.entries(x.code.constants).map(([k, v]) => `${k} = ${JSON.stringify(v)}`).join(", ")]);
    if (x.code && x.code.external) rows.push(["module objects", x.code.external.join(", ") + " (not compared)"]);
    if (x.state && (x.state.writes.length || x.state.reads.length)) rows.push(["state", [x.state.writes.length ? "stores " + x.state.writes.join(", ") : "", x.state.reads.length ? "reads " + x.state.reads.join(", ") : ""].filter(Boolean).join("; ")]);
    if (x.code && x.code.fingerprint) rows.push(["code fingerprint", x.code.fingerprint.slice(0, 12)]);
    if ((x.library_calls || []).length) rows.push(["uses", x.library_calls.join(", ")]);
    if (x.key) rows.push(["key", x.key]);
    if (rows.length) h += `<h3>In the source</h3><table>${rows.map(([k, v]) => `<tr><td class="k">${esc(k)}</td><td class="v">${esc(v)}</td></tr>`).join("")}</table>`;
    if (x.doc && x.doc.text && x.doc.text !== x.doc.summary) h += `<details><summary>Full docstring</summary><pre class="doc">${esc(x.doc.text)}</pre></details>`;
    return h;
  }
  const ROWS = (D.meta && D.meta.diff_rows) || [];
  function changesTable() {
    const lim = (D.meta && D.meta.diff_limits) || [];
    return `<h3>Changes from the earlier blueprint</h3><table class="changes">${ROWS.map(r => `<tr class="diff-${esc(r.change)}"><td class="k">${esc(r.change)}</td><td>${esc(r.key)}</td><td class="dflt">${esc(r.detail)}</td></tr>`).join("")}</table>` +
      (lim.length ? `<h3>What this comparison cannot tell</h3><ul class="limits">${lim.map(t => `<li>${esc(t)}</li>`).join("")}</ul>` : "");
  }
  function render() {
    layout();
    const placed = Object.values(kids).flat().filter(id => vis(id) === id).length;
    document.getElementById("shown").textContent = `${placed} shown at detail ${detail} · `;
    const s = S[sel]; let h;
    if (!s) { h = `<h2>Pick a machine</h2><p>Click any machine or room to see what it is in your code, how it is set up and ${READ ? "where it is in the source" : "what it did"}.</p>`;
      if (ROWS.length) h += changesTable(); }
    else if (VIRTUAL.has(s.id) && !X(s).ghost) {
      h = `<h2>${esc(dessertName(s))}</h2><div class="codename">${esc(s.name)}</div>`;
      if (s.kind === "block") h += blockPanel(s);
      else h += `<p class="role">stage · ${esc(DOES.stage)}</p><table>${K(s.id).map(b => `<tr><td class="k">${esc(S[b].name)}</td><td class="dflt">${esc(((X(S[b]).block || {}).members || []).length)} parts</td></tr>`).join("")}</table>`;
      if (ROWS.length) h += changesTable();
    }
    else {
      h = `<h2>${esc(dessertName(s))}</h2><div class="codename">${esc(s.qualname)}</div>`;
      if (codeStep(s) && READ) h += `<p class="role">${s.kind === "method" ? "method" : "function"} of your code · read from the source, not run</p>`;
      else if (codeStep(s)) h += `<p class="role">${s.kind === "method" ? "method" : s.kind === "object" ? "object" : "function"} of your code · ${notRun(s) ? "built, never used in this recording" : "it ran in this recording"}</p><p>${isRoom(sel) ? "The steps inside are the calls it made, in order." : "A step of the code; its calls and timing are below."}</p>`;
      else h += `<p class="role">${kitchen(s) ? (s.role === "unknown" ? "your function" : "your function · role guessed from its name: " + esc(s.role)) : esc(s.role) + (s.family ? " / " + esc(s.family) : "")} · confidence ${s.confidence.toFixed(2)} (${esc(s.recognized_by)})</p>`;
      if (!codeStep(s)) h += `<p>${esc(kitchen(s) ? "Your own function: the steps inside ran when it was called." : DOES[s.role] || DOES.unknown)}</p>`;
      h += codePanel(s);
      if (notRun(s)) h += `<p class="note">Built as part of the model; none of its methods was called while recording. Work done when it was built is not shown.</p>`;
      if ((s.unresolved || []).length) h += READ
        ? `<p class="note">Calls that cannot be followed without running the code (not drawn): ${(s.unresolved).map(esc).join("; ")}.</p>`
        : `<p class="note">Made inside the run by code dessertfab cannot see (origin unknown): ${(s.unresolved).map(esc).join("; ")}.</p>`;
      if (raisedOf(sel)) h += `<p class="note">${raisedOf(sel)} of its calls ended by raising an exception; their results are not shown as data.</p>`;
      const hs = helpers(sel);
      if (hs.length) h += `<p class="note">Folded in (detail 3 shows them): ${hs.map(k => esc(S[k].name) + " " + esc(callsTxt(S[k]))).join(", ")}.</p>`;
      if (unsure(s) && !kitchen(s) && !X(s).doc) h += `<p class="note">Low confidence: dessertfab guessed this role. Tell it with <code>dessertfab.station(role=...)</code> or <code>record(labels=...)</code>.</p>`;
      if (isRoom(sel)) h += `<p><button class="btn" id="fold" type="button">${isFolded(sel) ? "Open this room" : "Fold this room"}</button> ${K(sel).length} parts inside${loopOf[sel] ? `, repeated ×${esc(loopOf[sel].count)} (${esc(loopOf[sel].kind.replace("_", " "))})` : ""}.</p>`;
      const keys = Object.keys(s.params || {});
      if (detail >= 2 && keys.length) { const ch = new Set(s.changed || []), unk = new Set(s.defaults_unknown || []);
        h += `<h3>Settings</h3><table>${keys.sort((a, b) => ch.has(b) - ch.has(a)).map(k => `<tr class="${ch.has(k) ? "changed" : ""}"><td class="k">${esc(k)}</td><td class="v">${esc(fmt(s.params[k]))}</td><td class="dflt">${ch.has(k) ? "changed" : unk.has(k) ? "default unknown" : "default"}</td></tr>`).join("")}</table>`;
        if (unk.size) h += `<p class="note">Defaults of these settings are not known without running the class's own code; list the class in <code>safe_to_build</code> to allow that.</p>`; }
      if (nCopies(sel) > 1) h += `<p class="note">${nCopies(sel)} copies of this ${s.kind === "method" ? "method's object" : "object"} are drawn as one; their calls are added up below (detail 3 shows each copy).</p>`;
      if (Object.keys(callsOf(sel)).length) h += `<h3>What it did</h3><table>${Object.entries(callsOf(sel)).map(([m, c]) => `<tr><td class="k">${esc(m)}</td><td>${c.count}×</td><td class="dflt">${(c.seconds * 1000).toFixed(1)} ms</td></tr>`).join("")}</table>`;
      if (detail < 3 && D.belts.some(b => isCall(b) && (b.src === sel || b.dst === sel))) {
        const cs = D.belts.filter(b => isCall(b) && (b.src === sel || b.dst === sel));
        h += `<h3>Calls (read from the source)</h3><table>${cs.map(b => `<tr><td class="k">${b.src === sel ? "calls" : "called by"}</td><td>${esc(S[b.src === sel ? b.dst : b.src].name)}${shown(b.src === sel ? b.dst : b.src) ? "" : " (hidden at this detail)"}</td><td class="dflt">${b.evidence === "potential" ? "on some paths" : "always"}</td></tr>`).join("")}</table>`; }
      if (detail >= 3) { let ins = D.belts.filter(b => b.dst === sel), outs = D.belts.filter(b => b.src === sel);
        const how = b => { const n = Object.entries(b.evidence_counts || {});
          if (n.length > 1) return ` (${n.map(([k, c]) => `${k} ×${c}`).join(", ")})`;
          return (b.evidence || "observed") === "observed" ? "" : ` (${b.evidence})`; };
        const lk = b => isCall(b) ? (b.dst === sel ? "called by" : "calls") : null;   // (also below detail 3: see callsPanel)
        const callIn = ins.filter(isCall), callOut = outs.filter(isCall);
        const stIn = ins.filter(isState), stOut = outs.filter(isState);
        if (stIn.length + stOut.length) h += `<h3>State (read from the source; which runs first is not known)</h3><table>${stOut.map(b => `<tr><td class="k">stores for</td><td>${esc(S[b.dst].name)}</td><td class="dflt">self.${esc(b.label)}</td></tr>`).join("")}${stIn.map(b => `<tr><td class="k">reads from</td><td>${esc(S[b.src].name)}</td><td class="dflt">self.${esc(b.label)}</td></tr>`).join("")}</table>`;
        ins = ins.filter(b => !isState(b)); outs = outs.filter(b => !isState(b));
        if (callIn.length + callOut.length) h += `<h3>Calls (read from the source)</h3><table>${callOut.concat(callIn).map(b => `<tr><td class="k">${lk(b)}</td><td>${esc(S[b.dst === sel ? b.src : b.dst].name)}</td><td class="dflt">${esc(b.evidence === "potential" ? "on some paths" : "always")}</td></tr>`).join("")}</table>`;
        ins = ins.filter(b => !isCall(b)); outs = outs.filter(b => !isCall(b));
        if (ins.length + outs.length) h += `<h3>Data</h3><table>${ins.map(b => `<tr><td class="k">${b.found_by === "return" ? "back from" : "in"}</td><td>${esc(S[b.src].name)}</td><td class="dflt">${esc(b.label + how(b))}</td></tr>`).join("")}${outs.map(b => `<tr><td class="k">${b.found_by === "return" ? "returns to" : "out"}</td><td>${esc(S[b.dst].name)}</td><td class="dflt">${esc(b.label + how(b))}</td></tr>`).join("")}</table>`; }
    }
    document.getElementById("panel").innerHTML = h;
    const fb = document.getElementById("fold");
    if (fb) fb.onclick = () => { if (isFolded(sel)) { folded.delete(sel); unfolded.add(sel); } else { unfolded.delete(sel); folded.add(sel); } render(); };
    document.querySelector("#list tbody").innerHTML = D.stations.map(s => `<tr><td>${esc(dessertName(s))}</td><td>${esc(codeLine(s))}</td><td>${READ && codeStep(s) ? esc(s.kind) : esc(s.role)}</td><td>${READ && codeStep(s) ? "read from the source" : s.confidence.toFixed(2) + " " + esc(s.recognized_by)}</td><td>${esc(Object.entries(s.calls || {}).map(([m, c]) => `${m}×${c.count}`).join(" "))}</td><td>${esc(chip(s))}</td></tr>`).join("") +
      ROWS.filter(r => r.change === "removed").map(r => `<tr class="diff-removed"><td>removed</td><td>${esc(r.key)}</td><td></td><td></td><td></td><td></td></tr>`).join("");
  }
  function applyTheme() {
    P = THEMES[theme].pal; const root = document.documentElement;
    CSSVARS.forEach(v => root.style.removeProperty(v)); Object.entries(THEMES[theme].css).forEach(([k, v]) => root.style.setProperty(k, v));
  }
  function segCtl(id, items, get, set) {
    const el = document.getElementById(id);
    el.innerHTML = items.map(([v, txt]) => `<button type="button" data-v="${v}">${txt}</button>`).join("");
    const sync = () => el.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.v === String(get()))));
    el.querySelectorAll("button").forEach(b => b.onclick = () => { set(b.dataset.v); sync(); render(); });
    return sync;
  }

  // header
  const m = D.meta || {}, origin = m.origin || {};
  document.getElementById("modeTag").textContent = m.mode === "trace" ? "recorded run" : m.mode === "declared" ? "described by hand" : m.mode === "import" ? "imported" : "blueprint";
  const libs = Object.entries(m.libraries || {}).map(([k, v]) => `${k} ${v}`).join(", ");
  const counts = `${D.stations.length} machines, ${D.belts.length} belts${hasEvents ? `, ${N} events` : ""}`;
  const unsureBelts = D.belts.some(b => !solid(evidence(b)) && evidence(b) !== "mixed");
  const mixedBelts = D.belts.some(b => evidence(b) === "mixed");
  document.getElementById("sub").innerHTML = esc(counts) + (libs ? ` · ${esc(libs)}` : "") +
    (origin.source ? `<br><span class="meta">from ${esc(origin.source)}: ${esc(origin.uri || "")}${origin.run_id ? " · run " + esc(origin.run_id) : ""}${origin.registered_model ? " · " + esc(origin.registered_model) + (origin.version ? " v" + esc(origin.version) : "") : ""}</span>` : "") +
    (m.recording_error ? `<br><span class="meta">recording stopped early: ${esc(m.recording_error)}</span>` : "") +
    (DROPPED ? `<br><span class="meta warn">Partial animation: ${esc(N)} of ${esc(N + DROPPED)} events kept, the later ${esc(DROPPED)} omitted (machines and call counts cover the whole run).</span>` : "") +
    (COV.other_threads ? `<br><span class="meta warn">Your code also ran in ${esc(COV.other_threads)} other thread${COV.other_threads > 1 ? "s" : ""}, which ${COV.other_threads > 1 ? "are" : "is"} not recorded.</span>` : "") +
    (TRACE && !hasEvents && !DROPPED ? `<br><span class="meta warn">No events were recorded in this thread. Work in other threads or processes is not seen.</span>` : "") +
    (COV.inplace_unchecked ? `<br><span class="meta">${esc(COV.inplace_unchecked)} inputs were too large or of a kind that could not be checked for changes made in place.</span>` : "") +
    (READ && COV.source === false ? `<br><span class="meta warn">Source not read (source=False): methods and helpers of your code are not drawn.</span>` : "") +
    (READ && COV.read != null ? `<br><span class="meta${COV.unresolved_calls || COV.not_followed || COV.opaque || COV.limited ? " warn" : ""}">Read from the source: ${esc(COV.read)} methods and helpers · ${esc((COV.unresolved_calls || 0) + (COV.not_followed || 0))} call${(COV.unresolved_calls || 0) + (COV.not_followed || 0) === 1 ? "" : "s"} not followed (known only when the code runs, or inside other objects) · ${esc(COV.opaque || 0)} part${COV.opaque === 1 ? "" : "s"} without readable source${COV.limited ? ` · ${esc(COV.limited)} cut short by the size limit` : ""} (click a machine for details)</span>` : "");
  const beltKeys = `${D.belts.some(b => isCtrl(b) && b.kind !== "depends") ? `<span><i style="background:${BASE.mint}"></i>control pipe (optimizer updating weights)</span>` : ""}${D.stations.some(notRun) ? `<span><i style="background:${BASE.cream};opacity:.4"></i>faded: built, not run</span>` : ""}${[...VIRTUAL].some(v => S[v].kind === "block") ? `<span>detail 1: stages and algorithm blocks (click one to see inside) · 2: opens the blocks · 3: adds private methods and helpers</span>` : D.stations.some(x => x.minor) || D.stations.some(topHelper) ? `<span>${D.stations.some(topHelper) ? "detail 1: the model and its public methods · 2: adds helper functions · 3: adds private methods and helpers" : "methods and small helpers fold into their callers below detail 3"}</span>` : ""}${D.belts.some(isState) ? `<span><i style="background:repeating-linear-gradient(90deg,${BASE.cho} 0 2px,transparent 2px 5px)"></i>brown dotted pipe: state one method stores (self.x) and another reads; which runs first is not known</span>` : ""}${unsureBelts ? `<span><i style="background:${BASE.stL}"></i>${READ && D.belts.some(isCall) ? "grey belt: data passed, read from the source (not seen run); dashed: only on some paths" : "grey belt: not certain (inferred from an expression, or read on a branch that may not have run)"}</span>` : ""}${mixedBelts ? `<span><i style="background:repeating-linear-gradient(90deg,${BASE.belt} 0 4px,${BASE.stL} 4px 8px)"></i>striped belt: seen some of the time; inferred or possible the rest</span>` : ""}${D.belts.some(isCall) ? `<span><i style="background:${BASE.blu}"></i>blue line: a call read from the source (dashed: only on some paths)</span>` : ""}${D.belts.some(b => b.kind === "depends") ? `<span><i style="background:repeating-linear-gradient(90deg,${BASE.mint} 0 2px,transparent 2px 4px)"></i>dotted pipe: must run first</span>` : ""}${DIFF ? `<span>outlined machines changed since the earlier blueprint: ${[["added", BASE.mint], ["implementation, type, constants", BASE.car], ["settings, moved", BASE.blu], ["docs", BASE.lem], ["stage", BASE.cho], ["rewired, removed", BASE.str], ["evidence", BASE.stL], ["unknown", BASE.stD]].map(([k, c]) => `<i style="background:${c}"></i>${k}`).join(" ")}; removed parts are faded outlines and are listed in the table</span>` : ""}`;
  document.getElementById("legend").innerHTML = (hasEvents
    ? `<span><i style="background:${BASE.cream}"></i>training data (fit)</span><span><i style="background:${BASE.str}"></i>prediction data (predict, transform)</span><span><i style="background:${BASE.glow}"></i>machine working</span>`
    : TRACE ? `<span>Recorded run with no events kept.</span>` : m.mode === "declared" ? `<span>Described by hand: nothing was run. Belts show the flow as declared.</span>` : `<span>Blueprint: built from the model's structure${D.belts.some(isCall) ? " and source" : ""}, without running it. Belts show the order data would take.</span>`) + beltKeys;

  // controls
  const Q = new URLSearchParams(location.search);
  theme = Q.get("theme") in THEMES ? Q.get("theme") : (OPT.theme in THEMES ? OPT.theme : theme);
  labels = ["dessert", "both", "code"].includes(Q.get("labels")) ? Q.get("labels") : (OPT.labels || labels);
  detail = ["1", "2", "3"].includes(Q.get("detail")) ? +Q.get("detail") : (OPT.detail || detail);
  sel = Q.get("sel") ? (Object.values(S).find(s => s.name === Q.get("sel")) || {}).id || null : null;
  if (Q.get("at")) { idx = Math.min(N, Math.round(N * Math.max(0, Math.min(1, +Q.get("at"))))); playing = false; }
  const syncs = [
    segCtl("theme", Object.entries(THEMES).map(([k, v]) => [k, v.name]), () => theme, v => { theme = v; applyTheme(); }),
    segCtl("labels", [["dessert", "Dessert"], ["both", "Both"], ["code", "Code"]], () => labels, v => labels = v),
    segCtl("detail", [["1", "1 Overview"], ["2", "2 Settings"], ["3", "3 Full"]], () => detail, v => detail = +v),
  ];
  playBtn.onclick = () => { if (idx >= N) { idx = 0; tokens = []; } playing = !playing; syncPlay(); };
  document.getElementById("restart").onclick = () => { idx = 0; tokens = []; glow = {}; now = ""; playing = hasEvents; syncPlay(); };
  document.getElementById("speed").onchange = e => speed = +e.target.value;
  scrub.oninput = () => { idx = Math.round(N * scrub.value / 1000); tokens = []; acc = 0; };
  scrub.disabled = !hasEvents;
  addEventListener("resize", () => render());
  addEventListener("keydown", e => { if (e.key === "Escape" && sel) { sel = null; render(); } });
  // Find: highlights every part whose name or key contains the text, selects the first and opens the rooms around it.
  const findEl = document.getElementById("find");
  const find = q => { FOUND = new Set(); q = String(q || "").trim().toLowerCase();
    if (q) Object.values(S).forEach(s => { if (`${s.name} ${keyOf(s)} ${s.qualname}`.toLowerCase().includes(q)) FOUND.add(s.id); });
    const first = [...FOUND].find(id => !VIRTUAL.has(id)) || [...FOUND][0];
    if (first) { sel = first; if (!shown(first) && detail < 3) { detail = 3; syncs[2](); }
      let x = first; while (x in rawParent) { x = rawParent[x]; folded.delete(x); unfolded.add(x); } }
    render(); };
  if (findEl) findEl.oninput = () => find(findEl.value);
  // Read-only view of what is drawn, for tests and wiring checks.
  globalThis.__dessertfab = { routes: () => ROUTES.map(R => ({ a: R.a, c: R.c, ctrl: R.ctrl, link: R.link || (R.ctrl ? "control" : "data"), evidence: R.ev, belts: R.belts, feed: !!R.feed, label: R.label, dir: R.dir || null })),
    nodes: () => Object.keys(L).map(id => ({ id, room: parentOf[id] || null, leaf: !!L[id].leaf, folded: isFolded(id), via: via[id] || [],
      copies: copies[id] || [id], dessert: dessertName(S[id]), notRun: notRun(S[id]), key: keyOf(S[id]), diff: diffOf(id),
      name: S[id].name, kind: S[id].kind, ghost: !!X(S[id]).ghost })),
    diff: () => DIFF, changes: () => ROWS, find, selected: () => sel };
  syncs.forEach(f => f()); applyTheme(); render(); syncPlay();
  requestAnimationFrame(frame);
})();
