import {
  GROUP_SIZE,
  GATE,
  HEIGHT,
  RADIUS,
  SPACING,
  STEP,
  raceGap,
  random,
  type Run,
  type Flight,
} from "../src/flight/game.js";

export const WIDTH = 576,
  FLOOR = 16,
  PLAYER = 118;
type Brush = CanvasRenderingContext2D;
const ink = "#29213d";

function rect(c: Brush, color: string, x: number, y: number, w: number, h: number) {
  c.fillStyle = color;
  c.fillRect(Math.round(x), Math.round(y), Math.round(w), Math.round(h));
}

// A corgi courier in a windblown red scarf. Each cell is a sprite pixel.
const fur: Record<string, string> = {
  X: ink,
  o: "#fb9939",
  y: "#ffd15c",
  b: "#bd5726",
  w: "#fffbe4",
  s: "#e4bb98",
  r: "#f34749",
  R: "#a92b42",
  p: "#ff96a4",
  h: "#ffffff",
};
const body = [
  "             XX   XX",
  "            XyoX XoyX",
  "            XyyoXooyX",
  "           XyyyyywyyoX",
  "          XyyyyowwwyoX",
  "          XooooowwwwooX",
  "    XX    XoooXXwwwwXoX",
  "   XwyX   XoowXhwwwXXXX",
  "    XooXXXboowXXwwwXXXwX",
  "     XoyyXboopwwwwwwXwwX",
  "     XyoooXbowwwwwXXwwX",
  "    XyooyooXrssswwwspX",
  "    XoobwwwXrrrXXXXXX",
  "    XbbwswwsXRRXwwX",
  "   XwssXXssswwXssX",
  "   XwwX  XXXwwXXX",
  "    XX      XX",
];
const ear = ["  XXXXX", " XyyyyyXX", "XyoooooobX", "XobbbboobX", " XobbboobX", "  XbbbbbX", "   XXXXX"];
function sprite(c: Brush, grid: string[], x: number, y: number) {
  grid.forEach((row, r) => {
    for (let i = 0; i < row.length; i++) {
      const color = fur[row[i]!]!;
      if (color) rect(c, color, x + i, y + r, 1, 1);
    }
  });
}

function dogFrame(beat: number) {
  const spriteSheet = document.createElement("canvas");
  spriteSheet.width = 34;
  spriteSheet.height = 28;
  const c = spriteSheet.getContext("2d")!;
  c.translate(7, 5);
  for (let i = 0; i < 16; i++) {
    const j = 11 - Math.round(i / 5 + Math.sin(i * 0.65 - beat) * (i / 10));
    rect(c, ink, 11 - i, j - 1, 1, 5);
    rect(c, "#f84042", 11 - i, j, 1, 2);
    rect(c, "#a92b42", 11 - i, j + 2, 1, 1);
  }
  sprite(c, body, 0, 0);
  c.translate(13, 6);
  c.rotate(0.23 + 0.53 * Math.sin(beat));
  sprite(c, ear, -9, -3);
  return spriteSheet;
}

function disk(c: Brush, color: string, x: number, y: number, r: number) {
  for (let i = -r; i < r; i += 2) {
    const half = Math.round(Math.sqrt(r * r - i * i) / 2) * 2;
    rect(c, color, x - half, y + i, half * 2, 2);
  }
}

function cloud(c: Brush, x: number, y: number, size: number) {
  c.save();
  c.translate(Math.floor(x), y);
  c.scale(size, size);
  for (const [ox, oy, r] of [
    [0, 0, 12],
    [16, -7, 15],
    [34, -17, 21],
    [57, -6, 16],
    [72, 0, 10],
  ] as const) {
    disk(c, "#a3deee", ox, oy, r);
    disk(c, "#e7fbf3", ox - 2, oy - 5, r);
    disk(c, "#ffffde", ox - 4, oy - 9, r - 4);
  }
  rect(c, "#d4f6f4", -15, 2, 102, 6);
  rect(c, "#b2e7f3", -9, 8, 85, 4);
  rect(c, "#e7fbf3", -24, 3, 16, 3);
  c.restore();
}

function scenery() {
  const bg = document.createElement("canvas");
  bg.width = WIDTH * 2;
  bg.height = HEIGHT;
  const c = bg.getContext("2d")!;
  const rand = random(407);
  for (let i = 0; i < 14; i++) {
    const x = i * 84,
      y = 146 + rand() * 92;
    cloud(c, x, y, 1.1 + rand());
  }
  for (let layer = 0; layer < 3; layer++) {
    const color = ["#89c8d4", "#61b8bf", "#389fa6"][layer]!;
    const light = ["#abe2da", "#89d3c8", "#5cc7b1"][layer]!;
    for (let x = -15; x < bg.width; x += 4) {
      const y = 216 + 33 * layer + 19 * Math.sin(x / 42 + layer * 4) + 13 * Math.cos(x / 19) + rand() * 5;
      rect(c, light, x, y, 4, 140);
      rect(c, color, x, y + 4 + rand() * 10, 4, 130);
      if (rand() < 0.11) {
        const h = 6 + rand() * 19;
        for (let k = 0; k < 5; k++) rect(c, light, x - 2 * k, y - h + (k * h) / 4, 4 * k + 2, h * 0.37);
      }
    }
  }
  for (let x = 0; x < bg.width; x += 12) {
    const y = 306 + Math.sin(x / 29) * 7;
    disk(c, "#237a82", x, y, 12 + Math.round(rand() * 13));
    disk(c, "#4bb58c", x - 3, y - 4, 11);
    disk(c, "#87d575", x - 5, y - 7, 7);
  }
  return bg;
}

function column(c: Brush, x: number, y: number, up: boolean, index: number) {
  c.save();
  c.translate(Math.round(x), y);
  if (up) c.scale(1, -1);
  const box = (color: string, dx: number, dy: number, w: number, h: number) => rect(c, color, dx, dy, w, h);
  const outline = "#18354a",
    dark = "#24606a",
    mid = "#439489",
    light = "#89c795";
  box(outline, 3, 3, 36, 320);
  box(mid, 5, 4, 32, 320);
  box(light, 6, 4, 6, 320);
  box(dark, 29, 4, 8, 320);
  box("#326e72", 24, 4, 3, 320);
  for (let i = 24; i < 320; i += 26) {
    box(dark, 5, i, 32, 2);
    box("#80bd92", 6, i + 2, 22, 1);
    const seam = 9 + ((i * 7 + index * 9) % 21);
    box(dark, seam, i + 2, 2, 24);
    box(light, seam + 2, i + 3, 1, 22);
    box("#65ae89", seam - 4, i + 9, 3, 2);
  }
  box(outline, 0, 0, GATE, 18);
  box("#184d58", 3, 18, 36, 5);
  box("#e2993e", 2, 2, 38, 13);
  box("#fff48c", 3, 2, 36, 3);
  box("#ab542e", 3, 12, 36, 3);
  for (let k = 0; k < 2; k++) {
    box("#995632", 5 + k * 26, 7, 5, 4);
    box("#ffde5c", 5 + k * 26, 6, 4, 3);
  }
  for (let i = -8; i <= 8; i++) {
    const r = 9 - Math.abs(i);
    box(outline, 21 - r, 9 + i, r * 2, 1);
    if (r > 2) box("#ffd058", 23 - r, 9 + i, r * 2 - 4, 1);
    if (r > 5) box("#1da993", 26 - r, 9 + i, r * 2 - 10, 1);
  }
  const rand = random(index * 6712 + (up ? 953 : 41));
  for (let k = 0; k < 4; k++) {
    const base = k % 2 ? 4 : 35;
    const height = 6 + Math.floor(rand() * 37);
    box("#1c584f", base, 18, 2, height);
    for (let i = 18; i < 18 + height; i += 7) {
      const dx = base + (rand() > 0.5 ? -3 : 1);
      box("#195858", dx, i, 6, 5);
      box("#57b251", dx, i, 5, 3);
      box("#ade552", dx, i, 3, 1);
    }
  }
  c.restore();
}

function digits(c: Brush, n: number) {
  const glyphs = ["75557", "26227", "71747", "71717", "55711", "74717", "74757", "71111", "75757", "75717"];
  const str = String(n);
  for (const stroke of [2, 0])
    for (let i = 0; i < str.length; i++) {
      const rows = glyphs[Number(str[i])]!;
      for (let r = 0; r < 5; r++)
        for (let j = 0; j < 3; j++)
          if (Number(rows[r]) & (4 >> j)) {
            const x = WIDTH / 2 - (str.length * 4 - 1) * 3 + 24 * i + j * 6,
              y = 15 + 6 * r;
            rect(c, stroke ? ink : "#fffcea", x - stroke, y - stroke, 6 + 2 * stroke, 6 + 2 * stroke);
          }
    }
}

export interface Flyer {
  y: number;
  v: number;
  live: boolean;
  trail: Flight[];
  color: string;
}
export function createScene(canvas: HTMLCanvasElement) {
  canvas.width = WIDTH;
  canvas.height = HEIGHT + FLOOR;
  const c = canvas.getContext("2d")!;
  c.imageSmoothingEnabled = false;
  const bg = scenery();
  const dogs = Array.from({ length: 24 }, (_, i) => dogFrame((i * Math.PI) / 12));
  const sky = c.createLinearGradient(0, 0, 0, HEIGHT);
  sky.addColorStop(0, "#40b8df");
  sky.addColorStop(0.55, "#87edee");
  sky.addColorStop(1, "#ffefae");
  // Pre-render the gates for the small views. A single background per
  // group is shared by all 16 thumbnails, including the scrolling scenery.
  const pillar = document.createElement("canvas");
  pillar.width = GATE;
  pillar.height = HEIGHT;
  column(pillar.getContext("2d")!, 0, 0, false, 1);
  const layer = document.createElement("canvas");
  layer.width = HEIGHT;
  layer.height = HEIGHT;
  const skyView = layer.getContext("2d")!;
  // Render the wall at thumbnail resolution. Backgrounds and pillars are
  // cached once, with no per-pup canvases or DOM writes in the frame loop.
  const strip = document.createElement("canvas");
  strip.width = bg.width;
  strip.height = HEIGHT;
  const backdrop = strip.getContext("2d")!;
  backdrop.fillStyle = sky;
  backdrop.fillRect(0, 0, strip.width, HEIGHT);
  backdrop.drawImage(bg, 0, 0);
  const top = document.createElement("canvas");
  top.width = GATE;
  top.height = HEIGHT;
  const inv = top.getContext("2d")!;
  inv.translate(0, HEIGHT);
  inv.scale(1, -1);
  inv.drawImage(pillar, 0, 0);
  function wall(
    ctx: Brush,
    gates: number[],
    gap: number,
    tick: number,
    runs: Run[],
    lead: number,
    beat: number,
    boxes: boolean,
  ) {
    const offset = Math.floor(tick * STEP * 0.21) % (strip.width - 600);
    ctx.drawImage(strip, offset, 0, 600, HEIGHT, 0, 0, 240, 128);
    for (let i = Math.max(0, Math.floor(tick / SPACING) - 1); i < gates.length; i++) {
      const x = Math.round((PLAYER + ((i + 1) * SPACING - tick) * STEP - GATE - RADIUS) * 0.4);
      if (x >= 240) break;
      if (x < -17) continue;
      ctx.drawImage(top, x, Math.round((gates[i]! - gap / 2) * 0.4) - 128, 17, 128);
      ctx.drawImage(pillar, x, Math.round((gates[i]! + gap / 2) * 0.4), 17, 128);
    }
    const frame = dogs[Math.floor((beat * 12) / Math.PI) % 24]!;
    const at = Math.floor(tick);
    let active = 0;
    ctx.globalAlpha = 0.48;
    for (let j = 1; j <= GROUP_SIZE; j++) {
      const i = (lead + j) % GROUP_SIZE;
      const r = runs[i]!;
      if (tick >= r.frames.at(-1)!.hitAt) continue;
      const a = r.frames[at]!,
        b = r.frames[at + 1] ?? a;
      const y = Math.round((a.y + (b.y - a.y) * (tick - at)) * 0.4);
      if (i === lead) ctx.globalAlpha = 1;
      ctx.drawImage(frame, 30, y - 11, 27, 22);
      if (boxes) {
        ctx.strokeStyle = "#ff285c";
        ctx.strokeRect(43, y - 4, 8, 8);
      }
      active++;
    }
    ctx.globalAlpha = 1;
    return active;
  }
  function mini(
    gates: number[],
    gap: number,
    tick: number,
    flyers: Flyer[],
    beat: number,
    boxes: boolean,
    tiles: Brush[],
  ) {
    const offset = Math.floor(tick * STEP * 0.21) % bg.width;
    skyView.fillStyle = sky;
    skyView.fillRect(0, 0, HEIGHT, HEIGHT);
    skyView.drawImage(bg, -offset, 0);
    skyView.drawImage(bg, bg.width - offset, 0);
    for (let i = Math.max(0, Math.floor(tick / SPACING) - 1); i < gates.length; i++) {
      const x = Math.round(PLAYER + ((i + 1) * SPACING - tick) * STEP - GATE - RADIUS);
      if (x > HEIGHT) break;
      if (x + GATE < 0) continue;
      skyView.drawImage(pillar, x, gates[i]! + gap / 2);
      skyView.save();
      skyView.scale(1, -1);
      skyView.drawImage(pillar, x, gap / 2 - gates[i]!);
      skyView.restore();
    }
    const paint = (ctx: Brush, f: Flyer, alpha: number) => {
      ctx.globalAlpha = alpha;
      ctx.drawImage(dogs[Math.floor((beat * 12) / Math.PI) % 24]!, PLAYER - 42, Math.round(f.y) - 28, 68, 56);
      ctx.globalAlpha = 1;
      if (boxes) hitbox(ctx, f.y);
    };
    tiles.forEach((tile, i) => {
      const f = flyers[i]!;
      if (!f.live && tile.canvas.classList.contains("out")) return;
      tile.canvas.classList.toggle("out", !f.live);
      tile.drawImage(layer, 0, 0);
      paint(tile, f, 1);
    });
  }
  function hitbox(ctx: Brush, y: number) {
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#ff285c";
    ctx.strokeRect(PLAYER - RADIUS, y - RADIUS, RADIUS * 2, RADIUS * 2);
  }
  function draw(
    gates: number[],
    gap: number,
    tick: number,
    flyers: Flyer[],
    focus: number,
    score: number,
    beat: number,
    boxes: boolean,
    ghosts = true,
    race = false,
  ) {
    const scroll = tick * STEP;
    c.fillStyle = sky;
    c.fillRect(0, 0, WIDTH, HEIGHT);
    disk(c, "#fffbd0", 448, 64, 32);
    for (let i = 0; i < 5; i++)
      cloud(
        c,
        ((((i * 181 + 200 - scroll * 0.085) % 900) + 900) % 900) - 160,
        [93, 122, 88, 60, 142][i]!,
        [0.68, 0.86, 0.54, 0.64, 0.9][i]!,
      );
    const off = Math.floor(scroll * 0.21) % bg.width;
    c.drawImage(bg, -off, 0);
    c.drawImage(bg, bg.width - off, 0);
    for (let i = Math.max(0, Math.floor(tick / SPACING) - 1); i < gates.length; i++) {
      const x = PLAYER + ((i + 1) * SPACING - tick) * STEP - GATE - RADIUS;
      if (x > WIDTH) break;
      if (x + GATE < 0) continue;
      const opening = race ? raceGap(gap, i) : gap;
      column(c, x, gates[i]! - opening / 2, true, i);
      column(c, x, gates[i]! + opening / 2, false, i);
      if (boxes) {
        c.strokeStyle = "#ff285c";
        c.lineWidth = 1;
        c.strokeRect(x, 0.5, GATE, gates[i]! - opening / 2);
        c.strokeRect(x, gates[i]! + opening / 2, GATE, HEIGHT);
      }
      const fade = Math.max(0, 1 - Math.abs(x - PLAYER + GATE + RADIUS) / 46);
      if (fade > 0 && score > i)
        for (let j = 0; j < 11; j++) {
          const a = (2 * Math.PI * j) / 11,
            r = 12 + 44 * (1 - fade);
          rect(c, "#fff67c", PLAYER + r * Math.cos(a), gates[i]! + r * Math.sin(a), 3, 3);
        }
    }
    for (let i = 0; i < WIDTH + 32; i += 16) {
      const x = i - (Math.round(scroll) % 16);
      rect(c, "#173c44", x, HEIGHT, 16, 16);
      rect(c, "#cff867", x, HEIGHT + 2, 16, 3);
      rect(c, "#7cc83d", x, HEIGHT + 5, 16, 4);
      rect(c, "#c78244", x, HEIGHT + 10, 16, 6);
      rect(c, "#985139", x + 5, HEIGHT + 12, 5, 2);
      rect(c, "#519c36", x + 3, HEIGHT + 6, 5, 3);
    }
    const paint = (a: Flyer, selected: boolean) => {
      c.globalAlpha = selected ? 0.9 : 0.33;
      c.strokeStyle = a.color;
      c.lineWidth = selected ? 2.5 : 1.5;
      c.beginPath();
      for (const s of a.trail) c.lineTo(PLAYER + (s.tick - tick) * STEP, s.y);
      c.lineTo(PLAYER, a.y);
      c.stroke();
      c.globalAlpha = selected ? 1 : 0.28;
      if (a.live || selected) {
        c.save();
        c.translate(PLAYER, Math.round(a.y));
        c.rotate(Math.max(-0.28, Math.min(0.45, a.v * 0.014)));
        c.drawImage(dogs[Math.floor((beat * 12) / Math.PI) % 24]!, -42, -28, 68, 56);
        c.restore();
        if (boxes) hitbox(c, a.y);
      }
      c.globalAlpha = 1;
    };
    flyers.forEach((f, i) => {
      if (ghosts && i !== focus && f.live) paint(f, false);
    });
    paint(flyers[focus]!, true);
    digits(c, score);
  }
  return { draw, mini, wall };
}
